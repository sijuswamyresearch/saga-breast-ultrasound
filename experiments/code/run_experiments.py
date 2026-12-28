"""Orchestrates the full study: (optional LR tuning) -> train -> analyse -> aggregate. Resumable, failure-isolated, config-checked.
Example (real data):
  python run_experiments.py --data_root /data/BUSI --tune --folds 0 1 2 3 4 --seeds 0 1 2 \
         --acts relu silu gelu mish prelu frelu relu_se saga --extra saga:mask saga:image
Smoke test:
  python run_experiments.py --dataset synthetic --acts relu saga --folds 0 --seeds 0 1 --epochs 3 --base 8 --size 64 --n_synth 150 \
         --eval_args "--n_faith 2 --n_sanity 3 --sanity_seeds 2 --K 3 --n_qual 3" --out smoke/runs"""
from __future__ import annotations
import argparse, json, shlex, subprocess, sys, threading, time
from pathlib import Path
import pandas as pd
from train import get_args as train_args, code_hash

IGNORE_KEYS = {"out_dir", "lr_file", "no_test", "run_name", "data_root"}   # bookkeeping / machine-specific


def run(cmd, dry=False, log=None, allow_failure=False, timeout=None):
    """Runs a command, streaming output to the console and to the log. Returns the exit code."""
    line = ">> " + " ".join(shlex.quote(c) for c in cmd)
    print(line, flush=True)
    if log:
        log.write(line + "\n"); log.flush()
    if dry:
        return 0
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    timer = threading.Timer(timeout, p.kill) if timeout else None   # also catches silent hangs
    if timer:
        timer.start()
    try:
        for out in p.stdout:
            sys.stdout.write(out)
            if log:
                log.write(out)
        rc = p.wait()
    finally:
        if timer:
            timer.cancel()
    if log:
        log.write(f"[exit {rc}]\n"); log.flush()
    if rc != 0 and not allow_failure:
        raise subprocess.CalledProcessError(rc, cmd)
    return rc


def expected_cfg(train_argv, lr_file, tag):
    cfg = vars(train_args(train_argv)); cfg["train_code_hash"] = code_hash()
    if lr_file.exists():
        cfg["lr"] = json.load(open(lr_file)).get(tag, cfg["lr"])    # same resolution rule as train.py
    return cfg


def config_diffs(rd, exp):
    f = Path(rd) / "config.json"
    if not f.exists():
        return {"config.json": "missing"}
    saved = json.load(open(f))
    return {k: (saved.get(k, "<missing>"), v) for k, v in exp.items() if k not in IGNORE_KEYS and saved.get(k, "<missing>") != v}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="busi"); p.add_argument("--data_root", default=None)
    p.add_argument("--acts", nargs="*", default=["relu", "silu", "gelu", "mish", "prelu", "frelu", "relu_se", "saga"])
    p.add_argument("--extra", nargs="*", default=[], help="act:gate_loss entries, e.g. saga:mask saga:image (ablations)")
    p.add_argument("--folds", nargs="+", type=int, default=[0]); p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=100); p.add_argument("--tune_epochs", type=int, default=40)
    p.add_argument("--tune", action="store_true"); p.add_argument("--lrs", nargs="+", type=float, default=[1e-4, 3e-4, 1e-3])
    p.add_argument("--size", type=int, default=256); p.add_argument("--base", type=int, default=32); p.add_argument("--bs", type=int, default=8)
    p.add_argument("--out", default="runs"); p.add_argument("--external", nargs="*", default=[], help="name=path pairs of external folder datasets")
    p.add_argument("--train_args", default="", help='extra flags for train.py, e.g. "--aug_speckle 0.5 --deterministic" (use a different --out per setting)')
    p.add_argument("--eval_args", default="", help='extra flags for evaluate.py, e.g. "--n_faith 60"')
    p.add_argument("--no_aggregate", action="store_true", help="do not aggregate at the end (cluster array tasks: aggregate once in a separate job)")
    p.add_argument("--log_name", default="study.log"); p.add_argument("--manifest_name", default="manifest.csv")
    p.add_argument("--tune_only", action="store_true", help="only tune learning rates (implies --tune), then exit")
    p.add_argument("--merge_lrs", action="store_true", help="only merge per-method LR files lrs/*.json into lrs.json, then exit")
    p.add_argument("--select_on_val", action="store_true", help="also run the interpretability analysis on VALIDATION images for SAGA runs (to pick the map variant without using test data)")
    p.add_argument("--n_synth", type=int, default=240); p.add_argument("--skip_analysis", action="store_true"); p.add_argument("--dry_run", action="store_true")
    p.add_argument("--timeout_h", type=float, default=0, help="kill a single train/eval command after this many hours (0 = no limit)")
    a = p.parse_args(); py = sys.executable
    assert a.size >= 32, "size must be >= 32"
    assert all(0 <= f < a.n_folds for f in a.folds), f"folds must be in [0,{a.n_folds})"
    assert all(lr > 0 for lr in a.lrs), "lrs must be positive"
    tmo = a.timeout_h * 3600 if a.timeout_h else None
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); (out / a.log_name).parent.mkdir(parents=True, exist_ok=True); log = open(out / a.log_name, "a")
    common = ["--dataset", a.dataset, "--size", str(a.size), "--base", str(a.base), "--bs", str(a.bs), "--out_dir", a.out,
              "--n_synth", str(a.n_synth), "--n_folds", str(a.n_folds)]
    if a.data_root:
        common += ["--data_root", a.data_root]
    jobs = [(x, "none") for x in a.acts] + [tuple(e.split(":")) for e in a.extra]
    tag = lambda act, gl: act if gl == "none" else f"{act}_gl{gl}"
    lr_file = out / "lrs.json"

    def merge_lrs():
        """Per-method files lrs/<tag>.json -> lrs.json (atomic). Parallel tuning tasks never write the same file."""
        merged = json.load(open(lr_file)) if lr_file.exists() else {}
        for f in sorted((out / "lrs").glob("*.json")) if (out / "lrs").exists() else []:
            merged[f.stem] = json.load(open(f))["lr"]
        tmp = lr_file.with_suffix(".tmp"); json.dump(merged, open(tmp, "w"), indent=1); tmp.replace(lr_file)
        return merged
    if a.merge_lrs:
        print("merged learning rates:", merge_lrs()); return
    if a.tune or a.tune_only:  # per-method LR search on the validation split of fold 0 / seed 0 (test split untouched)
        known = {} if a.dry_run else merge_lrs()
        for act, gl in jobs:
            if tag(act, gl) in known:
                continue
            best = (-1, None)
            for lr in a.lrs:
                tdir = out / "tune"
                run([py, "train.py", *common, "--act", act, "--gate_loss", gl, "--fold", "0", "--seed", "0", "--epochs", str(a.tune_epochs),
                     "--lr", str(lr), "--no_test", *shlex.split(a.train_args), "--out_dir", str(tdir / f"lr{lr}")], a.dry_run, log, True, tmo)
                f = tdir / f"lr{lr}" / a.dataset / tag(act, gl) / "fold0_seed0" / "metrics.json"
                if f.exists():
                    best = max(best, (json.load(open(f))["val_score"], lr))
            if not a.dry_run:
                (out / "lrs").mkdir(exist_ok=True)
                json.dump(dict(lr=best[1] or 3e-4, val_score=best[0], grid=a.lrs, tuned=best[1] is not None), open(out / "lrs" / f"{tag(act, gl)}.json", "w"))
        if not a.dry_run:
            merge_lrs()
        if a.tune_only:
            return
    manifest = []; any_failed = False
    for fold in a.folds:
        for seed in a.seeds:
            for act, gl in jobs:
                tg = tag(act, gl); rd = out / a.dataset / tg / f"fold{fold}_seed{seed}"
                cmd = [py, "train.py", *common, "--act", act, "--gate_loss", gl, "--fold", str(fold), "--seed", str(seed),
                       "--epochs", str(a.epochs), "--lr_file", str(lr_file), *shlex.split(a.train_args)]
                need_train, status = not (rd / "metrics.json").exists(), "complete"
                if not need_train:
                    d = config_diffs(rd, expected_cfg(cmd[2:], lr_file, tg))
                    if d:
                        print(f"[stale] {rd}: config differs {d}; retraining (old metrics kept as metrics.json.stale)", flush=True)
                        if not a.dry_run:
                            (rd / "metrics.json").replace(rd / "metrics.json.stale")
                        need_train = True
                if need_train:
                    (rd / "FAILED").unlink(missing_ok=True) if rd.exists() else None
                    rc = run(cmd, a.dry_run, log, allow_failure=True, timeout=tmo)
                    if rc != 0:
                        status = "failed"; rd.mkdir(parents=True, exist_ok=True); (rd / "FAILED").write_text(f"train exit={rc}\n")
                    elif not a.dry_run and (rd / "analysis" / "_done.json").exists():
                        (rd / "analysis" / "_done.json").unlink()      # model changed -> analyses must be recomputed
                if status != "failed" and not a.skip_analysis:
                    ecmd = [py, "evaluate.py", "--run_dir", str(rd), *shlex.split(a.eval_args)]
                    for ext in a.external:
                        ecmd += ["--external", ext]
                    rc = run(ecmd, a.dry_run, log, allow_failure=True, timeout=tmo)   # evaluate.py skips analyses recorded in _done.json
                    if rc != 0:
                        status = "analysis_failed"; (rd / "FAILED").write_text(f"evaluate exit={rc}\n")
                    elif a.select_on_val and tg == "saga":
                        run([py, "evaluate.py", "--run_dir", str(rd), "--split", "val", "--do", "interp", *shlex.split(a.eval_args)], a.dry_run, log, True, tmo)
                if status == "complete" and not a.dry_run:
                    (rd / "FAILED").unlink(missing_ok=True)      # a cell that finished cleanly never keeps an old failure marker
                manifest.append(dict(dataset=a.dataset, tag=tg, fold=fold, seed=seed, run_dir=str(rd), status=status))
    if not a.dry_run:
        m = pd.DataFrame(manifest); (out / a.manifest_name).parent.mkdir(parents=True, exist_ok=True); m.to_csv(out / a.manifest_name, index=False)
        print("\nstudy status:\n" + m["status"].value_counts().to_string(), flush=True)
        if (m["status"] != "complete").any():
            print("WARNING: some runs failed; see the manifest and log. Aggregation will flag unbalanced grids.", flush=True)
            any_failed = True
    if not a.no_aggregate:
        run([py, "aggregate.py", "--runs", a.out, "--out", str(out.parent / "results" if a.out == "runs" else out / "results")], a.dry_run, log, allow_failure=True)

    if any_failed:
        sys.exit(1)   # non-zero exit so SLURM marks the array task as FAILED

if __name__ == "__main__":
    main()
