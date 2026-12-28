"""Task lists for SLURM array jobs, and a status report.
  --mode train  : lines 'act gate_loss fold seed'      --mode tune : lines 'act gate_loss' (methods without a learning rate yet)
  --incomplete  : only tasks whose results are missing / failed / not fully analysed (use this to re-submit)
  --mode status : table of finished runs per method"""
import argparse, json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="train", choices=["train", "tune", "status"])
    p.add_argument("--acts", nargs="*", default=[]); p.add_argument("--extra", nargs="*", default=[])
    p.add_argument("--folds", nargs="*", type=int, default=[0]); p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    p.add_argument("--dataset", default="busi"); p.add_argument("--out", required=True, help="study directory containing runs/")
    p.add_argument("--incomplete", action="store_true"); p.add_argument("--select_on_val", action="store_true")
    a = p.parse_args(); runs = Path(a.out) / "runs"
    jobs = [(x, "none") for x in a.acts] + [tuple(e.split(":")) for e in a.extra if e]
    tag = lambda act, gl: act if gl == "none" else f"{act}_gl{gl}"

    def finished(rd, tg):
        if not (rd / "metrics.json").exists() or (rd / "FAILED").exists():
            return False
        d = rd / "analysis" / "_done.json"
        if not d.exists() or "qual" not in json.load(open(d)):
            return False
        if a.select_on_val and tg == "saga":
            dv = rd / "analysis_val" / "_done.json"
            return dv.exists() and "interp" in json.load(open(dv))
        return True
    if a.mode == "tune":
        for act, gl in jobs:
            if not (runs / "lrs" / f"{tag(act, gl)}.json").exists():
                print(act, gl)
    elif a.mode == "train":      # seed-major order: a partially finished study stays balanced across methods
        for fold in a.folds:
            for seed in a.seeds:
                for act, gl in jobs:
                    tg = tag(act, gl); rd = runs / a.dataset / tg / f"fold{fold}_seed{seed}"
                    if not a.incomplete or not finished(rd, tg):
                        print(act, gl, fold, seed)
    else:
        print(f"{'method':14s} " + " ".join(f"f{f}" for f in a.folds))
        for act, gl in jobs:
            tg = tag(act, gl)
            cells = [sum(finished(runs / a.dataset / tg / f"fold{f}_seed{s}", tg) for s in a.seeds) for f in a.folds]
            print(f"{tg:14s} " + " ".join(f"{c}/{len(a.seeds)}" for c in cells))


if __name__ == "__main__":
    main()
