"""Train one (activation, fold, seed) run and evaluate it on the held-out test fold.
Usage:  python train.py --data_root /path/BUSI --act saga --fold 0 --seed 0 --out_dir runs
Smoke:  python train.py --dataset synthetic --act saga --epochs 2 --base 8 --size 64 --out_dir /tmp/runs"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from data import get_data, augment, seed_everything
from models import build_model, count_params
from gates import GateTap
from metrics import predict_dataset, per_image_table, summarize, val_score


def code_hash(files=("data.py", "models.py", "metrics.py", "gates.py", "saga_backend.py", "train.py")):
    """Fingerprint of the training-relevant code. Stored in every run's config; the driver retrains if it changed, so a study
    can never silently mix code versions."""
    h = hashlib.sha256()
    for f in files:
        h.update((Path(__file__).parent / f).read_bytes())
    return h.hexdigest()[:16]


def env_info():
    import platform, socket
    try:
        import saga as _s; sv = getattr(_s, "__version__", None)
    except Exception:
        sv = None
    return dict(host=socket.gethostname(), slurm_job=os.environ.get("SLURM_JOB_ID"), slurm_array_task=os.environ.get("SLURM_ARRAY_TASK_ID"),
                gpu=(torch.cuda.get_device_name(0) if torch.cuda.is_available() else None), torch=torch.__version__, cuda=torch.version.cuda,
                saga=sv, python=platform.python_version(), saga_backend=__import__('saga_backend').current())


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="busi", choices=["busi", "synthetic"])
    p.add_argument("--data_root", default=None); p.add_argument("--size", type=int, default=256)
    p.add_argument("--n_folds", type=int, default=5); p.add_argument("--fold", type=int, default=0)
    p.add_argument("--fold_file", default=None, help="A4.9.10.3: CSV stem,fold,group with official test folds and patient groups")
    p.add_argument("--split_seed", type=int, default=0); p.add_argument("--dup_thr", type=int, default=32)
    p.add_argument("--act", default="saga"); p.add_argument("--base", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=100); p.add_argument("--bs", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--lr_file", default=None, help="json {act: lr} from tuning")
    p.add_argument("--wd", type=float, default=1e-4); p.add_argument("--patience", type=int, default=25)
    p.add_argument("--lambda_seg", type=float, default=0.5, help="loss = lam*seg + (1-lam)*cls (+ gate term); ablate it")
    p.add_argument("--gate_loss", default="none", choices=["none", "image", "mask"],
                   help="none = gate is free (default, recommended); image = original draft's label-level consistency; "
                        "mask = lesion-mask-supervised effect map (explanation-supervised upper bound)")
    p.add_argument("--gate_w", type=float, default=0.1); p.add_argument("--gate_tau", type=float, default=0.5)
    p.add_argument("--aug_speckle", type=float, default=0.0, help="prob. of speckle augmentation")
    p.add_argument("--amp", action="store_true", help="fp16 autocast (untested with the SAGA Triton kernel; off by default)")
    p.add_argument("--no_test", action="store_true", help="tuning mode: skip test evaluation")
    p.add_argument("--out_dir", default="runs"); p.add_argument("--n_synth", type=int, default=240)
    p.add_argument("--run_name", default=None)
    p.add_argument("--val_folds", type=int, default=5, help="nested split of the train pool: 5 -> 64/16/20 train/val/test")
    p.add_argument("--val_score", default="primary", choices=["primary", "legacy"], help="checkpoint-selection score, see metrics.val_score")
    p.add_argument("--deterministic", action="store_true", help="deterministic cuDNN/torch algorithms (slower; not bit-identical across hardware)")
    a = p.parse_args(argv)
    assert 0 <= a.fold < a.n_folds, f"fold={a.fold} out of range for n_folds={a.n_folds}"
    return a


def tag_of(a):
    return a.act + ("" if a.gate_loss == "none" else f"_gl{a.gate_loss}")


def seg_loss(logits, mask):
    bce = F.binary_cross_entropy_with_logits(logits, mask)
    p, t = torch.sigmoid(logits).flatten(1), mask.flatten(1)
    dice = 1 - (2 * (p * t).sum(1) + 1) / (p.sum(1) + t.sum(1) + 1)  # per-image: empty-GT images are penalised for any output
    return bce + dice.mean()


def gate_loss_fn(tap, mask, labels, mode, tau, hw):
    recs = [r for r in tap.records if not r["name"].startswith("cls_head")]
    deep = [r for r in recs if hw / r["out"].shape[-1] >= 4]
    if not deep:
        return mask.new_zeros(())
    if mode == "image":  # original draft: mean gate energy low on normal, >= tau on tumour
        en = torch.stack([r["gate"].mean((1, 2, 3)) for r in deep]).mean(0)
        normal = (labels == 0).float()
        return (normal * en).mean() + ((1 - normal) * F.relu(tau - en)).mean()
    E = torch.stack([F.interpolate((r["out"] - r["x"]).mean(1, keepdim=True), size=mask.shape[-2:], mode="bilinear", align_corners=False)
                     for r in deep]).mean(0)
    E = E / (E.flatten(1).amax(1).view(-1, 1, 1, 1) + 1e-6)
    les = (labels > 0).float().view(-1, 1, 1, 1)
    bce = F.binary_cross_entropy(E.clamp(1e-4, 1 - 1e-4), mask, reduction="none").mean((1, 2, 3))
    return (bce * les.flatten()).sum() / (les.sum() + 1e-6)


def main(argv=None):
    a = get_args(argv)
    seed_everything(a.seed, a.deterministic)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = Path(a.out_dir) / a.dataset / tag_of(a) / f"fold{a.fold}_seed{a.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if a.lr_file and Path(a.lr_file).exists():
        a.lr = json.load(open(a.lr_file)).get(tag_of(a), a.lr)
    train, val, test, meta = get_data(vars(a), verbose=True)
    print(f"[{tag_of(a)} f{a.fold} s{a.seed}] {dev} | train {len(train)} val {len(val)} test {len(test)} | lr {a.lr}", flush=True)
    model = build_model(a.act, a.base).to(dev)
    n_params = count_params(model)
    if a.act.endswith("_glr10"):   # A1 variant V3: 10x learning rate on the gate convolution only
        gp = [p for n, p in model.named_parameters() if "gate_generator" in n]; op = [p for n, p in model.named_parameters() if "gate_generator" not in n]
        opt = optim.AdamW([dict(params=op, lr=a.lr), dict(params=gp, lr=a.lr * 10)], lr=a.lr, weight_decay=a.wd)
    else:
        opt = optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    warm = max(1, min(3, a.epochs // 10))
    sched = optim.lr_scheduler.LambdaLR(opt, lambda e: (e + 1) / warm if e < warm else 0.5 * (1 + math.cos(math.pi * (e - warm) / max(1, a.epochs - warm))) * 0.99 + 0.01)
    cnt = np.bincount(train.labels, minlength=3).astype(np.float32)
    cw = torch.tensor(cnt.sum() / (3 * np.maximum(cnt, 1)), device=dev)
    scaler = torch.amp.GradScaler(dev, enabled=(a.amp and dev == "cuda"))
    need_gate = a.gate_loss != "none" and "saga" in a.act
    aug_rng = torch.Generator(device=dev).manual_seed(a.seed + 12345)   # isolated augmentation stream
    np_rng = np.random.default_rng(a.seed)
    best, best_ep, hist, bad = -1.0, 0, [], 0
    for ep in range(1, a.epochs + 1):
        model.train(); perm = np_rng.permutation(len(train)); tl, nb, t0 = 0.0, 0, time.time(); ts, tc, tg = 0.0, 0.0, 0.0
        for s in range(0, len(perm) - a.bs + 1, a.bs):
            x, m, y = train.batch(perm[s:s + a.bs], dev)
            x, m = augment(x, m, speckle_p=a.aug_speckle, rng=aug_rng)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev, enabled=(a.amp and dev == "cuda")):
                if need_gate:
                    with GateTap(model) as tap:
                        sl, cl = model(x)
                        lg = gate_loss_fn(tap, m, y, a.gate_loss, a.gate_tau, a.size)
                else:
                    sl, cl = model(x); lg = x.new_zeros(())
                ls, lc = seg_loss(sl.float(), m), F.cross_entropy(cl.float(), y, weight=cw)
                loss = a.lambda_seg * ls + (1 - a.lambda_seg) * lc + a.gate_w * lg
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); tl += float(loss.detach()); nb += 1
            ts += float(ls.detach()); tc += float(lc.detach()); tg += float(lg.detach())
        sched.step()
        sp, cp = predict_dataset(model, val, dev)
        vs = val_score(per_image_table(val, sp, cp), a.val_score)
        hist.append(dict(epoch=ep, train_loss=tl / max(nb, 1), loss_seg=ts / max(nb, 1), loss_cls=tc / max(nb, 1), loss_gate=tg / max(nb, 1), val_score=vs, lr=opt.param_groups[0]["lr"], sec=time.time() - t0))
        print(f"  ep {ep:3d} loss {tl / max(nb, 1):.4f} val {vs:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if vs > best:
            best, best_ep, bad = vs, ep, 0; torch.save(model.state_dict(), run_dir / "best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                break
    with open(run_dir / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0])); w.writeheader(); w.writerows(hist)
    cfg = {**vars(a), "tag": tag_of(a), "n_params": n_params, "train_code_hash": code_hash(), "env": env_info(), "meta": {k: v for k, v in meta.items() if k not in ("test_ids", "split_ids")}}
    json.dump(cfg, open(run_dir / "config.json", "w"), indent=1)
    json.dump(meta["split_ids"], open(run_dir / "split.json", "w"))   # explicit split, independent of sklearn version
    res = dict(val_score=best, best_epoch=best_ep, n_params=n_params)
    if not a.no_test:
        model.load_state_dict(torch.load(run_dir / "best.pt", map_location=dev))
        sp, cp = predict_dataset(model, test, dev)
        rows = per_image_table(test, sp, cp)
        with open(run_dir / "per_image.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        res["test"] = summarize(rows)
        print("  TEST", {k: round(v, 4) for k, v in res["test"].items() if isinstance(v, float)}, flush=True)
    json.dump(res, open(run_dir / "metrics.json", "w"), indent=1)
    return run_dir


if __name__ == "__main__":
    main()
