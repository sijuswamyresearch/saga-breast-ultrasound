"""Do SAGA gates carry class information BEYOND the ordinary features?  (cheap test before building any gate-based head)
Linear probes on frozen, already trained networks. For every run directory it extracts, per image:
  * gate statistics        (SAGA only)  mean/std/max of the channel-mean map and of the channel-max map of each layer's gate
  * activation statistics  (any net)    the same six statistics of each layer's post-activation feature map  <- the fair control
  * pooled head features   (any net)    global-average-pooled features before the classifier (128-d)
and fits a standardised, class-balanced logistic regression on the TRAIN images (C chosen on VAL), evaluated on TEST.
Caveat: the network has seen the train images, so train features are cleaner than test features; the probe is regularised and
C is tuned on validation, but treat absolute numbers cautiously and compare feature sets with each other.
Usage:  python gate_probe.py --run_dirs "runs/busi/saga/fold*_seed*" "runs/busi/relu/fold*_seed*" --out probe.csv"""
from __future__ import annotations
import argparse, glob, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from data import get_data, seed_everything
from evaluate import load_run
from saga import SAGA

DEEP3 = ("down2.conv.act2", "down3.conv.act2", "down4.conv.act2")   # the three deepest encoder scales (1/4, 1/8, 1/16)


def _stats(t):
    """t: (B,C,H,W) -> (B,6): mean/std/max of the channel-mean map and of the channel-max map."""
    a, b = t.mean(1).flatten(1), t.amax(1).flatten(1)
    return torch.stack([a.mean(1), a.std(1), a.amax(1), b.mean(1), b.std(1), b.amax(1)], 1)


@torch.no_grad()
def extract(model, data, dev, bs=16):
    store = {}
    saga_mods = [m for m in model.modules() if isinstance(m, SAGA)]
    prev = [m.return_gate for m in saga_mods]
    for m in saga_mods:
        m.return_gate = True
    hooks = []
    for name, m in model.named_modules():
        if name.split(".")[-1] in ("act1", "act2"):
            def hook(mod, a, o, n=name):
                out, gate = (o[0], o[1]) if isinstance(o, tuple) else (o, None)
                store.setdefault(("act", n), []).append(_stats(out).cpu())
                if gate is not None:
                    store.setdefault(("gate", n), []).append(_stats(gate).cpu())
                if n == "cls_head.act2":
                    store.setdefault(("pool", n), []).append(out.mean((2, 3)).cpu())
            hooks.append(m.register_forward_hook(hook))
    model.eval()
    for s in range(0, len(data), bs):
        x, _, _ = data.batch(np.arange(s, min(s + bs, len(data))), dev)
        model(x)
    for h in hooks:
        h.remove()
    for m, p in zip(saga_mods, prev):
        m.return_gate = p
    return {k: torch.cat(v).numpy() for k, v in store.items()}


def feature_sets(F):
    cat = lambda keys: np.concatenate([F[k] for k in keys], 1) if keys and all(k in F for k in keys) else None
    acts = [k for k in F if k[0] == "act" and not k[1].startswith("cls_head")]
    gates = [k for k in F if k[0] == "gate" and not k[1].startswith("cls_head")]
    pool = [("pool", "cls_head.act2")]
    sets = {"act_stats_deep3": cat([("act", n) for n in DEEP3]), "act_stats_all": cat(acts), "pooled_head": cat(pool)}
    if gates:
        sets["gate_stats_deep3"] = cat([("gate", n) for n in DEEP3])
        sets["gate_stats_all"] = cat(gates)
        sets["pooled_head+gate_stats_all"] = cat(pool + gates)
        sets["pooled_head+act_stats_all"] = cat(pool + acts)
    return {k: v for k, v in sets.items() if v is not None}


def fit_eval(Xtr, ytr, Xva, yva, Xte, yte, grid=(0.001, 0.01, 0.1, 1.0, 10.0), n_boot=200, seed=0):
    sc = StandardScaler().fit(Xtr); Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    best = (-1, None, None)
    for C in grid:
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(Xtr, ytr)
        try:
            v = roc_auc_score(yva, clf.predict_proba(Xva), multi_class="ovr", average="macro", labels=[0, 1, 2])
        except ValueError:
            v = accuracy_score(yva, clf.predict(Xva))
        if v > best[0]:
            best = (v, C, clf)
    _, C, clf = best; P = clf.predict_proba(Xte); pred = P.argmax(1)
    def auc(idx):
        try:
            return roc_auc_score(yte[idx], P[idx], multi_class="ovr", average="macro", labels=[0, 1, 2])
        except ValueError:
            return np.nan
    rng = np.random.default_rng(seed); n = len(yte)
    bs = [auc(rng.integers(0, n, n)) for _ in range(n_boot)]
    return dict(C=C, auc_macro=auc(np.arange(n)), auc_ci_lo=float(np.nanpercentile(bs, 2.5)), auc_ci_hi=float(np.nanpercentile(bs, 97.5)),
                acc=float(accuracy_score(yte, pred)), f1_macro=float(f1_score(yte, pred, average="macro", labels=[0, 1, 2], zero_division=0)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dirs", nargs="+", required=True, help="run directories or glob patterns")
    p.add_argument("--out", default="gate_probe.csv")
    a = p.parse_args(); seed_everything(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dirs = sorted({d for pat in a.run_dirs for d in glob.glob(pat)})
    rows = []
    for rd in dirs:
        if not (Path(rd) / "best.pt").exists():
            continue
        cfg, model, _ = load_run(rd, dev)
        tr, va, te, _ = get_data(cfg)
        F = {n: extract(model, d, dev) for n, d in (("tr", tr), ("va", va), ("te", te))}
        sets = {n: feature_sets(F[n]) for n in F}
        for name in sets["tr"]:
            r = fit_eval(sets["tr"][name], tr.labels, sets["va"][name], va.labels, sets["te"][name], te.labels)
            rows.append(dict(run_dir=rd, tag=cfg["tag"], fold=cfg["fold"], seed=cfg["seed"], feature_set=name, n_features=sets["tr"][name].shape[1], **r))
            print(f"{cfg['tag']:8s} f{cfg['fold']} s{cfg['seed']} {name:28s} AUC {r['auc_macro']:.3f} [{r['auc_ci_lo']:.3f},{r['auc_ci_hi']:.3f}] acc {r['acc']:.3f}", flush=True)
        maj = np.bincount(tr.labels).argmax()
        rows.append(dict(run_dir=rd, tag=cfg["tag"], fold=cfg["fold"], seed=cfg["seed"], feature_set="majority_class", n_features=0, C=np.nan,
                         auc_macro=0.5, auc_ci_lo=np.nan, auc_ci_hi=np.nan, acc=float((te.labels == maj).mean()), f1_macro=float(f1_score(te.labels, np.full(len(te), maj), average="macro", labels=[0, 1, 2], zero_division=0))))
    df = pd.DataFrame(rows); df.to_csv(a.out, index=False)
    if len(df):
        s = df.groupby(["tag", "feature_set"])[["auc_macro", "acc", "f1_macro"]].agg(["mean", "std"]).round(3)
        s.to_csv(Path(a.out).with_name(Path(a.out).stem + "_summary.csv")); print("\n" + s.to_string())


if __name__ == "__main__":
    main()
