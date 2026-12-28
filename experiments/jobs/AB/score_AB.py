"""A4.10 frozen scoring (protocol A4.10.5). Run once after all 60 runs have finished: python score_AB.py
Inputs : study_AB/<set>/fold*_seed*/{localization,faithfulness,channel_agree,map_agree}.csv and done.json   (script run_AB.py)
Outputs: study_AB/results/*.csv and verdicts_AB.json
Estimation as in A4 Q2 and A4.7: paired per-image differences, two-level bootstrap (images x seeds, 2000 resamples), 95% interval.
Categories as in Q2 (margin 0.02 in the unit of the measure): first better if lo95 > 0, second better if hi95 < 0, first non-inferior if lo95 > -0.02, else inconclusive."""
import argparse, glob, json, os
import numpy as np, pandas as pd
A = "/dist_home/siju/AFS"
p = argparse.ArgumentParser(); p.add_argument("--root", default=f"{A}/study_AB"); p.add_argument("--out", default=f"{A}/study_AB/results")
p.add_argument("--sets", nargs="*", default=["unet_clean", "unet_mild", "au_clean", "au_mild"]); p.add_argument("--allow_partial", action="store_true")
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
ARCH = {"unet_clean": "unet", "unet_mild": "unet", "au_clean": "au", "au_mild": "au"}; MARGIN = 0.02; NB = 2000; SHARE = 0.8


def boot(M, seed=0):
    n, s = M.shape; rng = np.random.default_rng(seed); v = np.empty(NB)
    for b in range(NB):
        v[b] = M[np.ix_(rng.integers(0, n, n), rng.integers(0, s, s))].mean()
    q = np.percentile(v, (2.5, 97.5)); return float(M.mean()), float(q[0]), float(q[1])


def seed_of(d): return int(os.path.basename(d).rsplit("seed", 1)[1])


def read(st, name):
    fr, n = [], 0
    for d in sorted(glob.glob(f"{a.root}/{st}/fold*_seed*")):
        if os.path.exists(f"{d}/done.json") and os.path.exists(f"{d}/{name}"):
            n += 1
            try:
                x = pd.read_csv(f"{d}/{name}")
            except pd.errors.EmptyDataError:
                continue
            x["seed"] = seed_of(d); x["run"] = os.path.basename(d); fr.append(x)
    return (pd.concat(fr) if fr else pd.DataFrame()), n


def mat(df, val): return df.pivot_table(index="id", columns="seed", values=val, aggfunc="mean")


def diff(Ma, Mb):
    ids, cols = Ma.index.intersection(Mb.index), Ma.columns.intersection(Mb.columns)
    return (Ma.loc[ids, cols] - Mb.loc[ids, cols]).dropna(how="any").values


def cat(lo95, hi95): return "first better" if lo95 > 0 else ("second better" if hi95 < 0 else ("first non-inferior" if lo95 > -MARGIN else "inconclusive"))


MEAS = [("auroc", "L"), ("pointing", "L"), ("mass_ratio", "L"), ("topk_iou", "L"), ("ins_gain", "F"), ("del_gain", "F")]
PAIRS = [("gea_mid", "abc", "QA_primary"), ("gea_mid", "abc_effect", "QA_secondary"), ("gradcam", "abc", "desc_gradcam_vs_abc"), ("abc", "abc_effect", "desc_abc_vs_abc_effect")]
rows, inv, qb, mpa = [], [], [], []
for st in a.sets:
    L, nl = read(st, "localization.csv"); F, nf = read(st, "faithfulness.csv"); Q, nq = read(st, "channel_agree.csv"); Mp, nm = read(st, "map_agree.csv")
    inv.append(dict(set=st, runs_localization=nl, runs_faithfulness=nf, runs_channel_agree=nq, runs_map_agree=nm, expected=15))
    if min(nl, nf, nq, nm) < 15 and not a.allow_partial:
        raise SystemExit(f"incomplete runs in {st}: {nl}, {nf}, {nq}, {nm} (use --allow_partial only for dry runs)")
    if len(F):
        F = F.copy(); F["ins_gain"] = F.ins_auc - F.ins_rand; F["del_gain"] = F.del_rand - F.del_auc
    for bl in ("blur", "mean"):
        Fb = F[F.baseline == bl] if len(F) else F
        for task in ("seg", "cls"):
            for first, second, label in PAIRS:
                for meas, kind in MEAS:
                    D0 = L if kind == "L" else Fb
                    d = D0[D0.task == task]
                    M = lambda v: mat(d[d.variant == v], meas)
                    D = diff(M(first), M(second)); m, lo95, hi95 = boot(D)
                    rows.append(dict(set=st, arch=ARCH[st], baseline=bl, task=task, comparison=label, first=first, second=second, measure=meas,
                                     n_images=D.shape[0], n_seeds=D.shape[1], mean_diff=m, lo95=lo95, hi95=hi95, category=cat(lo95, hi95)))
    if len(Q):
        for c in ("spearman_effect_removal", "spearman_zero_removal"):
            qb.append(dict(set=st, quantity=c, n_images=int(Q[c].notna().sum()), mean=float(Q[c].mean()), q25=float(Q[c].quantile(0.25)), median=float(Q[c].median()), q75=float(Q[c].quantile(0.75))))
    if len(Mp):
        for (t, pr), g in Mp.groupby(["task", "pair"]):
            mpa.append(dict(set=st, task=t, pair=pr, n=len(g), mean_spearman=float(g.spearman.mean()), min_spearman=float(g.spearman.min())))
R, QB, MP, INV = pd.DataFrame(rows), pd.DataFrame(qb), pd.DataFrame(mpa), pd.DataFrame(inv)
for n, d in (("comparisons", R), ("channel_agreement", QB), ("map_agreement", MP), ("inventory", INV)): d.to_csv(f"{a.out}/{n}.csv", index=False)
V = {}
for label in ("QA_primary", "QA_secondary"):
    for bl in ("blur", "mean"):
        res = {}
        for arch in ("unet", "au"):
            d = R[(R.comparison == label) & (R.baseline == bl) & (R.arch == arch)]
            c = d.category.value_counts().to_dict(); n = len(d); ok = c.get("first better", 0) + c.get("first non-inferior", 0)
            res[arch] = dict(n=n, counts=c, share_better_or_noninferior=ok / n if n else None, meets_80_percent=bool(n and ok / n >= SHARE))
        sup = all(r["meets_80_percent"] for r in res.values())
        V[f"{label}_{bl}"] = dict(by_architecture=res, verdict=("supported" if sup else "not supported"), rule="GEA-mid first better or non-inferior in at least 80 percent of 24 comparisons per architecture",
                                  verdict_status=("pre-specified verdict" if (label == "QA_primary" and bl == "blur") else "secondary, reported with counts"))
for label in ("desc_gradcam_vs_abc", "desc_abc_vs_abc_effect"):
    for bl in ("blur", "mean"):
        V[f"{label}_{bl}"] = {arch: R[(R.comparison == label) & (R.baseline == bl) & (R.arch == arch)].category.value_counts().to_dict() for arch in ("unet", "au")}
json.dump(V, open(f"{a.out}/verdicts_AB.json", "w"), indent=1)
print(INV.to_string()); print(json.dumps(V, indent=1)); print(QB.round(3).to_string()); print(MP.round(3).to_string())
