"""Score the post hoc gate-free control (protocol A4.4). python score_GF.py"""
import glob, os, re, json
import numpy as np, pandas as pd
A = "/dist_home/siju/AFS/study_GF"; SETS = ["unet_clean", "unet_mild", "au_clean", "au_mild"]; PAIRS = [("gea", "gea_g1"), ("gea_mid", "gea_g1_mid")]
MEAS = ["auroc", "pointing", "mass_ratio", "topk_iou", "ins_gain", "del_gain"]; MARGIN = 0.02; NB = 2000
def boot(M, qs, seed=0):
    n, s = M.shape; rng = np.random.default_rng(seed); v = np.empty(NB)
    for b in range(NB):
        v[b] = M[np.ix_(rng.integers(0, n, n), rng.integers(0, s, s))].mean()
    return np.percentile(v, qs)
def load(kind, st):
    fr = []
    for d in sorted(glob.glob(f"{A}/{st}/fold*_seed*")):
        f = f"{d}/{kind}.csv"
        if os.path.exists(f"{d}/done.json") and os.path.exists(f):
            x = pd.read_csv(f); x["seed"] = int(d.rsplit("seed", 1)[1]); x["fold"] = int(d.rsplit("fold", 1)[1].split("_")[0]); fr.append(x)
    return pd.concat(fr) if fr else pd.DataFrame()
rows, rk, inv = [], [], []
for st in SETS:
    L, F_, R = load("localization", st), load("faithfulness", st), load("rank_corr", st)
    inv.append(dict(set=st, runs_loc=L.groupby(["fold", "seed"]).ngroups if len(L) else 0, expected=15))
    if len(F_):
        F_["ins_gain"] = F_["ins_auc"] - F_["ins_rand"]; F_["del_gain"] = F_["del_rand"] - F_["del_auc"]
    for task in ("seg", "cls"):
        for u, w in PAIRS:
            for m in MEAS:
                D = L if m in ("auroc", "pointing", "mass_ratio", "topk_iou") else F_
                if not len(D): continue
                d = D[(D.task == task)]
                a, b = [d[d.variant == v].pivot_table(index="id", columns="seed", values=m) for v in (u, w)]
                ids, cols = a.index.intersection(b.index), a.columns.intersection(b.columns)
                M = (a.loc[ids, cols] - b.loc[ids, cols]).dropna(how="any").values
                if M.size == 0: continue
                lo95, hi95 = boot(M, (2.5, 97.5)); lo90, hi90 = boot(M, (5, 95)); mg = MARGIN * (abs(a.loc[ids, cols].values.mean()) if m == "mass_ratio" else 1.0)
                v = "gate adds" if lo95 > 0 else ("gate-free better" if hi95 < 0 else ("equivalent" if (lo90 > -mg and hi90 < mg) else "inconclusive"))
                rows.append(dict(set=st, task=task, pair=f"{u} minus {w}", measure=m, n_images=M.shape[0], n_seeds=M.shape[1], mean_diff=M.mean(), lo95=lo95, hi95=hi95, lo90=lo90, hi90=hi90, margin=mg, verdict=v))
    if len(R):
        for (t, pr), g in R.groupby(["task", "pair"]):
            rk.append(dict(set=st, task=t, pair=pr, n=len(g), mean_spearman=g.spearman.mean(), min_spearman=g.spearman.min(), share_ge_095=float((g.spearman >= 0.95).mean())))
res, rkd, invd = pd.DataFrame(rows), pd.DataFrame(rk), pd.DataFrame(inv)
os.makedirs(f"{A}/results", exist_ok=True); res.to_csv(f"{A}/results/gate_free_vs_gea.csv", index=False); rkd.to_csv(f"{A}/results/rank_correlation.csv", index=False); invd.to_csv(f"{A}/results/inventory.csv", index=False)
print(invd.to_string()); print(rkd.round(4).to_string())
if len(res):
    print(res.groupby(["pair", "verdict"]).size().unstack(fill_value=0).to_string()); print(res.groupby(["set", "verdict"]).size().unstack(fill_value=0).to_string())
