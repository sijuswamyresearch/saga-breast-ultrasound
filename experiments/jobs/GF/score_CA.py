"""Score the post hoc channel-ablation test (protocol A4.5 and A4.5.1). python score_CA.py"""
import glob, os
import numpy as np, pandas as pd
A = "/dist_home/siju/AFS/study_GF"; SETS = ["unet_clean", "unet_mild", "au_clean", "au_mild"]; KS = [0.001, 0.0025, 0.005, 0.01, 0.02, 0.05]; PRIM = 0.01; NB = 2000
ORD = ["gea", "gea_g1", "gradcam", "effect", "gea_small", "gea_reverse"]; OTHERS = ["gea_g1", "gradcam", "effect"]
def boot(M, qs, seed=0):
    n, s = M.shape; rng = np.random.default_rng(seed); v = np.empty(NB)
    for b in range(NB): v[b] = M[np.ix_(rng.integers(0, n, n), rng.integers(0, s, s))].mean()
    return np.percentile(v, qs)
def pivot(d, order, k):
    x = d[(d.order == order) & np.isclose(d.k, k)]
    return x.groupby(["id", "seed"]).drop.mean().unstack("seed")
def summ(M):
    lo95, hi95 = boot(M, (2.5, 97.5)); lo90, hi90 = boot(M, (5, 95)); return M.mean(), lo95, hi95, lo90, hi90
rows, desc, inv = [], [], []
for st in SETS:
    fr = []
    for dd in sorted(glob.glob(f"{A}/ablation/{st}/fold*_seed*")):
        if os.path.exists(f"{dd}/done.json"):
            x = pd.read_csv(f"{dd}/channel_ablation.csv"); x["seed"] = int(dd.rsplit("seed", 1)[1]); fr.append(x)
    inv.append(dict(set=st, runs=len(fr), expected=15))
    if not fr: continue
    d = pd.concat(fr)
    for k in KS:
        rnd = pivot(d, "random", k)
        for o in ORD:
            po = pivot(d, o, k); ids, cols = po.index.intersection(rnd.index), po.columns.intersection(rnd.columns)
            desc.append(dict(set=st, order=o, k=k, mean_drop=po.loc[ids, cols].values.mean(), mean_random_drop=rnd.loc[ids, cols].values.mean()))
            M = (po.loc[ids, cols] - rnd.loc[ids, cols]).dropna(how="any").values; m, l95, h95, l90, h90 = summ(M)
            rows.append(dict(set=st, comparison=f"{o} minus random", k=k, n_images=M.shape[0], n_seeds=M.shape[1], mean_diff=m, lo95=l95, hi95=h95, lo90=l90, hi90=h90))
        if np.isclose(k, PRIM):
            pg = pivot(d, "gea", k)
            for o in OTHERS:
                po = pivot(d, o, k); ids, cols = pg.index.intersection(po.index), pg.columns.intersection(po.columns)
                M = (pg.loc[ids, cols] - po.loc[ids, cols]).dropna(how="any").values; m, l95, h95, l90, h90 = summ(M)
                v = "GEA better" if l95 > 0 else ("other better" if h95 < 0 else ("equivalent" if (l90 > -0.02 and h90 < 0.02) else "inconclusive"))
                rows.append(dict(set=st, comparison=f"gea minus {o}", k=k, n_images=M.shape[0], n_seeds=M.shape[1], mean_diff=m, lo95=l95, hi95=h95, lo90=l90, hi90=h90, verdict=v))
R, D, I = pd.DataFrame(rows), pd.DataFrame(desc), pd.DataFrame(inv)
os.makedirs(f"{A}/results_CA", exist_ok=True); R.to_csv(f"{A}/results_CA/ablation_comparisons.csv", index=False); D.to_csv(f"{A}/results_CA/ablation_mean_drops.csv", index=False); I.to_csv(f"{A}/results_CA/inventory.csv", index=False)
print(I.to_string())
if len(R):
    ex = R[R.comparison == "gea minus random"]; summary = []
    for st, g in ex.groupby("set"):
        summary.append(dict(set=st, informative=bool(((g.k.round(4) == PRIM) & (g.lo95 > 0)).any() and (g.lo95 > 0).sum() >= 4), k_above_zero=int((g.lo95 > 0).sum())))
    print(pd.DataFrame(summary).to_string())
    neg = R[(R.comparison == "gea_small minus random") & np.isclose(R.k, PRIM)][["set", "mean_diff", "lo90", "hi90"]]; neg["equivalent_to_random_pm0p02"] = (neg.lo90 > -0.02) & (neg.hi90 < 0.02); print(neg.round(4).to_string())
    print(R[R.comparison.str.startswith("gea minus") & R.comparison.str.contains("minus g|minus e")][["set", "comparison", "mean_diff", "lo95", "hi95", "verdict"]].round(4).to_string())
    print(D[np.isclose(D.k, PRIM)].pivot(index="set", columns="order", values="mean_drop").round(3).to_string())
