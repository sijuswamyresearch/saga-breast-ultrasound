"""A4.7: frozen scoring for the FReLU study (protocol A4.6). Run once after all runs finished: python score_FR.py
Inputs : study_GF/frelu/<act>/<set>/fold*_seed*/{localization,faithfulness,sanity}.csv   (act = frelu, saga; script frelu_study.py)
         study_GF/ablation_frelu/frelu/<set>/fold*_seed*/channel_ablation.csv             (FReLU, script channel_ablation_fr.py)
         study_GF/ablation/<set>/fold*_seed*/channel_ablation.csv                         (SAGA, A4.5)
Outputs: study_GF/results_FR/*.csv and verdicts_FR.json
Estimation as in A4 and A4.5: two-level bootstrap (images x seeds, 2000 resamples), 95% interval for better / worse, 90% interval with margin for equivalence."""
import argparse, glob, json, os
import numpy as np, pandas as pd
A = "/dist_home/siju/AFS"
p = argparse.ArgumentParser(); p.add_argument("--maps", default=f"{A}/study_GF/frelu"); p.add_argument("--abl_frelu", default=f"{A}/study_GF/ablation_frelu/frelu")
p.add_argument("--abl_saga", default=f"{A}/study_GF/ablation"); p.add_argument("--out", default=f"{A}/study_GF/results_FR"); p.add_argument("--sets", nargs="*", default=["unet_clean", "unet_mild", "au_clean", "au_mild"])
p.add_argument("--allow_partial", action="store_true"); a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
SETS = a.sets; ARCH = {"unet_clean": "unet", "unet_mild": "unet", "au_clean": "au", "au_mild": "au"}; MARGIN = 0.02; MARGIN_ABL = 0.05; KS = [0.001, 0.0025, 0.005, 0.01, 0.02, 0.05]; PRIM = 0.01; NB = 2000
V = {}
def boot(M, seed=0):
    n, s = M.shape; rng = np.random.default_rng(seed); v = np.empty(NB)
    for b in range(NB): v[b] = M[np.ix_(rng.integers(0, n, n), rng.integers(0, s, s))].mean()
    q = np.percentile(v, (2.5, 5, 95, 97.5)); return float(M.mean()), float(q[0]), float(q[3]), float(q[1]), float(q[2])   # mean, lo95, hi95, lo90, hi90
def seed_of(d): return int(os.path.basename(d).rsplit("seed", 1)[1])
def read(root, st, name, sub=""):
    fr, dirs = [], sorted(glob.glob(f"{root}/{sub}{st}/fold*_seed*"))
    for d in dirs:
        if os.path.exists(f"{d}/{name}") and os.path.exists(f"{d}/done.json"):
            x = pd.read_csv(f"{d}/{name}"); x["seed"] = seed_of(d); x["run"] = os.path.basename(d); fr.append(x)
    return (pd.concat(fr) if fr else pd.DataFrame()), len(fr)
def mat(df, val): return df.pivot_table(index="id", columns="seed", values=val, aggfunc="mean")
def diff(Ma, Mb, sg=1.0):
    ids, cols = Ma.index.intersection(Mb.index), Ma.columns.intersection(Mb.columns); return (sg * (Ma.loc[ids, cols] - Mb.loc[ids, cols])).dropna(how="any").values
def v_ni(lo95, hi95, lo90):   # EA against Grad-CAM (A4 Q2 rule, margin 0.02)
    return "EA better" if lo95 > 0 else ("other better" if hi95 < 0 else ("EA non-inferior" if lo95 > -MARGIN else "inconclusive"))
def v_eq(m, lo95, hi95, lo90, hi90, mg=MARGIN):
    return "EA better" if lo95 > 0 else ("other better" if hi95 < 0 else ("equivalent" if (lo90 > -mg and hi90 < mg) else "inconclusive"))
LOC = [("auroc", "auroc", 1.0), ("pointing", "pointing", 1.0), ("mass_ratio", "mass_ratio", 1.0), ("topk_iou", "topk_iou", 1.0)]
FAI = [("ins_gain", "ins_gain", 1.0), ("del_gain", "del_gain", 1.0)]
def prep(set_, act):
    L, nl = read(a.maps, set_, "localization.csv", f"{act}/"); F, nf = read(a.maps, set_, "faithfulness.csv", f"{act}/"); S, ns = read(a.maps, set_, "sanity.csv", f"{act}/")
    if len(F):
        F = F[F.baseline == "blur"].copy(); F["ins_gain"] = F.ins_auc - F.ins_rand; F["del_gain"] = F.del_rand - F.del_auc
    return L, F, S, min(nl, nf, ns)
inv, F1, F3, F4, F2 = [], [], [], [], []
for st in SETS:
    Lf, Ff, Sf, nf_ = prep(st, "frelu"); Ls, Fs, Ss, ns_ = prep(st, "saga"); inv.append(dict(set=st, frelu_runs=nf_, saga_runs=ns_, expected=15))
    if (nf_ < 15 or ns_ < 15) and not a.allow_partial: raise SystemExit(f"incomplete runs in {st}: frelu {nf_}, saga {ns_} (use --allow_partial only for dry runs)")
    for task in ("seg", "cls"):
        lf, ff, ls, fs = Lf[Lf.task == task], Ff[Ff.task == task], Ls[Ls.task == task], Fs[Fs.task == task]
        M = lambda df, var, col: mat(df[df.variant == var], col)
        for ctrl in ("sobel", "random"):   # F1: the 12 comparisons of S4 per set (3 measures x 2 tasks x 2 controls)
            for name, df, col, sg in (("auroc", lf, "auroc", 1.0), ("ins_auc", ff, "ins_auc", 1.0), ("del_auc", ff, "del_auc", -1.0)):
                D = diff(M(df, "gea_mid", col), M(df, ctrl, col), sg); m, lo95, hi95, lo90, hi90 = boot(D)
                F1.append(dict(set=st, task=task, control=ctrl, measure=name, n_images=D.shape[0], mean_better_for_ea_mid=m, lo95=lo95, hi95=hi95, ea_mid_beats=bool(lo95 > 0)))
        src = {"auroc": lf, "pointing": lf, "mass_ratio": lf, "topk_iou": lf, "ins_gain": ff, "del_gain": ff}
        for name, col, sg in LOC + FAI:   # F3: EA-mid against Grad-CAM
            D = diff(M(src[name], "gea_mid", col), M(src[name], "gradcam", col), sg)
            m, lo95, hi95, lo90, hi90 = boot(D); F3.append(dict(set=st, task=task, measure=name, n_images=D.shape[0], ea_mid_minus_gradcam=m, lo95=lo95, hi95=hi95, verdict=v_ni(lo95, hi95, lo90)))
        for name, col, sg in LOC + FAI + [("ins_auc", "ins_auc", 1.0), ("del_auc", "del_auc", -1.0)]:   # F4: EA-mid (FReLU nets) minus GEA-mid (SAGA nets), same ids and seeds
            fa = (ff, fs) if (col in ("ins_gain", "del_gain", "ins_auc", "del_auc")) else (lf, ls)
            D = diff(M(fa[0], "gea_mid", col), M(fa[1], "gea_mid", col), sg); m, lo95, hi95, lo90, hi90 = boot(D)
            F4.append(dict(set=st, task=task, measure=name, n_images=D.shape[0], ea_minus_gea=m, lo95=lo95, hi95=hi95, lo90=lo90, hi90=hi90, verdict=v_eq(m, lo95, hi95, lo90, hi90)))
        for act, S in (("frelu", Sf), ("saga", Ss)):   # F2 (and SAGA reference): final-step mean Spearman, mean over runs of the per-run mean
            t = S[S.task == task]; last = t[t.step == t.step.max()]
            for v, g in last.groupby("variant"): F2.append(dict(set=st, act=act, task=task, variant=v, final_step_mean_spearman=float(g.groupby("run").spearman.mean().mean()), n_runs=int(g.run.nunique())))
F1, F3, F4, F2, I = pd.DataFrame(F1), pd.DataFrame(F3), pd.DataFrame(F4), pd.DataFrame(F2), pd.DataFrame(inv)
for n, d in (("F1_controls", F1), ("F3_vs_gradcam", F3), ("F4_ea_vs_gea", F4), ("F2_randomization", F2), ("inventory", I)): d.to_csv(f"{a.out}/{n}.csv", index=False)
# ---------------- F5 channel ablation
ab, ab_s = [], []; ORD = ["gea", "effect", "gradcam", "gea_small", "gea_reverse"]
def pv(d, order, k):
    x = d[(d.order == order) & np.isclose(d.k, k)]; return x.groupby(["id", "seed"]).drop.mean().unstack("seed")
for st in SETS:
    d, nr = read(a.abl_frelu, st, "channel_ablation.csv"); ds, nrs = read(a.abl_saga, st, "channel_ablation.csv")
    inv_row = dict(set=st, ablation_frelu_runs=nr, ablation_saga_runs=nrs)
    if (nr < 15 or nrs < 15) and not a.allow_partial: raise SystemExit(f"incomplete ablation in {st}: {nr}, {nrs}")
    if not len(d): continue
    for k in KS:
        rnd = pv(d, "random", k)
        for o in ORD:
            po = pv(d, o, k); D = diff(po, rnd); m, lo95, hi95, lo90, hi90 = boot(D); ab.append(dict(set=st, comparison=f"{o} minus random", k=k, mean_diff=m, lo95=lo95, hi95=hi95, lo90=lo90, hi90=hi90, mean_drop=float(po.values.mean())))
        if np.isclose(k, PRIM):
            pg = pv(d, "gea", k)
            for o in ("effect", "gradcam"):
                D = diff(pg, pv(d, o, k)); m, lo95, hi95, lo90, hi90 = boot(D); ab.append(dict(set=st, comparison=f"gea minus {o}", k=k, mean_diff=m, lo95=lo95, hi95=hi95, lo90=lo90, hi90=hi90, verdict=v_eq(m, lo95, hi95, lo90, hi90)))
            D = diff(pg, pv(ds, "gea", k)); m, lo95, hi95, lo90, hi90 = boot(D)   # EA drop minus GEA drop (SAGA, A4.5)
            vv = "equivalent" if (lo90 > -MARGIN_ABL and hi90 < MARGIN_ABL) else ("EA higher" if lo95 > 0 else ("GEA higher" if hi95 < 0 else "inconclusive"))
            ab_s.append(dict(set=st, k=k, ea_drop=float(pg.values.mean()), gea_drop_saga=float(pv(ds, "gea", k).values.mean()), diff=m, lo95=lo95, hi95=hi95, lo90=lo90, hi90=hi90, verdict=vv))
AB, ABS = pd.DataFrame(ab), pd.DataFrame(ab_s); AB.to_csv(f"{a.out}/F5_ablation_comparisons.csv", index=False); ABS.to_csv(f"{a.out}/F5_ea_vs_gea_drop.csv", index=False)
# ---------------- verdicts (rules of A4.6.4)
for st in SETS:
    f1 = F1[F1.set == st]; V.setdefault("F1", {})[st] = dict(n=int(len(f1)), n_beaten=int(f1.ea_mid_beats.sum()), valid=bool(f1.ea_mid_beats.all()))
for arch in ("unet", "au"):
    regs = [s for s in SETS if ARCH[s] == arch]
    if not regs: continue
    g = F2[(F2.act == "frelu") & (F2.variant == "gea") & (F2.task == "seg") & F2.set.isin(regs)]
    V.setdefault("F2", {})[arch] = dict(final_step_spearman={r: float(g[g.set == r].final_step_mean_spearman.iloc[0]) for r in regs}, passes=bool((g.final_step_mean_spearman < 0.3).all()))
    f4 = F4[F4.set.isin(regs)]; sh = float(f4.verdict.isin(["equivalent", "EA better"]).mean())
    V.setdefault("F4", {})[arch] = dict(n=int(len(f4)), counts=f4.verdict.value_counts().to_dict(), share_equivalent_or_ea_better=sh, supported=bool(sh >= 0.8))
    f3 = F3[F3.set.isin(regs)]; V.setdefault("F3", {})[arch] = dict(n=int(len(f3)), counts=f3.verdict.value_counts().to_dict())
for st in SETS:
    ex = AB[(AB.comparison == "gea minus random") & (AB.set == st)]
    V.setdefault("F5", {})[st] = dict(k_above_zero=int((ex.lo95 > 0).sum()), informative=bool(((ex.k.round(4) == PRIM) & (ex.lo95 > 0)).any() and (ex.lo95 > 0).sum() >= 4),
                                      vs_saga_verdict=ABS[ABS.set == st].verdict.tolist())
V["summary"] = dict(claim_supported=bool(all(V["F1"][s]["valid"] for s in SETS) and all(V["F2"][r]["passes"] for r in V["F2"]) and all(V["F5"][s]["informative"] for s in SETS) and all(V["F4"][r]["supported"] for r in V["F4"])),
                    rule="A4.6.4: F1 valid, F2 passes, F5 informative in all four sets, F4 supported in both architectures")
json.dump(V, open(f"{a.out}/verdicts_FR.json", "w"), indent=1, default=str); print(I.to_string()); print(json.dumps(V, indent=1, default=str))
