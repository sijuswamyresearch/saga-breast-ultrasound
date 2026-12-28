"""Protocol A4, Section 6: Stage 2 scoring.  Run ONCE, after all Stage 2 runs have finished.  Reads only saved result files (no retraining).
Usage:  python score_A4.py [--gate_values]            (--gate_values needs a GPU/CPU forward pass over the test images for S3)
Writes study_A4/results/*.csv, verdicts_A4.json and results_A4.md.  Every pre-specified outcome is written, including failures.
Definitions fixed here (sub-addendum A4.2, written before Stage 2):
  * Two-level bootstrap = resample images, then seeds, 2000 draws, 95% percentile interval (90% for equivalence), seed 0; same as the main study.
  * E1 = AU-SAGA minus comparator, lesion-image Dice.  E2 = comparator minus AU-SAGA in the mean Dice drop over test-time speckle levels > 0 (positive = SAGA loses less).
  * Holm correction across the two comparators (AU-ReLU, AU-FReLU), separately per endpoint and regime.  Wilcoxon p on image means is shown, the interval decides.
  * Faithfulness uses the 'blur' baseline as primary ('mean' baseline reported as sensitivity).  Gains: insertion gain = ins_auc - ins_rand,
    deletion gain = del_rand - del_auc (positive = better).  S4 uses the 12 comparisons ins/del AUC and localization AUROC, seg and cls, vs Sobel and random.
  * S5 is judged on the segmentation task (final cascade step, mean Spearman over runs); the classification value is reported next to it.
  * S3 'shallow layers' = SAGA layers with feature-map stride <= 2 (gates.name_stride), per-layer mean over runs of the gate mean and of the gate SD.
  * Normal-tissue rate phi = share of normal images whose raw segmentation attribution maximum is at least the 10th percentile of lesion images (per run, then mean).
"""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd
from scipy import stats

A = "/dist_home/siju/AFS"
REG = {"clean": ("0.0", "study"), "mild": ("0.025", "study_0.025")}
ARMS = ["au_relu", "au_frelu", "au_saga", "au_saga_k1"]; MARGIN = 0.02
p = argparse.ArgumentParser(); p.add_argument("--gate_values", action="store_true"); p.add_argument("--allow_partial", action="store_true"); p.add_argument("--arms", nargs="*", default=ARMS)
p.add_argument("--study", default=f"{A}/study_A4", help="only for dry runs on mock data")
a = p.parse_args(); ARMS = a.arms; STUDY = a.study; OUT = f"{STUDY}/results"; os.makedirs(OUT, exist_ok=True)


# ----------------------------------------------------------------------------- helpers
def boot(M, qs=(2.5, 97.5), n_boot=2000, seed=0):
    """Two-level bootstrap of the mean of an images x seeds matrix."""
    n, s = M.shape; rng = np.random.default_rng(seed); v = np.empty(n_boot)
    for b in range(n_boot):
        v[b] = M[np.ix_(rng.integers(0, n, n), rng.integers(0, s, s))].mean()
    return float(M.mean()), [float(np.percentile(v, q)) for q in qs]


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def wilcox(M):
    d = M.mean(axis=1)
    return float(stats.wilcoxon(d).pvalue) if (d != 0).any() else 1.0


def mat(df, val):
    return df.pivot_table(index="id", columns="seed", values=val, aggfunc="mean")


def diff(Ma, Mb, sign=1.0):
    ids, cols = Ma.index.intersection(Mb.index), Ma.columns.intersection(Mb.columns)
    return (sign * (Ma.loc[ids, cols] - Mb.loc[ids, cols])).dropna(how="any").values


def run_dirs(reg, arm):
    if arm == "saga_k1":    # U-Net counterpart of the k1 arm: A3 Stage 2 (test split)
        pat = f"{A}/study_A3_stage2/reg{REG[reg][0]}/runs/busi/saga_k1/fold*_seed*"
    elif arm.startswith("au_"):
        pat = f"{STUDY}/reg{REG[reg][0]}/runs/busi/{arm}/fold*_seed*"
    else:
        pat = f"{A}/{REG[reg][1]}/runs/busi/{arm}/fold*_seed*"
    return sorted(glob.glob(pat))


def seed_of(d):
    return int(d.rsplit("seed", 1)[1])


def fold_of(d):
    return int(d.rsplit("fold", 1)[1].split("_")[0])


# ----------------------------------------------------------------------------- loading
def load_arm(reg, arm, need_analysis):
    dirs = run_dirs(reg, arm); ok = []
    for d in dirs:
        good = os.path.exists(d + "/per_image.csv") and not os.path.exists(d + "/FAILED") and (not need_analysis or os.path.exists(d + "/analysis/_done.json"))
        if good:
            ok.append(d)
    return ok


status = []; DATA = {}
for reg in REG:
    for arm in ARMS + [x[3:] for x in ARMS]:
        isau = arm.startswith("au_"); dirs = load_arm(reg, arm, need_analysis=(arm != "saga_k1"))   # the U-Net saga_k1 runs of A3 Stage 2 have per-image test results only, no analysis folder
        want = 15; n = len(dirs); status.append(dict(regime=reg, arm=arm, runs_found=n, runs_expected=want))
        DATA[(reg, arm)] = dirs
pd.DataFrame(status).to_csv(f"{OUT}/run_inventory.csv", index=False)
bad = [s for s in status if s["runs_found"] != s["runs_expected"] and (s["arm"].startswith("au_") or s["arm"] in ("relu", "frelu", "saga", "saga_k1"))]
if bad and not a.allow_partial:
    print(pd.DataFrame(bad).to_string()); sys.exit("Incomplete runs: scoring stops (use --allow_partial only for a dry run, never for the reported result).")


def lesion_dice(reg, arm):
    rows = []
    for d in DATA[(reg, arm)]:
        t = pd.read_csv(d + "/per_image.csv"); t = t[t["label"] > 0]; rows.append(pd.DataFrame(dict(id=t["id"], seed=seed_of(d), v=t["dice"])))
    return mat(pd.concat(rows), "v")


def speckle_drop(reg, arm):
    rows = []
    for d in DATA[(reg, arm)]:
        fs = {float(os.path.basename(f)[len("speckle_per_image_"):-4]): pd.read_csv(f).set_index("id") for f in glob.glob(d + "/analysis/speckle_per_image_*.csv")}
        lv = sorted(l for l in fs if l > 0); base = fs[0.0]; keep = base.index[base["label"] > 0]
        m = sum(base.loc[keep, "dice"] - fs[l].loc[keep, "dice"] for l in lv) / len(lv)
        rows.append(pd.DataFrame(dict(id=keep, seed=seed_of(d), v=m.values)))
    return mat(pd.concat(rows), "v")


def per_image_all(reg, arm):
    rows = []
    for d in DATA[(reg, arm)]:
        t = pd.read_csv(d + "/per_image.csv"); t["seed"] = seed_of(d); t["fold"] = fold_of(d); rows.append(t)
    return pd.concat(rows)


def analysis_csv(reg, arm, name):
    rows = []
    for d in DATA[(reg, arm)]:
        t = pd.read_csv(f"{d}/analysis/{name}"); t["seed"] = seed_of(d); t["run"] = os.path.basename(d); rows.append(t)
    return pd.concat(rows)


V = {}   # verdicts

# ----------------------------------------------------------------------------- E1 / E2 inside the Attention U-Net (+ equivalence)
rows = []
for reg in REG:
    dsaga = lesion_dice(reg, "au_saga"); rsaga = speckle_drop(reg, "au_saga")
    for ep in ("E1", "E2"):
        tmp = []
        for comp in [c for c in ("au_relu", "au_frelu", "au_saga_k1") if c in ARMS]:
            if ep == "E1":
                D = diff(dsaga, lesion_dice(reg, comp), +1.0)
            else:
                D = diff(speckle_drop(reg, comp), rsaga, +1.0)
            mu, (lo, hi) = boot(D); _, (l90, h90) = boot(D, qs=(5, 95))
            tmp.append(dict(regime=reg, endpoint=ep, comparator=comp, n_images=D.shape[0], n_seeds=D.shape[1], mean_diff=mu, lo95=lo, hi95=hi, lo90=l90, hi90=h90,
                            excludes_zero=bool(lo > 0 or hi < 0), equivalent_pm0p02=bool(l90 > -MARGIN and h90 < MARGIN), p_wilcoxon=wilcox(D)))
        main_ = [r for r in tmp if r["comparator"] != "au_saga_k1"]   # Holm over the two pre-specified comparators; the k1 row is descriptive
        for r, h in zip(main_, holm([r["p_wilcoxon"] for r in main_])):
            r["p_holm"] = float(h)
        rows += tmp
E = pd.DataFrame(rows); E.to_csv(f"{OUT}/E1_E2_attention_unet.csv", index=False); print(E.round(4).to_string())


def pick(reg, ep, comp):
    r = E[(E.regime == reg) & (E.endpoint == ep) & (E.comparator == comp)]
    return r.iloc[0] if len(r) else None


# S1, S2
if all(pick(r, "E1", "au_frelu") is not None for r in REG):
    V["S1"] = dict(rule="AU-SAGA minus AU-FReLU, E1 95% interval includes zero in both regimes",
                   clean=bool(not pick("clean", "E1", "au_frelu").excludes_zero), mild=bool(not pick("mild", "E1", "au_frelu").excludes_zero))
    V["S1"]["verdict"] = "replicated" if V["S1"]["clean"] and V["S1"]["mild"] else "not replicated"
if all(pick(r, "E1", "au_relu") is not None for r in REG):
    c, m = pick("clean", "E1", "au_relu"), pick("mild", "E1", "au_relu")
    h1, h2 = bool(not c.excludes_zero), bool(m.excludes_zero and m.mean_diff > 0)
    V["S2"] = dict(rule="clean interval of AU-SAGA minus AU-ReLU includes zero AND mild interval excludes zero on the positive side", clean_includes_zero=h1,
                   mild_positive_excluding_zero=h2, verdict="replicated" if h1 and h2 else ("partly replicated" if h1 or h2 else "not replicated"))

# ----------------------------------------------------------------------------- attribution: S4, S5, Q2, normal tissue
def loc_long(reg, arm):
    return analysis_csv(reg, arm, "localization.csv")


def faith_long(reg, arm, bl="blur"):
    t = analysis_csv(reg, arm, "faithfulness.csv"); t = t[t["baseline"] == bl].copy()
    t["ins_gain"] = t["ins_auc"] - t["ins_rand"]; t["del_gain"] = t["del_rand"] - t["del_auc"]; return t


def verdict_ni(lo, hi):
    return "GEA better" if lo > 0 else ("AG better" if hi < 0 else ("GEA non-inferior" if lo > -MARGIN else "inconclusive"))


s4, q2, q2s = [], [], []
if "au_saga" in ARMS:
    for reg in REG:
        L = loc_long(reg, "au_saga")
        for bl in ("blur", "mean"):
            F_ = faith_long(reg, "au_saga", bl)
            for task in ("seg", "cls"):
                l, f = L[L.task == task], F_[F_.task == task]
                def M(df, var, col):
                    return mat(df[df.variant == var], col)
                # S4: GEA-mid against Sobel and random (positive = GEA-mid better)
                for ctrl in ("sobel", "random"):
                    for name, df, col, sg in (("auroc", l, "auroc", 1.0), ("ins_auc", f, "ins_auc", 1.0), ("del_auc", f, "del_auc", -1.0)):
                        D = diff(M(df, "gea_mid", col), M(df, ctrl, col), sg); mu, (lo, hi) = boot(D)
                        s4.append(dict(regime=reg, baseline=bl, task=task, control=ctrl, measure=name, n_images=D.shape[0], mean_better_for_gea_mid=mu, lo95=lo, hi95=hi, gea_mid_beats=bool(lo > 0)))
                # Q2: GEA-mid against the attention-gate maps and Grad-CAM (positive = GEA-mid better)
                for other in ("ag", "ag_fine", "gradcam"):
                    for name, df, col, sg in (("auroc", l, "auroc", 1.0), ("pointing", l, "pointing", 1.0), ("mass_ratio", l, "mass_ratio", 1.0), ("topk_iou", l, "topk_iou", 1.0),
                                              ("ins_gain", f, "ins_gain", 1.0), ("del_gain", f, "del_gain", 1.0)):
                        D = diff(M(df, "gea_mid", col), M(df, other, col), sg); mu, (lo, hi) = boot(D)
                        q2.append(dict(regime=reg, baseline=bl, task=task, other=other, measure=name, n_images=D.shape[0], gea_mid_minus_other=mu, lo95=lo, hi95=hi, verdict=verdict_ni(lo, hi)))
    s4 = pd.DataFrame(s4); q2 = pd.DataFrame(q2); s4.to_csv(f"{OUT}/S4_controls.csv", index=False); q2.to_csv(f"{OUT}/Q2_gea_vs_attention_map.csv", index=False)
    prim = s4[s4.baseline == "blur"]
    V["S4"] = dict(rule="GEA-mid beats Sobel and random on all 12 comparisons (3 measures x seg/cls x 2 controls) in both regimes, lower 95% bound above zero, blur baseline",
                   n_comparisons=int(len(prim)), n_beaten=int(prim.gea_mid_beats.sum()), failed=prim[~prim.gea_mid_beats][["regime", "task", "control", "measure"]].to_dict("records"),
                   verdict="replicated" if bool(prim.gea_mid_beats.all()) else "not replicated")
    print(q2[q2.baseline == "blur"].round(4).to_string())

# S5 and the other maps: weight-randomization check, normal-tissue rate
san, nor = [], []
for reg in REG:
    for arm in ARMS:
        S = analysis_csv(reg, arm, "sanity_randomization.csv")
        for task in ("seg", "cls"):
            t = S[S.task == task]; last = t[t.step == t.step.max()]
            for v, g in last.groupby("variant"):
                san.append(dict(regime=reg, arm=arm, task=task, variant=v, final_step_mean_spearman=float(g.groupby("run").spearman.mean().mean()), n_runs=g.run.nunique(), passes_lt_0p3=bool(g.groupby("run").spearman.mean().mean() < 0.3)))
        N = analysis_csv(reg, arm, "normal_response.csv"); N = N[N.task == "seg"]
        for v, gv in N.groupby("variant"):
            ph = []
            for run, g in gv.groupby("run"):
                les, nm = g[g.label > 0].energy_max, g[g.label == 0].energy_max
                if len(les) and len(nm):
                    ph.append(float((nm >= np.percentile(les, 10)).mean()))
            nor.append(dict(regime=reg, arm=arm, variant=v, phi_mean=float(np.mean(ph)), phi_sd=float(np.std(ph, ddof=1)), n_runs=len(ph)))
san, nor = pd.DataFrame(san), pd.DataFrame(nor); san.to_csv(f"{OUT}/S5_sanity_randomization.csv", index=False); nor.to_csv(f"{OUT}/normal_tissue_rate.csv", index=False)
if "au_saga" in ARMS:
    g = san[(san.arm == "au_saga") & (san.variant == "gea")]
    V["S5"] = dict(rule="full-layer GEA, segmentation task, final-step mean Spearman < 0.3 in both regimes (classification reported beside)",
                   seg={r: float(g[(g.regime == r) & (g.task == "seg")].final_step_mean_spearman.iloc[0]) for r in REG}, cls={r: float(g[(g.regime == r) & (g.task == "cls")].final_step_mean_spearman.iloc[0]) for r in REG})
    V["S5"]["verdict"] = "replicated" if all(v < 0.3 for v in V["S5"]["seg"].values()) else "not replicated"
    ag = san[(san.arm == "au_saga") & (san.variant == "ag") & (san.task == "seg")]
    V["Q2_ag_model_dependence_seg"] = {r: float(ag[ag.regime == r].final_step_mean_spearman.iloc[0]) for r in REG}

# ----------------------------------------------------------------------------- S3 gate values (optional forward pass)
if a.gate_values and "au_saga" in ARMS:
    import torch
    sys.path.insert(0, f"{A}/code_A4")
    from evaluate import load_run
    from gates import GateTap, name_stride
    dev = "cuda" if torch.cuda.is_available() else "cpu"; rows = []
    for reg in REG:
        for d in DATA[(reg, "au_saga")]:
            cfg, model, test = load_run(d, dev, "test"); acc = {}
            with torch.no_grad():
                for s in range(0, len(test), 16):
                    x = test.batch(np.arange(s, min(s + 16, len(test))), dev)[0]
                    with GateTap(model) as tap:
                        model(x)
                    for r in tap.records:
                        acc.setdefault(r["name"], []).append(r["gate"].float().flatten().cpu().numpy()[::7])
            for n, L_ in acc.items():
                g = np.concatenate(L_); rows.append(dict(regime=reg, run=os.path.basename(d), layer=n, stride=name_stride(n), mean=float(g.mean()), sd=float(g.std())))
    G = pd.DataFrame(rows); G.to_csv(f"{OUT}/S3_gate_values.csv", index=False)
    sh = G[G.stride <= 2].groupby(["regime", "layer"])[["mean", "sd"]].mean().reset_index(); sh["ok"] = (sh["mean"] >= 0.80) & (sh["mean"] <= 0.95) & (sh["sd"] < 0.1)
    V["S3"] = dict(rule="every shallow (stride<=2) SAGA layer has run-averaged gate mean in [0.80,0.95] and gate SD < 0.1, in both regimes", n_layers=int(len(sh)), n_ok=int(sh.ok.sum()),
                   failed=sh[~sh.ok].to_dict("records"), verdict="replicated" if bool(sh.ok.all()) else "not replicated")
else:
    V["S3"] = dict(verdict="not computed (run with --gate_values)")

# ----------------------------------------------------------------------------- Q3: architecture, descriptive; false detections; failure analysis
q3 = []
for reg in REG:
    for arm in ARMS:
        D = diff(lesion_dice(reg, arm), lesion_dice(reg, arm[3:]), +1.0); mu, (lo, hi) = boot(D)
        q3.append(dict(regime=reg, arm=arm, vs=arm[3:] + " (U-Net)", n_images=D.shape[0], mean_diff_dice=mu, lo95=lo, hi95=hi))
pd.DataFrame(q3).to_csv(f"{OUT}/Q3_architecture_dice.csv", index=False); print(pd.DataFrame(q3).round(4).to_string())
fd, cls_tab, par = [], [], []
for reg in REG:
    for arm in ARMS + [x[3:] for x in ARMS]:
        T = per_image_all(reg, arm)
        run_fd = T[T.label == 0].groupby(["fold", "seed"]).false_det.mean()
        fd.append(dict(regime=reg, arm=arm, false_det_normal_mean=float(run_fd.mean()), sd=float(run_fd.std(ddof=1)), n_runs=len(run_fd)))
        for c, g in T.groupby("label"):
            cls_tab.append(dict(regime=reg, arm=arm, label=int(c), n=int(g.id.nunique()), dice_mean=float(g.groupby("id").dice.mean().mean()) if c > 0 else np.nan))
        cfgs = [json.load(open(d + "/config.json")) for d in DATA[(reg, arm)][:1]]
        par.append(dict(regime=reg, arm=arm, n_params=cfgs[0]["n_params"]))
pd.DataFrame(fd).to_csv(f"{OUT}/false_detection_normal.csv", index=False); pd.DataFrame(cls_tab).to_csv(f"{OUT}/dice_by_class.csv", index=False); pd.DataFrame(par).drop_duplicates().to_csv(f"{OUT}/parameter_counts.csv", index=False)
if {"au_saga", "au_frelu"} <= set(ARMS):
    fa = []
    for reg in REG:
        s = per_image_all(reg, "au_saga"); f = per_image_all(reg, "au_frelu"); s = s[s.label > 0].groupby("id").agg(label=("label", "first"), s=("dice", "mean")); f = f[f.label > 0].groupby("id").dice.mean().rename("f")
        t = s.join(f); t["saga_minus_frelu"] = t.s - t.f; t["regime"] = reg; fa.append(t.sort_values("saga_minus_frelu").head(10).reset_index())
    pd.concat(fa).to_csv(f"{OUT}/failure_ten_worst_saga_vs_frelu.csv", index=False)

# ----------------------------------------------------------------------------- summary
json.dump(V, open(f"{OUT}/verdicts_A4.json", "w"), indent=1, default=str)
with open(f"{OUT}/results_A4.md", "w") as fh:
    fh.write("# Protocol A4 Stage 2 results (generated by score_A4.py)\n\n## Verdicts\n")
    for k in ("S1", "S2", "S3", "S4", "S5"):
        fh.write(f"- {k}: {V.get(k, {}).get('verdict', 'n/a')}  | {V.get(k, {}).get('rule', '')}\n")
    fh.write("\n## E1 / E2 inside the Attention U-Net\n\n" + E.round(4).to_string(index=False) + "\n")
    if "au_saga" in ARMS:
        fh.write("\n## GEA-mid versus attention-gate map, primary (blur baseline), verdicts per measure\n" + q2[(q2.baseline == "blur") & (q2.other == "ag")].round(4).to_string(index=False) + "\n")
    fh.write("\n## Normal-tissue rate\n" + nor.round(3).to_string(index=False) + "\n\n## Architecture, descriptive (Attention U-Net minus U-Net)\n" + pd.DataFrame(q3).round(4).to_string(index=False) + "\n")
print(json.dumps(V, indent=1, default=str)); print("written to", OUT)
