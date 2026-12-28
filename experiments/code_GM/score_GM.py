"""A4.11 frozen scoring of the gate map (gate_max, gate) from stored files (protocol A4.11). Run once: python score_GM.py
Inputs (read only): <run>/analysis/{localization,faithfulness,sanity_randomization}.csv of the SAGA and AU-SAGA arms, 8 cells of 15 runs.
Outputs: GM_out/{G1_validity,comparisons,G4_randomization,D1_gate_vs_random,inventory}.csv and verdicts_GM.json.
Estimation as in A4.7 and A4.10.5: paired per-image differences, two-level bootstrap (images x seeds, 2000 resamples, seed 0), 95% interval, margin 0.02."""
import argparse, glob, json, os
import numpy as np, pandas as pd
A = "/dist_home/siju/AFS"
CELLS = {  # cell: (dataset, arch, regime, glob of run folders)
    "busi_unet_clean": ("busi", "unet", "clean", f"{A}/study/runs/busi/saga/fold*_seed*"),
    "busi_unet_mild": ("busi", "unet", "mild", f"{A}/study_0.025/runs/busi/saga/fold*_seed*"),
    "busi_au_clean": ("busi", "au", "clean", f"{A}/study_A4/reg0.0/runs/busi/au_saga/fold*_seed*"),
    "busi_au_mild": ("busi", "au", "mild", f"{A}/study_A4/reg0.025/runs/busi/au_saga/fold*_seed*"),
    "bra_unet_clean": ("bra", "unet", "clean", f"{A}/study_BRA/reg0.0/runs/*/saga/fold*_seed*"),
    "bra_unet_mild": ("bra", "unet", "mild", f"{A}/study_BRA/reg0.025/runs/*/saga/fold*_seed*"),
    "bra_au_clean": ("bra", "au", "clean", f"{A}/study_BRA/reg0.0/runs/*/au_saga/fold*_seed*"),
    "bra_au_mild": ("bra", "au", "mild", f"{A}/study_BRA/reg0.025/runs/*/au_saga/fold*_seed*"),
}
p = argparse.ArgumentParser(); p.add_argument("--out", default=f"{A}/study_GM/results"); p.add_argument("--cells", nargs="*", default=list(CELLS))
p.add_argument("--max_runs", type=int, default=0); p.add_argument("--allow_partial", action="store_true")
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
MARGIN, NB, SHARE = 0.02, 2000, 0.8


def boot(M, seed=0):
    n, s = M.shape; rng = np.random.default_rng(seed); v = np.empty(NB)
    for b in range(NB):
        v[b] = M[np.ix_(rng.integers(0, n, n), rng.integers(0, s, s))].mean()
    q = np.percentile(v, (2.5, 97.5)); return float(M.mean()), float(q[0]), float(q[1])


def seed_of(d): return int(os.path.basename(d).rsplit("seed", 1)[1])


def mat(df, val): return df.pivot_table(index="id", columns="seed", values=val, aggfunc="mean")


def diff(Ma, Mb, sign=1.0):
    ids, cols = Ma.index.intersection(Mb.index), Ma.columns.intersection(Mb.columns)
    return sign * (Ma.loc[ids, cols] - Mb.loc[ids, cols]).dropna(how="any").values


def cat(lo, hi): return "first better" if lo > 0 else ("second better" if hi < 0 else ("first non-inferior" if lo > -MARGIN else "inconclusive"))


def read(runs, name):
    fr = []
    for d in runs:
        t = pd.read_csv(f"{d}/analysis/{name}"); t["seed"] = seed_of(d); t["run"] = os.path.basename(d); fr.append(t)
    return pd.concat(fr)


MEAS6 = [("auroc", "L"), ("pointing", "L"), ("mass_ratio", "L"), ("topk_iou", "L"), ("ins_gain", "F"), ("del_gain", "F")]
G1M = [("auroc", "L", 1.0), ("ins_auc", "F", 1.0), ("del_auc", "F", -1.0)]
g1, comp, g4, d1, inv = [], [], [], [], []
for cell in a.cells:
    ds, arch, reg, pat = CELLS[cell]; runs = sorted(glob.glob(pat))
    if a.max_runs: runs = runs[: a.max_runs]
    inv.append(dict(cell=cell, runs=len(runs), expected=15))
    if len(runs) < 15 and not a.max_runs and not a.allow_partial: raise SystemExit(f"{cell}: {len(runs)} runs, expected 15")
    L, F = read(runs, "localization.csv"), read(runs, "faithfulness.csv")
    F = F.copy(); F["ins_gain"] = F.ins_auc - F.ins_rand; F["del_gain"] = F.del_rand - F.del_auc
    for bl in ("blur", "mean"):
        Fb = F[F.baseline == bl]
        for task in ("seg", "cls"):
            def M(v, meas, kind): d = (L if kind == "L" else Fb); d = d[(d.task == task) & (d.variant == v)]; return mat(d, meas)
            for first, second, label in (("gate_max", "gea_mid", "G2"), ("gate_max", "gradcam", "G3")):
                for meas, kind in MEAS6:
                    D = diff(M(first, meas, kind), M(second, meas, kind)); m, lo, hi = boot(D)
                    comp.append(dict(cell=cell, dataset=ds, arch=arch, regime=reg, baseline=bl, task=task, comparison=label, first=first, second=second, measure=meas,
                                     n_images=D.shape[0], n_seeds=D.shape[1], mean_diff=m, lo95=lo, hi95=hi, category=cat(lo, hi)))
            if bl == "blur":
                for first, label, rows_ in (("gate_max", "G1", g1), ("gate", "D1", d1)):
                    for ctrl in ("sobel", "random"):
                        if first == "gate" and ctrl == "sobel": continue
                        for meas, kind, sg in G1M:
                            D = diff(M(first, meas, kind), M(ctrl, meas, kind), sg); m, lo, hi = boot(D)
                            rows_.append(dict(cell=cell, dataset=ds, arch=arch, regime=reg, task=task, map=first, control=ctrl, measure=meas, n_images=D.shape[0],
                                              mean_better_for_map=m, lo95=lo, hi95=hi, map_beats=bool(lo > 0)))
    S = read(runs, "sanity_randomization.csv")
    for task in ("seg", "cls"):
        t = S[S.task == task]; last = t[t.step == t.step.max()]
        for v, g in last.groupby("variant"):
            if v in ("gate_max", "gate"):
                m_ = float(g.groupby("run").spearman.mean().mean()); g4.append(dict(cell=cell, dataset=ds, arch=arch, regime=reg, task=task, variant=v, final_step_mean_spearman=m_, n_runs=g.run.nunique(), passes_lt_0p3=bool(m_ < 0.3)))
G1, C, G4, D1, INV = pd.DataFrame(g1), pd.DataFrame(comp), pd.DataFrame(g4), pd.DataFrame(d1), pd.DataFrame(inv)
for n, d in (("G1_validity", G1), ("comparisons", C), ("G4_randomization", G4), ("D1_gate_vs_random", D1), ("inventory", INV)): d.to_csv(f"{a.out}/{n}.csv", index=False)
V = {"G1": {}, "G2": {}, "G3": {}, "G4": {}, "D1": {}}
for (ds, arch), g in G1.groupby(["dataset", "arch"]):
    f = g[g.map_beats == False][["cell", "task", "control", "measure"]].to_dict("records")
    V["G1"][f"{ds}_{arch}"] = dict(n=int(len(g)), n_beaten=int(g.map_beats.sum()), per_cell={c: int(x.map_beats.sum()) for c, x in g.groupby("cell")}, verdict="supported" if len(f) == 0 else "not supported", failed=f)
for label in ("G2", "G3"):
    for (ds, arch), g in C[(C.comparison == label) & (C.baseline == "blur")].groupby(["dataset", "arch"]):
        c = g.category.value_counts().to_dict(); n = len(g); ok = c.get("first better", 0) + c.get("first non-inferior", 0)
        V[label][f"{ds}_{arch}"] = dict(n=n, counts=c, share_better_or_noninferior=ok / n, verdict=("comparable" if ok / n >= SHARE else "not comparable") if label == "G2" else "counts only")
    for (ds, arch), g in C[(C.comparison == label) & (C.baseline == "mean")].groupby(["dataset", "arch"]):
        V[label][f"{ds}_{arch}_mean_baseline_counts"] = g.category.value_counts().to_dict()
for (ds, arch), g in G4.groupby(["dataset", "arch"]):
    gm = g[g.variant == "gate_max"]; V["G4"][f"{ds}_{arch}"] = dict(passes=int(gm.passes_lt_0p3.sum()), of=int(len(gm)), values={f"{r.regime}_{r.task}": round(r.final_step_mean_spearman, 3) for r in gm.itertuples()})
for (ds, arch), g in D1.groupby(["dataset", "arch"]):
    V["D1"][f"{ds}_{arch}"] = dict(n=int(len(g)), n_gate_beats_random=int(g.map_beats.sum()))
json.dump(V, open(f"{a.out}/verdicts_GM.json", "w"), indent=1)
print(INV.to_string()); print("rows", len(G1), len(C), len(G4), len(D1))
if not a.max_runs: print(json.dumps(V, indent=1))
