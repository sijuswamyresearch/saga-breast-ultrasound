"""Aggregate stored per-image speckle results into mean lesion Dice per test speckle level (read only, run on the server).
Reads <run>/analysis/speckle_per_image_<level>.csv (columns id, label, dice). Lesion images are label > 0.
Writes one CSV: dataset, arch, regime, arm, level, n_runs, mean_lesion_dice, sd_over_runs. No patient-level data leave the server.
Run on the server: python aggregate_speckle.py --out speckle_curves.csv"""
import argparse, glob, os
import numpy as np, pandas as pd
A = "/dist_home/siju/AFS"
p = argparse.ArgumentParser(); p.add_argument("--out", default="speckle_curves.csv"); a = p.parse_args()
LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
CELLS = []   # (dataset, arch, regime, arm, run glob)
for arm in ("relu", "frelu", "saga", "saga_k1"):
    for reg, d in (("clean", f"{A}/study/runs/busi"), ("mild", f"{A}/study_0.025/runs/busi")):
        CELLS.append(("BUSI", "U-Net", reg, arm, f"{d}/{arm}/fold*_seed*"))
    for reg, d in (("clean", f"{A}/study_A3_stage2/reg0.0/runs/busi"), ("mild", f"{A}/study_A3_stage2/reg0.025/runs/busi")):
        if arm == "saga_k1": CELLS.append(("BUSI", "U-Net", reg, arm, f"{d}/{arm}/fold*_seed*"))
    for reg, d in (("clean", f"{A}/study_A4/reg0.0/runs/busi"), ("mild", f"{A}/study_A4/reg0.025/runs/busi")):
        CELLS.append(("BUSI", "Attention U-Net", reg, arm, f"{d}/au_{arm}/fold*_seed*"))
    for reg, d in (("clean", f"{A}/study_BRA/reg0.0/runs/busi"), ("mild", f"{A}/study_BRA/reg0.025/runs/busi")):
        CELLS.append(("BUS-BRA", "U-Net", reg, arm, f"{d}/{arm}/fold*_seed*"))
        CELLS.append(("BUS-BRA", "Attention U-Net", reg, arm, f"{d}/au_{arm}/fold*_seed*"))
rows = []
for ds, arch, reg, arm, pat in CELLS:
    runs = sorted(glob.glob(pat)); per = {l: [] for l in LEVELS}
    for r in runs:
        ok = all(os.path.exists(f"{r}/analysis/speckle_per_image_{l}.csv") for l in LEVELS)
        if not ok: continue
        for l in LEVELS:
            t = pd.read_csv(f"{r}/analysis/speckle_per_image_{l}.csv"); t = t[t.label > 0]; per[l].append(float(t.dice.mean()))
    n = len(per[0.0])
    if n == 0: continue
    for l in LEVELS:
        rows.append(dict(dataset=ds, arch=arch, regime=reg, arm=arm, level=l, n_runs=n, mean_lesion_dice=float(np.mean(per[l])), sd_over_runs=float(np.std(per[l], ddof=1)) if n > 1 else np.nan))
out = pd.DataFrame(rows); out.to_csv(a.out, index=False)
print(out[out.level == 0.0].pivot_table(index=["dataset", "arch", "arm"], columns="regime", values="n_runs").to_string())
