"""Forest plot of lesion-Dice differences (SAGA minus ReLU, FReLU minus ReLU, SAGA minus FReLU and SAGA minus 1x1 SAGA) in eight settings.
Inputs (saved aggregate result files, read only):
  MAIN_results/frelu_minus_relu.csv    FReLU minus ReLU, recomputed from per-image files 2026-12-28 (BUSI image level, BUS-BRA patient level)
  MAIN_results/busi_B20k.csv           BUSI, both networks (endpoint E1, comparator, mean_diff, lo95, hi95; 20,000 resamples)
  MAIN_results/bra_E1_E2_cells_patient_level.csv       BUS-BRA both architectures (endpoint E1, first, second, mean_diff, lo95, hi95)
Outputs: figures/forest_dice.png, figures/forest_dice.pdf, figures/forest_dice_source.csv (every plotted number).
Run from the project folder: python figures/make_forest.py"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda *x: os.path.join(ROOT, *x)
CONTRASTS = [("relu", "SAGA minus ReLU"), ("frelu", "SAGA minus FReLU"), ("saga_k1", "SAGA minus 1×1 SAGA")]
rows = []
bb = pd.read_csv(P("MAIN_results", "busi_B20k.csv")); bb = bb[bb.endpoint == "E1"]
for _, r in bb.iterrows():
    if r.comparator in dict(CONTRASTS):
        rows.append(dict(dataset="BUSI", arch="U-Net" if r.arch == "unet" else "Attention U-Net", regime=r.regime, contrast=r.comparator, mean=r.mean_diff, lo95=r.lo95, hi95=r.hi95))
br = pd.read_csv(P("MAIN_results", "bra_E1_E2_cells_patient_level.csv")); br = br[br.endpoint == "E1"].copy()
br["first"] = br["first"].str.replace("au_", "", regex=False); br["second"] = br["second"].str.replace("au_", "", regex=False); br = br[br["first"] == "saga"]
for _, r in br.iterrows():
    if r.second in dict(CONTRASTS):
        rows.append(dict(dataset="BUS-BRA", arch="U-Net" if r.arch == "unet" else "Attention U-Net", regime=r.regime, contrast=r.second, mean=r.mean_diff, lo95=r.lo95, hi95=r.hi95))
fm = pd.read_csv(P("MAIN_results", "frelu_minus_relu.csv")); fm = fm[fm.contrast == "frelu_minus_relu"]
for _, r in fm.iterrows():
    rows.append(dict(dataset=r.dataset, arch="U-Net" if r.arch == "unet" else "Attention U-Net", regime=r.regime, contrast="frelu_relu", mean=r.mean_diff, lo95=r.lo95, hi95=r.hi95))
D = pd.DataFrame(rows)
assert len(D) == 32, len(D)                                       # 8 settings x 4 contrasts
D.to_csv(P("figures", "forest_dice_source.csv"), index=False)

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"BUSI": "#257de0", "BUS-BRA": "#f47230"}                  # categorical slots 1 and 2 of the validated default palette
MK = {"clean": "o", "mild": "s"}
order = [(d, a, r) for d in ("BUSI", "BUS-BRA") for a in ("U-Net", "Attention U-Net") for r in ("clean", "mild")]
ypos = {k: i for i, k in enumerate(reversed(order))}            # first setting at the top
PANELS = [("relu", "SAGA minus ReLU"), ("frelu_relu", "FReLU minus ReLU"), ("frelu", "SAGA minus FReLU"), ("saga_k1", "SAGA minus 1×1 SAGA")]
fig, axes = plt.subplots(1, 4, figsize=(13.2, 4.3), sharey=True)
lim = max(0.06, float(np.nanmax(np.abs(D[["lo95", "hi95"]].values))) * 1.08)
for k_, (ax, (c, title)) in enumerate(zip(axes, PANELS)):
    ax.axvspan(-0.02, 0.02, color="#f0f0f0", zorder=0)
    ax.axvline(0, color=INK2, lw=1, zorder=1)
    for (d, a, r), y in ypos.items():
        x = D[(D.dataset == d) & (D.arch == a) & (D.regime == r) & (D.contrast == c)].iloc[0]
        ax.plot([x.lo95, x.hi95], [y, y], color=COL[d], lw=2, solid_capstyle="round", zorder=2)
        ax.plot(x["mean"], y, MK[r], color=COL[d], ms=5.5, mec="white", mew=0.8, zorder=3)
    ax.set_title(f"({'abcd'[k_]}) {title}", fontsize=11, color=INK, loc="left", pad=8)
    ax.set_xlim(-lim, lim); ax.set_xticks([-0.04, 0, 0.04]); ax.set_xticklabels(["−0.04", "0", "0.04"]); ax.axhline(3.5, color=GRID, lw=1.2, zorder=0); ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_xlabel("Lesion Dice difference, 95% interval", fontsize=9, color=INK2)
    ax.tick_params(colors=INK2, labelsize=8.5, length=0)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
axes[0].set_yticks(list(ypos.values())); axes[0].set_yticklabels([f"{d} · {a} · {r}" for (d, a, r) in ypos], fontsize=9, color=INK)
for ax in axes[1:]: ax.tick_params(left=False)
h = [Line2D([], [], marker="o", color=COL["BUSI"], lw=2, ms=8, label="BUSI"), Line2D([], [], marker="o", color=COL["BUS-BRA"], lw=2, ms=8, label="BUS-BRA"),
     Line2D([], [], marker="o", color=INK2, lw=0, ms=7, label="clean training"), Line2D([], [], marker="s", color=INK2, lw=0, ms=7, label="mild speckle training")]
fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor=INK, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.07, 1, 1))
for ext in ("png", "pdf"): fig.savefig(P("figures", f"forest_dice.{ext}"), dpi=300, bbox_inches="tight", facecolor="white")
print(D.round(4).to_string())
