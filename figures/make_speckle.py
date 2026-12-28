"""Speckle robustness curves: mean lesion Dice against the test speckle level, by activation, for the eight cells.
Input (aggregate file made on the server by aggregate_speckle.py from stored per-image results): figures/speckle_curves.csv
Outputs: figures/speckle_curves.png, figures/speckle_curves.pdf. The plotted numbers are in speckle_curves.csv.
Run from the project folder: python figures/make_speckle.py"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda *x: os.path.join(ROOT, *x)
D = pd.read_csv(P("figures", "speckle_curves.csv"))
SERIES = [("relu", "ReLU", "#191919", "--", "v"), ("frelu", "FReLU", "#00b894", "-", "^"), ("saga", "SAGA", "#257de0", "-", "o"), ("saga_k1", "1×1 SAGA", "#f47230", "-", "s")]
CELLS = [("BUSI", "U-Net"), ("BUSI", "Attention U-Net"), ("BUS-BRA", "U-Net"), ("BUS-BRA", "Attention U-Net")]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
fig, axes = plt.subplots(2, 4, figsize=(12.6, 6.0), sharex=True, sharey=True)
for j, (ds, ar) in enumerate(CELLS):
    for i, reg in enumerate(("clean", "mild")):
        ax = axes[i, j]
        for key, lab, col, ls, mk in SERIES:
            s = D[(D.dataset == ds) & (D.arch == ar) & (D.regime == reg) & (D.arm == key)].sort_values("level")
            if len(s): ax.plot(s.level, s.mean_lesion_dice, color=col, ls=ls, marker=mk, ms=5, lw=1.9, mec="white", mew=0.6, zorder=3)
        ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
        ax.tick_params(colors=INK2, labelsize=8.5, length=0)
        for s_ in ("top", "right", "left"): ax.spines[s_].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        if i == 0: ax.set_title(f"({'abcd'[j]}) {ds}, {ar}", fontsize=10, color=INK, loc="left")
        if j == 0: ax.set_ylabel(f"Lesion Dice\n({'clean' if reg == 'clean' else 'mild speckle'} training)", fontsize=9, color=INK2)
        if i == 1: ax.set_xlabel("Test speckle level", fontsize=9, color=INK2)
h = [Line2D([], [], color=c, ls=ls, marker=mk, lw=1.9, ms=5, label=lab) for _, lab, c, ls, mk in SERIES]
fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor=INK, bbox_to_anchor=(0.5, 0.025))
fig.tight_layout(rect=(0, 0.09, 1, 1), h_pad=1.6)
for ext in ("png", "pdf"): fig.savefig(P("figures", f"speckle_curves.{ext}"), dpi=300, bbox_inches="tight", facecolor="white")
for (ds, ar) in CELLS:
    t = D[(D.dataset == ds) & (D.arch == ar) & (D.arm.isin(["relu", "saga"]))]
    p = t.pivot_table(index=["regime", "arm"], columns="level", values="mean_lesion_dice"); print(ds, ar); print(p.round(3).to_string())
