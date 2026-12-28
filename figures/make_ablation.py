"""Channel ablation curves: mean Dice drop when the top-k share of (layer, channel) pairs is ablated, by ranking.
Input (saved aggregate file, read only): CA_results/ablation_mean_drops.csv (columns set, order, k, mean_drop, mean_random_drop).
Outputs: figures/ablation_curves.png, figures/ablation_curves.pdf, figures/ablation_curves_source.csv.
Orders: gea (GEA), gea_g1 (GEA with the gate divided out), gradcam (Grad-CAM-style per-channel score), effect (effect magnitude),
gea_small (smallest absolute GEA score, negative control), random (mean of the random orders, stored as mean_random_drop).
Run from the project folder: python figures/make_ablation.py"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda *x: os.path.join(ROOT, *x)
d = pd.read_csv(P("CA_results", "ablation_mean_drops.csv"))
SETS = [("unet_clean", "U-Net, clean training"), ("unet_mild", "U-Net, mild speckle training"), ("au_clean", "Attention U-Net, clean training"), ("au_mild", "Attention U-Net, mild speckle training")]
SERIES = [("gea", "GEA", "#257de0", "-", "o"), ("gea_g1", "GEA, gate divided out", "#f47230", "--", "s"), ("gradcam", "Grad-CAM-style channel score", "#00b894", "-", "^"),
          ("effect", "Effect magnitude (no gradient)", "#6a4ce2", "-", "D"), ("gea_small", "Smallest |GEA| (negative control)", "#9c9c9c", ":", "v")]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
rows = []
fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.4), sharex=True, sharey=True)
for k_, (ax, (st, title)) in enumerate(zip(axes.ravel(), SETS)):
    g = d[d.set == st]
    ax.axvline(1.0, color=GRID, lw=1.2, zorder=0)
    rnd = g.drop_duplicates("k").sort_values("k")
    ax.plot(rnd.k * 100, rnd.mean_random_drop, color=INK2, lw=1.6, ls=(0, (4, 2)), zorder=1)
    for r_ in rnd.itertuples(): rows.append(dict(set=st, order="random", k_percent=r_.k * 100, mean_drop=r_.mean_random_drop))
    for key, lab, col, ls, mk in SERIES:
        s = g[g.order == key].sort_values("k")
        ax.plot(s.k * 100, s.mean_drop, color=col, ls=ls, marker=mk, ms=5.5, lw=2, mec="white", mew=0.7, zorder=3)
        for r_ in s.itertuples(): rows.append(dict(set=st, order=key, k_percent=r_.k * 100, mean_drop=r_.mean_drop))
    ax.set_title(f"({'abcd'[k_]}) {title}", fontsize=10, color=INK, loc="left")
    ax.set_xscale("log"); ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 5]); ax.set_xticklabels(["0.1", "0.25", "0.5", "1", "2", "5"])
    ax.minorticks_off(); ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=8.5, length=0)
    for s_ in ("top", "right", "left"): ax.spines[s_].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
for ax in axes[1]: ax.set_xlabel("Channels ablated, % of all (layer, channel) pairs", fontsize=9, color=INK2)
for ax in axes[:, 0]: ax.set_ylabel("Mean lesion Dice drop", fontsize=9, color=INK2)
h = [Line2D([], [], color=c, ls=ls, marker=mk, lw=2, ms=5.5, label=lab) for _, lab, c, ls, mk in SERIES] + [Line2D([], [], color=INK2, lw=1.6, ls=(0, (4, 2)), label="Random order")]
fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=8.5, labelcolor=INK, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.12, 1, 1))
for ext in ("png", "pdf"): fig.savefig(P("figures", f"ablation_curves.{ext}"), dpi=300, bbox_inches="tight", facecolor="white")
out = pd.DataFrame(rows); out.to_csv(P("figures", "ablation_curves_source.csv"), index=False)
print(out[out.k_percent == 1.0].pivot(index="order", columns="set", values="mean_drop").round(3).to_string())
