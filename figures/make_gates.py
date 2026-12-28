"""Gate values by layer: mean gate (top row) and gate SD (bottom row), averaged over the 15 runs of each cell.
Inputs (saved aggregate files, read only):
  BUSI_results/gate_dist.csv      BUSI U-Net   (study = clean, study_0.025 = mild; columns run, layer, mean, sd)
  A4_results/S3_gate_values.csv   BUSI Attention U-Net (regime, run, layer, stride, mean, sd)
  BRA_results/C4_gate_values.csv  BUS-BRA both architectures (arch, regime, run, layer, stride, mean, sd)
Outputs: figures/gate_values.png, figures/gate_values.pdf, figures/gate_values_source.csv.
Reference lines: 0.88 (the initial gate, sigmoid of the initial bias 2) and 0.1 (the C4 limit for the gate SD).
Run from the project folder: python figures/make_gates.py"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda *x: os.path.join(ROOT, *x)
frames = []
g = pd.read_csv(P("BUSI_results", "gate_dist.csv")); g["regime"] = g.study.map({"study": "clean", "study_0.025": "mild"}); g["dataset"], g["arch"] = "BUSI", "U-Net"; frames.append(g[["dataset", "arch", "regime", "run", "layer", "mean", "sd"]])
a = pd.read_csv(P("A4_results", "S3_gate_values.csv")); a["dataset"], a["arch"] = "BUSI", "Attention U-Net"; frames.append(a[["dataset", "arch", "regime", "run", "layer", "mean", "sd"]])
b = pd.read_csv(P("BRA_results", "C4_gate_values.csv")); b["dataset"] = "BUS-BRA"; b["arch"] = b.arch.map({"unet": "U-Net", "au": "Attention U-Net"}); frames.append(b[["dataset", "arch", "regime", "run", "layer", "mean", "sd"]])
D = pd.concat(frames, ignore_index=True)
order_ = {k: list(dict.fromkeys(x.layer)) for k, x in D.groupby(["dataset", "arch"])}   # layer order as stored (encoder to decoder)
S = D.groupby(["dataset", "arch", "regime", "layer"], sort=False).agg(mean=("mean", "mean"), sd=("sd", "mean"), n_runs=("run", "nunique")).reset_index()
S.to_csv(P("figures", "gate_values_source.csv"), index=False)

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"clean": "#257de0", "mild": "#f47230"}
CELLS = [("BUSI", "U-Net"), ("BUSI", "Attention U-Net"), ("BUS-BRA", "U-Net"), ("BUS-BRA", "Attention U-Net")]
fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.2), sharey="row")
for j, (ds, ar) in enumerate(CELLS):
    layers = order_[(ds, ar)]; x = np.arange(len(layers))
    for reg, off in (("clean", -0.17), ("mild", 0.17)):
        s = S[(S.dataset == ds) & (S.arch == ar) & (S.regime == reg)].set_index("layer").reindex(layers)
        axes[0, j].plot(x + off, s["mean"], "o", color=COL[reg], ms=5.5, mec="white", mew=0.6, zorder=3)
        axes[1, j].bar(x + off, s["sd"], width=0.32, color=COL[reg], zorder=3)
    axes[0, j].axhline(0.8808, color=INK2, lw=1, ls=(0, (4, 2)), zorder=1)
    axes[1, j].axhline(0.1, color=INK2, lw=1, ls=(0, (4, 2)), zorder=1)
    axes[0, j].set_title(f"({'abcd'[j]}) {ds}, {ar}", fontsize=10, color=INK, loc="left")
    axes[0, j].set_xticks([]); axes[1, j].set_xticks(x); axes[1, j].set_xticklabels(layers, rotation=90, fontsize=7, color=INK2)
    for r in (0, 1):
        ax = axes[r, j]; ax.set_xlim(-0.7, len(layers) - 0.3); ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.tick_params(colors=INK2, labelsize=8.5, length=0)
        for s_ in ("top", "right", "left"): ax.spines[s_].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
axes[0, 0].set_ylabel("Mean gate", fontsize=9, color=INK2); axes[1, 0].set_ylabel("Gate SD (within layer)", fontsize=9, color=INK2)
axes[0, 0].set_ylim(0.7, 1.0); axes[1, 0].set_ylim(0, max(0.35, float(S.sd.max()) * 1.08))
h = [Line2D([], [], marker="o", color=COL["clean"], lw=0, ms=7, label="clean training"), Line2D([], [], marker="o", color=COL["mild"], lw=0, ms=7, label="mild speckle training"),
     Line2D([], [], color=INK2, lw=1, ls=(0, (4, 2)), label="0.88 initial gate (top), 0.1 limit (bottom)")]
fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=9, labelcolor=INK, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=2.2)
for ext in ("png", "pdf"): fig.savefig(P("figures", f"gate_values.{ext}"), dpi=300, bbox_inches="tight", facecolor="white")
last = S.groupby(["dataset", "arch", "regime"]).tail(1)[["dataset", "arch", "regime", "layer", "mean", "sd"]]
print(last.round(3).to_string()); print("mean of layer means:", S.groupby(["dataset", "arch"])["mean"].mean().round(3).to_dict())
