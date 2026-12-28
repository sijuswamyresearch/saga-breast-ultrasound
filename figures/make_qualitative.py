"""Qualitative attribution maps for the same test images across ReLU, FReLU and SAGA Attention U-Net networks (run on the server).
Images: fold 0, test split of seed-0 runs, a fixed-seed draw (numpy default_rng(0)) of 2 benign and 2 malignant images. No images are chosen by appearance.
Maps (segmentation score, normalised to [0,1] by the code of gates.py): Grad-CAM (ReLU, SAGA), GEA-mid (FReLU, SAGA), gate_max (SAGA), attention-gate map ag_fine (SAGA).
Reads the stored best.pt of the runs, needs no GPU. Writes qualitative_<regime>.png/.pdf and the list of image ids.
Run on the server: python make_qualitative.py --regime clean --out DIR"""
import argparse, os, sys
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
A = "/dist_home/siju/AFS"
sys.path.insert(0, f"{A}/code_A4")
import evaluate as E
from gates import explain
sys.path.append(f"{A}/code_GF"); import gates_FR; gates_FR.install()   # explain() then also handles FReLU layers (gate fixed to one), as in A4.8
p = argparse.ArgumentParser(); p.add_argument("--regime", default="clean"); p.add_argument("--out", default=f"{A}/study_GM/figures"); p.add_argument("--seed", type=int, default=0); p.add_argument("--fold", type=int, default=0)
a = p.parse_args(); os.makedirs(a.out, exist_ok=True); torch.set_num_threads(2)
reg = {"clean": "reg0.0", "mild": "reg0.025"}[a.regime]
rd = lambda arm: f"{A}/study_A4/{reg}/runs/busi/au_{arm}/fold{a.fold}_seed{a.seed}"
M = {}
for arm in ("relu", "frelu", "saga"):
    cfg, model, test = E.load_run(rd(arm), "cpu"); M[arm] = (model, test)
ids = list(M["saga"][1].ids); assert all(list(M[k][1].ids) == ids for k in M), "test sets differ"
test = M["saga"][1]; rng = np.random.default_rng(0)
sel = np.concatenate([rng.permutation(np.where(test.labels == c)[0])[:2] for c in (1, 2)])
COLS = [("Image and ground truth", None, None), ("ReLU: Grad-CAM", "relu", "gradcam"), ("FReLU: GEA-mid", "frelu", "gea_mid"), ("SAGA: Grad-CAM", "saga", "gradcam"),
        ("SAGA: GEA-mid", "saga", "gea_mid"), ("SAGA: gate maximum", "saga", "gate_max"), ("SAGA: attention gate", "saga", "ag_fine")]
fig, axs = plt.subplots(len(sel), len(COLS), figsize=(2.3 * len(COLS), 2.3 * len(sel))); axs = np.atleast_2d(axs)
log = []
for r, i in enumerate(sel):
    x, m, y = test.batch(np.array([i]), "cpu"); img, gt = x[0, 0].numpy(), m[0, 0].numpy()
    maps = {arm: explain(M[arm][0], x, "seg")["maps"] for arm in M}
    for c, (title, arm, key) in enumerate(COLS):
        ax = axs[r, c]; ax.imshow(img, cmap="gray"); ax.axis("off")
        if arm is not None:
            ax.imshow(maps[arm][key][0, 0].detach().cpu().numpy(), cmap="inferno", alpha=0.5, vmin=0, vmax=1)
        if gt.sum() > 0: ax.contour(gt, levels=[0.5], colors="lime", linewidths=1.0)
        if r == 0: ax.set_title(f"({'abcdefg'[c]}) {title}", fontsize=8)
    axs[r, 0].text(-0.04, 0.5, ["Normal", "Benign", "Malignant"][int(y)], transform=axs[r, 0].transAxes, rotation=90, va="center", ha="right", fontsize=8)   # row label outside the image
    log.append(f"{r}\t{test.ids[i]}\t{int(y)}")
sm = plt.cm.ScalarMappable(cmap="inferno", norm=plt.Normalize(0, 1)); sm.set_array([])
fig.tight_layout(rect=(0, 0.04, 1, 1)); cb = fig.colorbar(sm, ax=axs, orientation="horizontal", fraction=0.025, pad=0.02, aspect=60); cb.set_label("Relative map value (each map normalised per image)", fontsize=8); cb.ax.tick_params(labelsize=7)
fig.savefig(f"{a.out}/qualitative_{a.regime}_inferno.png", dpi=300, bbox_inches="tight"); fig.savefig(f"{a.out}/qualitative_{a.regime}_inferno.pdf", bbox_inches="tight")
open(f"{a.out}/qualitative_{a.regime}_inferno_ids.txt", "w").write("\n".join(log) + "\n"); print("\n".join(log))
