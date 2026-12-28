"""Predicted segmentation masks of ReLU, FReLU, SAGA and SAGA-k1 (Attention U-Net, BUSI, clean training, fold 0, seed 0) beside the ground truth.
Rows 1-4: the four images of the attribution figure (fixed-seed draw, numpy default_rng(0), 2 benign and 2 malignant, not chosen by appearance).
Rows 5-6: the lesion test images with the largest loss and the largest gain of SAGA against ReLU in per-image Dice (chosen by outcome).
Prediction = sigmoid(segmentation output) > 0.5, as in training/evaluation code. Runs on the server CPU: python make_segmentation.py --out DIR"""
import argparse, os, sys
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
A = "/dist_home/siju/AFS"
sys.path.insert(0, f"{A}/code_BRA" if "BUS-BRA" in sys.argv else f"{A}/code_A4")
import evaluate as E
from gates import explain
p = argparse.ArgumentParser(); p.add_argument("--out", default="/tmp/segfig"); p.add_argument("--dataset", default="BUSI"); p.add_argument("--fold", type=int, default=0); p.add_argument("--seed", type=int, default=0)
a = p.parse_args(); os.makedirs(a.out, exist_ok=True); torch.set_num_threads(1)
rd = (lambda arm: f"{A}/study_A4/reg0.0/runs/busi/au_{arm}/fold{a.fold}_seed{a.seed}") if a.dataset == "BUSI" else (lambda arm: f"{A}/study_BRA/reg0.0/runs/busi/au_{arm}/fold{a.fold}_seed{a.seed}")
ARMS = [("ReLU", "relu"), ("FReLU", "frelu"), ("SAGA", "saga"), ("SAGA-k1", "saga_k1")]
M = {}
for _, arm in ARMS:
    cfg, model, test = E.load_run(rd(arm), "cpu"); model.eval(); M[arm] = (model, test)
test = M["saga"][1]; ids = list(test.ids); assert all(list(M[k][1].ids) == ids for k in M)
rng = np.random.default_rng(0)
fixed = np.concatenate([rng.permutation(np.where(test.labels == c)[0])[:2] for c in (1, 2)])
pi = {arm: pd.read_csv(rd(arm) + "/per_image.csv").set_index("id") for _, arm in ARMS}
les = [i for i in range(len(ids)) if test.labels[i] > 0]
diff = pd.Series({ids[i]: pi["saga"].loc[ids[i], "dice"] - pi["relu"].loc[ids[i], "dice"] for i in les})
worst, best = diff.idxmin(), diff.idxmax()
sel = list(fixed) + [ids.index(worst), ids.index(best)]
kind = ["fixed"] * 4 + ["largest loss of SAGA against ReLU", "largest gain of SAGA against ReLU"]
fig, axs = plt.subplots(len(sel), 1 + len(ARMS), figsize=(2.3 * (1 + len(ARMS)), 2.3 * len(sel))); log = ["row\tid\tclass\tselection\tdice_relu\tdice_frelu\tdice_saga\tdice_saga_k1"]
for r, i in enumerate(sel):
    x, m, y = test.batch(np.array([i]), "cpu"); img, gt = x[0, 0].numpy(), m[0, 0].numpy()
    ax = axs[r, 0]; ax.imshow(img, cmap="gray"); ax.contour(gt, levels=[0.5], colors="lime", linewidths=1.0); ax.axis("off")
    if r == 0: ax.set_title("(a)", fontsize=9)
    ax.text(-0.04, 0.5, ["Normal", "Benign", "Malignant"][int(y)], transform=ax.transAxes, rotation=90, va="center", ha="right", fontsize=8)
    ds = []
    for c, (name, arm) in enumerate(ARMS, start=1):
        pr = (explain(M[arm][0], x, "seg")["seg_prob"][0, 0].detach().cpu().numpy() > 0.5)
        d = 2 * (pr & (gt > 0.5)).sum() / max(pr.sum() + (gt > 0.5).sum(), 1); ds.append(d)
        ax = axs[r, c]; ax.imshow(img, cmap="gray"); ax.contour(gt, levels=[0.5], colors="lime", linewidths=1.0)
        if pr.any(): ax.contour(pr.astype(float), levels=[0.5], colors="red", linewidths=1.0)
        ax.axis("off")
        if r == 0: ax.set_title(f"({'abcde'[c]}) {name}", fontsize=9)
    stored = [pi[arm].loc[ids[i], "dice"] for _, arm in ARMS]
    log.append(f"{r+1}\t{ids[i]}\t{int(y)}\t{kind[r]}\t" + "\t".join(f"{d:.3f}" for d in ds) + "\tstored:" + ",".join(f"{s:.3f}" for s in stored))
fig.tight_layout()
fig.savefig(f"{a.out}/segmentation_{a.dataset}_clean.png", dpi=300, bbox_inches="tight"); fig.savefig(f"{a.out}/segmentation_{a.dataset}_clean.pdf", bbox_inches="tight")
open(f"{a.out}/segmentation_{a.dataset}_clean_ids.txt", "w").write("\n".join(log) + "\n"); print("\n".join(log))
