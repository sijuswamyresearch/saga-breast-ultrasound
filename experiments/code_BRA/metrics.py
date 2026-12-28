"""Segmentation / classification metrics and batched prediction."""
from __future__ import annotations
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, binary_erosion
from sklearn.metrics import (balanced_accuracy_score, f1_score, roc_auc_score, roc_curve, recall_score)
from data import add_speckle, image_seeds

MIN_FP_AREA_FRAC = 0.001  # a "false detection" on a normal image = predicted area > 0.1% of the image


def dice_iou(pred, gt):
    inter = (pred & gt).sum(); ps, gs = pred.sum(), gt.sum()
    if ps + gs == 0:
        return 1.0, 1.0
    return 2.0 * inter / (ps + gs), inter / (ps + gs - inter)


def hd95(pred, gt):
    if pred.sum() == 0 or gt.sum() == 0:
        return float("nan")
    pb, gb = pred & ~binary_erosion(pred), gt & ~binary_erosion(gt)
    d = np.concatenate([distance_transform_edt(~gt)[pb], distance_transform_edt(~pred)[gb]])
    return float(np.percentile(d, 95))


@torch.no_grad()
def predict_dataset(model, data, device, bs=16, speckle=0.0, speckle_seed=0):
    """Returns seg_prob (N,H,W) float32 and cls_prob (N,C) float32."""
    model.eval(); sp, cp = [], []
    for s in range(0, len(data), bs):
        idx = np.arange(s, min(s + bs, len(data)))
        x, _, _ = data.batch(idx, device)
        if speckle > 0:  # per-image seeds: identical noise for an image whatever the batch size
            x = add_speckle(x, speckle, image_seeds([data.ids[i] for i in idx], speckle, base=speckle_seed))
        seg, cls = model(x)
        sp.append(torch.sigmoid(seg)[:, 0].float().cpu()); cp.append(torch.softmax(cls, 1).float().cpu())
    return torch.cat(sp).numpy(), torch.cat(cp).numpy()


def sens_at_spec(y_bin, score, spec=0.90):
    fpr, tpr, _ = roc_curve(y_bin, score)
    ok = fpr <= (1 - spec)
    return float(tpr[ok].max()) if ok.any() else 0.0


def per_image_table(data, seg_prob, cls_prob, thr=0.5):
    rows = []
    H, W = data.masks.shape[1:]
    for i in range(len(data)):
        pred, gt = seg_prob[i] > thr, data.masks[i] > 0
        d, j = dice_iou(pred, gt)
        row = dict(id=data.ids[i], label=int(data.labels[i]), dice=d, iou=j, hd95=hd95(pred, gt),
                   pred_area=float(pred.mean()), gt_area=float(gt.mean()),
                   miss=int(gt.sum() > 0 and pred.sum() == 0),
                   false_det=int(gt.sum() == 0 and pred.mean() > MIN_FP_AREA_FRAC))
        if cls_prob is not None:
            row["pred_label"] = int(cls_prob[i].argmax())
            for c in range(cls_prob.shape[1]):
                row[f"p{c}"] = float(cls_prob[i, c])
        rows.append(row)
    return rows


def summarize(rows, n_cls=3):
    """Aggregate per-image rows -> dict of headline metrics."""
    r = {k: np.array([x[k] for x in rows]) for k in rows[0] if k != "id"}
    lesion, normal = r["label"] > 0, r["label"] == 0
    out = dict(n=len(rows),
               dice_all=float(r["dice"].mean()),
               dice_lesion=float(r["dice"][lesion].mean()) if lesion.any() else float("nan"),
               iou_lesion=float(r["iou"][lesion].mean()) if lesion.any() else float("nan"),
               hd95_lesion=float(np.nanmean(r["hd95"][lesion])) if lesion.any() and np.isfinite(r["hd95"][lesion]).any() else float("nan"),
               miss_rate_lesion=float(r["miss"][lesion].mean()) if lesion.any() else float("nan"),
               false_det_rate_normal=float(r["false_det"][normal].mean()) if normal.any() else float("nan"))
    if "pred_label" in r:
        y, p = r["label"].astype(int), r["pred_label"].astype(int)
        known = y >= 0
        y, p = y[known], p[known]
        prob = np.stack([r[f"p{c}"][known] for c in range(n_cls)], 1)
        present = [c for c in range(n_cls) if (y == c).any()]   # A4.9.10.3: all classes present -> identical to the original call
        out.update(acc=float((y == p).mean()), bal_acc=float(balanced_accuracy_score(y, p)),
                   f1_macro=float(f1_score(y, p, average="macro", labels=present, zero_division=0)))
        for c, nm in enumerate(["normal", "benign", "malignant"][:n_cls]):
            out[f"sens_{nm}"] = float(recall_score(y == c, p == c, zero_division=0)) if (y == c).any() else float("nan")
            neg = y != c
            out[f"spec_{nm}"] = float(((p != c) & neg).sum() / neg.sum()) if neg.any() else float("nan")
            try:
                out[f"auc_{nm}"] = float(roc_auc_score(y == c, prob[:, c]))
            except ValueError:
                out[f"auc_{nm}"] = float("nan")
        try:
            if len(present) == n_cls:
                out["auc_macro"] = float(roc_auc_score(y, prob, multi_class="ovr", average="macro", labels=list(range(n_cls))))
            else:   # a class is absent: mean of the one-vs-rest AUCs of the classes present
                vals = [out[f"auc_{['normal', 'benign', 'malignant'][c]}"] for c in present]
                out["auc_macro"] = float(np.mean(vals)) if all(np.isfinite(vals)) else float("nan")
        except ValueError:
            out["auc_macro"] = float("nan")
        if n_cls == 3 and (y == 2).any() and (y != 2).any():
            out["auc_malignant"] = float(roc_auc_score(y == 2, prob[:, 2]))
            out["sens_malignant_at_90spec"] = sens_at_spec(y == 2, prob[:, 2], 0.90)
    return out


def val_score(rows, mode="primary"):
    """Checkpoint-selection score (validation split only). Declare the mode BEFORE the final study and use it for every method.
    legacy : 0.5*dice_all + 0.5*macro-F1
    primary: 0.6*lesion Dice + 0.2*macro-F1 + 0.2*macro-AUC   (note: ignores false detections on normal images, which are
             reported separately; use `legacy` as a sensitivity analysis)"""
    s = summarize(rows)
    if mode == "legacy":
        return 0.5 * (s["dice_all"] + s.get("f1_macro", 0.0))
    d = s["dice_lesion"] if np.isfinite(s.get("dice_lesion", float("nan"))) else s["dice_all"]
    auc = s.get("auc_macro", 0.0); auc = 0.0 if not np.isfinite(auc) else auc
    return float(0.6 * d + 0.2 * s.get("f1_macro", 0.0) + 0.2 * auc)
