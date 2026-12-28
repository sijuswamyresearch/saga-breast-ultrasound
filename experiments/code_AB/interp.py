"""Interpretability evaluation for gate / attribution maps.
 (1) localisation vs. expert masks   (2) faithfulness (deletion / insertion vs random control)
 (3) model-randomisation sanity check   (4) stability under speckle
 (5) what each layer's gate responds to: speckle energy vs. edge strength vs. lesion membership."""
from __future__ import annotations
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import binary_dilation
from sklearn.metrics import roc_auc_score
from saga import SAGA
from gates import explain, gaussian_blur, sobel as _sobel_g
from data import add_speckle, image_seeds
from scipy.stats import rankdata

_trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy 1.x / 2.x


# ---------------------------------------------------------------- (1) localisation
def localization_scores(m, gt, tol=3):
    """m: (H,W) float map, gt: (H,W) bool lesion mask (must be non-empty and not full)."""
    if gt.sum() == 0 or gt.all():
        return None
    auroc = roc_auc_score(gt.ravel(), m.ravel())
    am = np.unravel_index(int(np.argmax(m)), m.shape)
    point = float(binary_dilation(gt, iterations=tol)[am])
    mass_ratio = float(m[gt].sum() / (m.sum() + 1e-12) / gt.mean())  # >1 : more relevance in lesion than its area share
    k = int(gt.sum()); thr = np.partition(m.ravel(), -k)[-k]; top = m >= thr
    iou = float((top & gt).sum() / (top | gt).sum())
    return dict(auroc=float(auroc), pointing=point, mass_ratio=mass_ratio, topk_iou=iou)


# ---------------------------------------------------------------- (2) faithfulness
@torch.no_grad()
def faithfulness_multi(model, x, maps, task, K=10, base_sigma=8.0, n_rand=5, seed=0, baseline="blur"):
    """x (1,1,H,W); maps: {name: (H,W) tensor}. Deletion: replace the most relevant pixels by a baseline image; insertion: start from
    the baseline and restore them. Score = P(original class) (cls) or Dice vs the original prediction (seg).
    The random-order control does not depend on the map, so it is computed ONCE and shared by all maps.
    baseline: 'blur' (heavily blurred copy), 'mean' (image mean) or 'zero'. Report more than one: conclusions can depend on it."""
    dev = x.device; H, W = x.shape[-2:]; N = H * W
    if baseline == "blur":
        base = gaussian_blur(x, base_sigma)
    elif baseline == "mean":
        base = x.mean((2, 3), keepdim=True).expand_as(x)
    elif baseline == "zero":
        base = torch.zeros_like(x)
    else:
        raise ValueError(baseline)
    seg0, cls0 = model(x); c0 = int(cls0.argmax(1)); pred0 = (torch.sigmoid(seg0) > 0.5)
    if task == "seg" and pred0.sum() == 0:
        return None
    fr = torch.linspace(0, 1, K + 1, device=dev); t_ = fr.cpu().numpy()

    def score(xb):
        s, c = model(xb)
        if task == "cls":
            return torch.softmax(c, 1)[:, c0]
        p = torch.sigmoid(s) > 0.5
        inter = (p & pred0).flatten(1).sum(1).float()
        return 2 * inter / (p.flatten(1).sum(1).float() + pred0.sum().float() + 1e-8)

    def curves(order_score):
        order = torch.argsort(order_score.flatten() + 1e-6 * torch.rand(N, device=dev), descending=True)
        rank = torch.empty(N, dtype=torch.long, device=dev); rank[order] = torch.arange(N, device=dev)
        removed = rank.view(1, 1, H, W) < (fr * N).view(-1, 1, 1, 1)
        xe, be = x.expand(K + 1, -1, -1, -1), base.expand(K + 1, -1, -1, -1)
        return float(_trapz(score(torch.where(removed, be, xe)).cpu().numpy(), t_)), float(_trapz(score(torch.where(removed, xe, be)).cpu().numpy(), t_))
    g = torch.Generator(device="cpu").manual_seed(seed)
    rs = [curves(torch.rand(H, W, generator=g).to(dev)) for _ in range(n_rand)]
    dr, ir = float(np.mean([r[0] for r in rs])), float(np.mean([r[1] for r in rs]))
    out = {}
    for name, m in maps.items():
        d, i = curves(m)
        out[name] = dict(del_auc=d, ins_auc=i, del_rand=dr, ins_rand=ir)
    return out


def faithfulness(model, x, m, task, **kw):
    r = faithfulness_multi(model, x, {"m": m}, task, **kw)
    return None if r is None else r["m"]


# ---------------------------------------------------------------- (3) randomisation sanity
def _rank(a):
    r = np.apply_along_axis(lambda v: rankdata(v, method="average"), 1, a.detach().cpu().numpy())
    return torch.from_numpy(r).to(a.device).float()


def spearman_t(a, b):
    """a,b: (B,P) -> (B,) Spearman."""
    ra, rb = _rank(a), _rank(b)
    ra, rb = ra - ra.mean(1, keepdim=True), rb - rb.mean(1, keepdim=True)
    return (ra * rb).sum(1) / (ra.norm(dim=1) * rb.norm(dim=1) + 1e-12)


def reinit_module(m):
    inner = set()
    for s in m.modules():
        if isinstance(s, SAGA):
            inner.update(id(t) for t in s.modules() if t is not s)
    for s in m.modules():
        if isinstance(s, SAGA):
            s._init_weights(); nn.init.kaiming_normal_(s.gate_generator.weight)  # default init is all-zero -> would be trivial
        elif id(s) not in inner and hasattr(s, "reset_parameters") and isinstance(s, (nn.Conv2d, nn.Linear, nn.BatchNorm2d, nn.PReLU)):
            s.reset_parameters()


def randomization_sanity(model, x, task, variants=("gea", "effect", "gate_max", "gradcam", "ag"), sigma=2.0, n_seeds=3):
    """Cascading randomisation from the output layers down, repeated for n_seeds draws (rows carry `seed`).
    A faithful map should decorrelate from the original as more weights are randomised. Gate-generator biases are reset by
    SAGA's own _init_weights() to its designed start value (init_bias), so no extra bias handling is needed."""
    ref = explain(model, x, task, sigma=sigma)["maps"]; rows = []
    devs = [x.device.index or 0] if x.is_cuda else []
    for sd in range(n_seeds):
        m2 = copy.deepcopy(model)
        with torch.random.fork_rng(devices=devs):
            torch.manual_seed(1000 + sd)
            for step, grp in enumerate(model.randomization_order(), 1):
                for name in grp:
                    reinit_module(m2.get_submodule(name))
                mp = explain(m2, x, task, sigma=sigma)["maps"]
                for v in variants:
                    if v in ref and v in mp:
                        rho = spearman_t(ref[v].flatten(1), mp[v].flatten(1))
                        rows.append(dict(seed=sd, step=step, group="+".join(grp), variant=v, spearman=float(rho.mean())))
    return rows


# ---------------------------------------------------------------- (4) stability under speckle
def speckle_stability(model, x, task, image_ids, levels=(0.1, 0.2, 0.4),
                      variants=("gea", "effect", "gate_max", "gradcam", "saliency", "sobel"), sigma=2.0, dice_agree=0.7):
    """Spearman between clean and speckled maps. A map must change when the *prediction* changes, so we also report
    `spearman_agree`: the same quantity restricted to images whose prediction survived the noise
    (cls: same class; seg: Dice(clean mask, noisy mask) >= dice_agree)."""
    ref = explain(model, x, task, sigma=sigma); rows = []
    seg0, cls0 = ref["seg_prob"] > 0.5, ref["cls_prob"].argmax(1)
    for lv in levels:
        out = explain(model, add_speckle(x, lv, image_seeds(image_ids, lv, base=7)), task, sigma=sigma)
        if task == "cls":
            agree = out["cls_prob"].argmax(1) == cls0
        else:
            seg1 = out["seg_prob"] > 0.5
            s = seg0.flatten(1).sum(1).float() + seg1.flatten(1).sum(1).float()
            d = torch.where(s == 0, torch.ones_like(s), 2 * (seg0 & seg1).flatten(1).sum(1).float() / s.clamp_min(1))
            agree = d >= dice_agree
        for v in variants:
            if v in ref["maps"] and v in out["maps"]:
                rho = spearman_t(ref["maps"][v].flatten(1), out["maps"][v].flatten(1))
                rows.append(dict(level=lv, variant=v, spearman=float(rho.mean()), pred_agree=float(agree.float().mean()),
                                 spearman_agree=float(rho[agree].mean()) if agree.any() else float("nan")))
    return rows


# ---------------------------------------------------------------- (5) what does each gate respond to?
_sobel = _sobel_g


def layer_response(model, x, mask, task="seg", ids=None):
    """Per-IMAGE Spearman (all pixels) between each layer's gate map and (a) local speckle energy (b) edge strength (c) lesion mask.
    x, mask: (B,1,H,W). Returns one row per (image, layer, variant) so that paired tests across images are possible.
    Note: speckle energy, edge strength and brightness are entangled, so these are correlations, not proof of suppression."""
    out = explain(model, x, task, sigma=0.0, with_layers=True)
    if "layers" not in out:
        return []
    hp = x - gaussian_blur(x, 2.0); speck = torch.sqrt(gaussian_blur(hp ** 2, 4.0) + 1e-12)
    edge = _sobel(gaussian_blur(x, 2.0)); les = mask.float()
    B = x.size(0); g = torch.Generator().manual_seed(0)
    S, E = speck.flatten(1), edge.flatten(1)
    L = (les + 1e-4 * torch.rand(les.shape, generator=g).to(x.device)).flatten(1)  # tiny noise only breaks rank ties
    rows = []
    for lay in out["layers"]:
        for var in ("gea", "effect"):
            m = lay[var].flatten(1)
            rs, re, rl = spearman_t(m, S), spearman_t(m, E), spearman_t(m, L)
            for b in range(B):
                rows.append(dict(img=(ids[b] if ids is not None else b), layer=lay["name"], stride=lay["stride"], variant=var,
                                 rho_speckle=float(rs[b]), rho_edge=float(re[b]), rho_lesion=float(rl[b])))
    return rows
