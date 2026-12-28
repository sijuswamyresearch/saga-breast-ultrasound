"""A4.10: Ablation-CAM maps for SAGA networks (protocol A4.10.3).

AbC         published form. Channel c of a stride-4 SAGA layer is set to zero (out_c := 0).
            Layer map = ReLU( sum_c w(l,c) * out_c ),  w(l,c) = s - s(l,c).
AbC-effect  matched to GEA. The activation effect of channel c is removed (out_c := x_c, as in A4.5).
            Layer map = ReLU( sum_c w(l,c) * e_c ),  e = out - x.
Both: layer maps are upsampled, smoothed (sigma 2), normalised per image as for GEA, and averaged over the stride-4 layers.
The score s is the score of GEA: weighted sum of the segmentation logits (weights fixed from the unablated prediction,
`seg_score_weights`) or the logit of the class predicted by the unablated model. No setting is tuned.
"""
from __future__ import annotations
import numpy as np
import torch
from saga import SAGA
from gates import GateTap, seg_score_weights, name_stride, _to_input, _norm_pos

MODES = ("zero", "effect")


def stride4_layers(model):
    """Names of the SAGA layers of stride 4 (the layers of GEA-mid)."""
    return [n for n, m in model.named_modules() if isinstance(m, SAGA) and name_stride(n) == 4]


def ablation_hook(mode, onehot):
    """Forward hook for a SAGA layer. onehot: (B,C) float, row b marks the channel ablated in sample b (an all-zero row ablates nothing).
    zero:   out_c := 0.   effect: out_c := x_c (same formula as `Ablate` of A4.5)."""
    msk = onehot.view(onehot.shape[0], onehot.shape[1], 1, 1)
    if mode == "zero":
        return lambda mod, args, out: out * (1 - msk)
    if mode == "effect":
        return lambda mod, args, out: out * (1 - msk) + args[0] * msk
    raise ValueError(mode)


def _module(model, name):
    return dict(model.named_modules())[name]


@torch.no_grad()
def reference(model, x):
    """Unablated forward. Returns the fixed score definition: weights W0 and predicted class c0, and the scores s0."""
    model.eval()
    seg0, cls0 = model(x)
    W0 = seg_score_weights(seg0); c0 = int(cls0.argmax(1))
    return dict(W0=W0, c0=c0, s_seg=float((seg0 * W0).sum()), s_cls=float(cls0[0, c0]), seg0=seg0, cls0=cls0)


@torch.no_grad()
def ablated_logits(model, x, layer, channel, mode):
    """Logits (seg, cls) of the model with one channel of one layer ablated. Batch of one. Used by the gates."""
    C = _module(model, layer).spatial_conv.weight.shape[0]
    oh = torch.zeros(1, C, device=x.device)
    if channel >= 0:
        oh[0, channel] = 1.0
    h = _module(model, layer).register_forward_hook(ablation_hook(mode, oh))
    try:
        return model(x)
    finally:
        h.remove()


@torch.no_grad()
def channel_drops(model, x, layer, mode, ref, chunk=64):
    """w(l,c) = s - s(l,c) for every channel of `layer`, for both tasks. Returns dict(seg=(C,), cls=(C,)) on the device of x."""
    mod = _module(model, layer); C = mod.spatial_conv.weight.shape[0]
    d_seg, d_cls = [], []
    for s in range(0, C, chunk):
        idx = torch.arange(s, min(s + chunk, C), device=x.device); B = len(idx)
        oh = torch.zeros(B, C, device=x.device); oh[torch.arange(B), idx] = 1.0
        h = mod.register_forward_hook(ablation_hook(mode, oh))
        try:
            seg, cls = model(x.expand(B, -1, -1, -1))
        finally:
            h.remove()
        d_seg.append(ref["s_seg"] - (seg * ref["W0"]).sum((1, 2, 3))); d_cls.append(ref["s_cls"] - cls[:, ref["c0"]])
    return dict(seg=torch.cat(d_seg), cls=torch.cat(d_cls))


@torch.no_grad()
def abc_maps(model, x, sigma=2.0, chunk=64, with_drops=False):
    """Returns {task: {"abc": (1,1,H,W), "abc_effect": (1,1,H,W)}} for task in seg, cls, and optionally the channel drops.
    For the classification score, a layer on which the score does not depend (all drops exactly zero) is skipped, as GEA skips
    layers without a gradient."""
    model.eval(); H, W = x.shape[-2:]
    names = stride4_layers(model); ref = reference(model, x)
    with GateTap(model) as tap:
        model(x)
        recs = {r["name"]: (r["x"].detach(), r["out"].detach()) for r in tap.records}
    acc = {t: {"abc": [], "abc_effect": []} for t in ("seg", "cls")}; drops = {}
    for n in names:
        xin, out = recs[n]; e = out - xin
        for mode, key, A in (("zero", "abc", out), ("effect", "abc_effect", e)):
            dr = channel_drops(model, x, n, mode, ref, chunk); drops[(n, mode)] = dr
            for t in ("seg", "cls"):
                w = dr[t]
                if t == "cls" and float(w.abs().max()) == 0.0:
                    continue
                m = torch.relu((w.view(1, -1, 1, 1) * A).sum(1, keepdim=True))
                acc[t][key].append(_to_input(m, (H, W), sigma, _norm_pos))
    maps = {t: {k: (torch.stack(v).mean(0) if v else torch.zeros(1, 1, H, W, device=x.device)) for k, v in acc[t].items()} for t in acc}
    return (maps, drops, names) if with_drops else maps


def gea_channel_scores(model, x, names):
    """GEA channel score, sum over pixels of e * ds/dout, for the given layers (segmentation score, as in A4.5)."""
    model.eval(); x = x.detach().clone().requires_grad_(True)
    try:
        with GateTap(model) as tap:
            seg, cls = model(x); score = (seg * seg_score_weights(seg)).sum(); recs = tap.records
            grads = torch.autograd.grad(score, [r["out"] for r in recs], allow_unused=True)
    finally:
        model.keep_feats = False; model._feats = {}
        if hasattr(model, "cls_head"):
            model.cls_head.last_feat = None
    out = {}
    with torch.no_grad():
        for r, g in zip(recs, grads):
            if g is None or r["name"] not in names:
                continue
            out[r["name"]] = ((r["out"].detach() - r["x"].detach()) * g).sum((2, 3))[0]
    return out
