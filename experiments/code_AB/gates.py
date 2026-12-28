"""Gate extraction for SAGA networks.

SAGA computes  out = x + g * ReLU(T(x) - x)   (g = sigmoid gate, per channel and pixel).
Define the *gate effect*  e = g * ReLU(T - x) = out - x.  It is exactly the part of the layer output the gate
is responsible for, and it is zero wherever the boost is zero, which the raw gate cannot tell you.

Because out = x + e, d(score)/d(e) = d(score)/d(out).  The proposed per-layer attribution is therefore the
first-order contribution of the gate effect to a task score s:

    A_l(p) = ReLU( sum_c  e_{l,c}(p) * ds/dout_{l,c}(p) )                (GEA: gate-effect attribution)

Maps are computed per layer (so scale is resolved: shallow layers can respond to speckle grain, deep layers to
lesion-scale structure), upsampled, lightly smoothed, normalised per image, and fused across layers.
Nothing is trained to produce the maps; they come from the forward/backward pass of the deployed model.
Variants kept for ablation: raw gate mean / max (the original draft), effect (no gradient), Grad-CAM, saliency, random.
"""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F
from saga import SAGA


class GateTap:
    """Context manager: records (input, output, gate) of every SAGA layer in a forward pass."""
    def __init__(self, model):
        self.model, self.records, self._h, self._prev = model, [], [], []

    def __enter__(self):
        self.records = []
        for name, m in self.model.named_modules():
            if isinstance(m, SAGA):
                rec = dict(name=name, x=None, out=None, gate=None); self.records.append(rec)
                self._prev.append((m, m.return_gate)); m.return_gate = True
                def pre(mod, a, r=rec):
                    r["x"] = a[0]

                def post(mod, a, o, r=rec):  # must return None, otherwise the hook replaces the module output
                    r["out"], r["gate"] = o[0], o[1]
                self._h.append(m.register_forward_pre_hook(pre)); self._h.append(m.register_forward_hook(post))
        return self

    def __exit__(self, *exc):
        for h in self._h:
            h.remove()
        for m, s in self._prev:
            m.return_gate = s
        self._h, self._prev = [], []


# ----------------------------------------------------------------------------
def gaussian_blur(x, sigma):
    if sigma <= 0:
        return x
    k = int(2 * math.ceil(3 * sigma) + 1); k = min(k, 2 * (min(x.shape[-2:]) - 1) - 1) | 1
    ax = torch.arange(k, device=x.device, dtype=x.dtype) - k // 2
    w = torch.exp(-ax ** 2 / (2 * sigma ** 2)); w = w / w.sum(); C = x.size(1)
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), w.view(1, 1, 1, k).expand(C, 1, 1, k), groups=C)
    return F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="reflect"), w.view(1, 1, k, 1).expand(C, 1, k, 1), groups=C)


def sobel(x):
    kx = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]], device=x.device, dtype=x.dtype).view(1, 1, 3, 3)
    gx, gy = F.conv2d(x, kx, padding=1), F.conv2d(x, kx.transpose(2, 3), padding=1)
    return torch.sqrt(gx ** 2 + gy ** 2 + 1e-12)


def _norm_pos(m):
    q = torch.quantile(m.flatten(1), 0.99, dim=1).view(-1, 1, 1, 1)
    return (m / (q + 1e-8)).clamp(0, 1)


def _norm_minmax(m):
    lo, hi = m.amin((1, 2, 3), keepdim=True), m.amax((1, 2, 3), keepdim=True)
    return (m - lo) / (hi - lo + 1e-8)


def _to_input(m, hw, sigma, norm):
    m = F.interpolate(m, size=hw, mode="bilinear", align_corners=False)
    return norm(gaussian_blur(m, sigma))


def seg_score_weights(seg):
    prob = torch.sigmoid(seg); pred = (prob > 0.5).float()
    has = pred.flatten(1).sum(1) > 0
    return torch.where(has.view(-1, 1, 1, 1), pred, prob.detach())  # explain predicted lesion; else soft evidence


def explain(model, x, task="seg", target=None, sigma=2.0, with_layers=False):
    """See _explain. Always restores model state, even if the forward/backward raises."""
    try:
        return _explain(model, x, task, target, sigma, with_layers)
    finally:
        model.keep_feats = False; model._feats = {}; model.cls_head.last_feat = None


def _explain(model, x, task="seg", target=None, sigma=2.0, with_layers=False):
    """x: (B,1,H,W) in [0,1]. task: 'seg' | 'cls'. Returns dict(maps={variant:(B,1,H,W) in [0,1]}, layers=[...]).
    Variants: gea (proposed, all layers), gea_shallow/mid/deep, effect, gate, gate_max, gradcam, saliency, random."""
    model.eval()
    B, _, H, W = x.shape
    x = x.detach().clone().requires_grad_(True)
    model.keep_feats = True
    with GateTap(model) as tap:
        seg, cls = model(x)
        if task == "seg":
            score = (seg * seg_score_weights(seg)).sum(); feat = model._feats["seg"]
        else:
            tgt = cls.argmax(1) if target is None else target
            score = cls.gather(1, tgt.view(-1, 1)).sum(); feat = model._feats["cls"]
        recs = tap.records
        grads = torch.autograd.grad(score, [r["out"] for r in recs] + [feat, x], allow_unused=True)
    model.keep_feats = False; model._feats = {}; model.cls_head.last_feat = None  # drop graph refs (keeps model deep-copyable)
    ag = model.attention_maps() if hasattr(model, "attention_maps") else None   # Attention U-Net only (psi of the last forward pass)
    maps, layers, strides = {}, [], []
    acc = {k: [] for k in ("gea", "effect", "gate", "gate_max", "gea_g1")}
    raw_acc, raw = {"gea": [], "effect": []}, {}   # raw = magnitudes BEFORE per-image normalisation (needed to judge silence on normal tissue)
    with torch.no_grad():
        for r, g in zip(recs, grads[:len(recs)]):
            if g is None:  # layer does not influence this task's score
                continue
            out, xin, gate = r["out"].detach(), r["x"].detach(), r["gate"].detach()
            e = out - xin; st = H / out.shape[-1]
            vals = {"gea": (F.relu((e * g).sum(1, keepdim=True)), _norm_pos),
                    "effect": (e.mean(1, keepdim=True), _norm_pos),
                    "gate": (gate.mean(1, keepdim=True), _norm_minmax),
                    "gate_max": (gate.amax(1, keepdim=True), _norm_minmax)}
            vals["gea_g1"] = (F.relu(((e / gate.clamp_min(1e-6)) * g).sum(1, keepdim=True)), _norm_pos)   # A4.4 control: gate effect with G replaced by one, ReLU(T - x)
            gm = gate.mean(1, keepdim=True)   # raw (un-normalised) gate range, so figures can state the true values
            lay = dict(name=r["name"], stride=st, gate_lo=float(gm.amin()), gate_hi=float(gm.amax()))
            for k, (m, nf) in vals.items():
                mm = _to_input(m, (H, W), sigma, nf); acc[k].append(mm); lay[k] = mm
                if k in raw_acc:
                    raw_acc[k].append(gaussian_blur(F.interpolate(m, size=(H, W), mode="bilinear", align_corners=False), sigma))
            strides.append(st); layers.append(lay)
        for k, lst in acc.items():
            if lst:
                maps[k] = torch.stack(lst).mean(0)
        for k, lst in raw_acc.items():
            if lst:
                raw[k] = torch.stack(lst).mean(0)
        for nm, cond in (("gea_shallow", lambda s: s <= 2), ("gea_mid", lambda s: s == 4), ("gea_deep", lambda s: s >= 8)):
            sel = [l["gea"] for l in layers if cond(l["stride"])]
            if sel:
                maps[nm] = torch.stack(sel).mean(0)
        for nm, cond in (("gea_g1_shallow", lambda s: s <= 2), ("gea_g1_mid", lambda s: s == 4), ("gea_g1_deep", lambda s: s >= 8)):
            sel = [l["gea_g1"] for l in layers if cond(l["stride"])]
            if sel:
                maps[nm] = torch.stack(sel).mean(0)
        a = grads[len(recs)].mean((2, 3), keepdim=True)
        maps["gradcam"] = _to_input(F.relu((a * feat.detach()).sum(1, keepdim=True)), (H, W), sigma, _norm_pos)
        maps["saliency"] = _norm_pos(gaussian_blur(grads[-1].abs(), sigma))
        raw["gradcam"] = gaussian_blur(F.interpolate(F.relu((a * feat.detach()).sum(1, keepdim=True)), size=(H, W), mode="bilinear", align_corners=False), sigma)
        raw["saliency"] = gaussian_blur(grads[-1].abs(), sigma)
        if ag is not None:   # intrinsic attention-gate maps, normalised exactly like the other maps
            maps["ag"] = _to_input(ag["mean"], (H, W), sigma, _norm_pos); maps["ag_fine"] = _to_input(ag["fine"], (H, W), sigma, _norm_pos)
            raw["ag"] = gaussian_blur(F.interpolate(ag["mean"], size=(H, W), mode="bilinear", align_corners=False), sigma)
        x0 = x.detach()  # non-learned controls: if a gate map is no better than these, the gate adds nothing
        maps["sobel"] = _norm_pos(gaussian_blur(sobel(gaussian_blur(x0, 2.0)), sigma))
        maps["localvar"] = _norm_pos(gaussian_blur(torch.sqrt(gaussian_blur((x0 - gaussian_blur(x0, 2.0)) ** 2, 4.0) + 1e-12), sigma))
        gen = torch.Generator().manual_seed(0)
        maps["random"] = _norm_minmax(gaussian_blur(torch.rand(B, 1, H, W, generator=gen).to(x.device), 8.0))
        out = dict(maps=maps, raw=raw, seg_prob=torch.sigmoid(seg.detach()), cls_prob=F.softmax(cls.detach(), 1))
    if with_layers:
        out["layers"] = layers
    return out


# ----------------------------------------------------------------------------
# Causal intervention: scale the gate EFFECT (out - x = g * ReLU(T - x)) of SAGA layers, selected by scale.
_BLOCK_STRIDE = {"inc": 1, "down1": 2, "down2": 4, "down3": 8, "down4": 16, "up1": 8, "up2": 4, "up3": 2, "up4": 1, "cls_head": 16}
GROUPS = {"shallow": lambda s: s <= 2, "mid": lambda s: s == 4, "deep": lambda s: s >= 8, "all": lambda s: True}


def name_stride(name):
    return _BLOCK_STRIDE.get(name.split(".")[0])


class GateScale:
    """with GateScale(model, group, alpha): ...   multiplies the gate effect of every SAGA layer in `group` by alpha
    (alpha=1: unchanged, 0: the layer becomes the identity). Groups are defined by feature-map stride:
    shallow <=2, mid =4, deep >=8 (encoder and decoder alike). A knock-out on a trained network is a blunt tool (downstream layers
    never saw such inputs), so interpret changes as dependence on that stage, not as proof of a specific mechanism."""
    def __init__(self, model, group="all", alpha=1.0):
        self.model, self.group, self.alpha, self._h, self._x = model, group, float(alpha), [], {}

    def __enter__(self):
        sel = GROUPS[self.group]
        for name, m in self.model.named_modules():
            st = name_stride(name) if isinstance(m, SAGA) else None
            if st is None or not sel(st):
                continue

            def pre(mod, a):
                self._x[id(mod)] = a[0]

            def post(mod, a, o):
                x = self._x[id(mod)]
                if isinstance(o, tuple):
                    return (x + self.alpha * (o[0] - x), o[1])
                return x + self.alpha * (o - x)
            self._h += [m.register_forward_pre_hook(pre), m.register_forward_hook(post)]
        return self

    def __exit__(self, *exc):
        for h in self._h:
            h.remove()
        self._h, self._x = [], {}
