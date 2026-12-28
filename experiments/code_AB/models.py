"""Dual-task U-Net (lesion segmentation + 3-class classification) with swappable activations.
Gates are NOT returned by forward(); they are tapped with hooks (see gates.py), so every
activation shares the exact same forward signature: (seg_logits, cls_logits)."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from saga import SAGA

ACTS = ["relu", "silu", "gelu", "mish", "prelu", "frelu", "saga", "saga_b0", "saga_bm1", "saga_glr10", "saga_k1", "frelu_k1"]   # A3: k1 = depthwise 1x1 instead of 3x3 (no spatial context); A1 variants: init_bias 0, init_bias -1, default init with 10x gate lr


class FReLU(nn.Module):
    """Funnel activation, y = max(x, BN(DWConv3x3(x))).
    NOTE: this is exactly SAGA with the gate fixed to 1 (out = x + relu(T-x) = max(x,T)), so it doubles
    as the 'no-gate' ablation of SAGA."""
    def __init__(self, c, k=3):
        super().__init__()
        self.conv = nn.Conv2d(c, c, k, padding=k // 2, groups=c, bias=False)
        self.bn = nn.BatchNorm2d(c)

    def forward(self, x):
        return torch.max(x, self.bn(self.conv(x)))


class SAGAk1(SAGA):
    """A3 control: SAGA with a depthwise 1x1 instead of the depthwise 3x3 (gate kept, no spatial neighbourhood)."""
    def __init__(self, in_channels):
        super().__init__(in_channels=in_channels)
        self.spatial_conv = nn.Conv2d(in_channels, in_channels, 1, groups=in_channels, bias=False)
        self._init_weights()


class SE(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(c, max(c // r, 4)), nn.Linear(max(c // r, 4), c)

    def forward(self, x):
        w = torch.sigmoid(self.fc2(F.relu(self.fc1(x.mean((2, 3))))))
        return x * w[:, :, None, None]


def make_act(name, c):
    return {"relu": lambda: nn.ReLU(inplace=False), "silu": nn.SiLU, "gelu": nn.GELU, "mish": nn.Mish,
            "prelu": lambda: nn.PReLU(c), "frelu": lambda: FReLU(c), "saga": lambda: SAGA(in_channels=c), "saga_b0": lambda: SAGA(in_channels=c, init_bias=0.0), "saga_bm1": lambda: SAGA(in_channels=c, init_bias=-1.0), "saga_glr10": lambda: SAGA(in_channels=c), "saga_k1": lambda: SAGAk1(c), "frelu_k1": lambda: FReLU(c, k=1)}[name]()


def _first(o):
    """SAGA returns (out, gate) when return_gate=True."""
    if isinstance(o, (tuple, list)):
        if len(o) == 0:
            raise ValueError("activation returned an empty sequence")
        return o[0]
    return o


class DoubleConv(nn.Module):
    def __init__(self, i, o, act, attn=None):
        super().__init__()
        self.conv1 = nn.Conv2d(i, o, 3, padding=1, bias=False); self.bn1 = nn.BatchNorm2d(o); self.act1 = make_act(act, o)
        self.conv2 = nn.Conv2d(o, o, 3, padding=1, bias=False); self.bn2 = nn.BatchNorm2d(o); self.act2 = make_act(act, o)
        self.attn = SE(o) if attn == "se" else nn.Identity()

    def forward(self, x):
        x = _first(self.act1(self.bn1(self.conv1(x))))
        x = _first(self.act2(self.bn2(self.conv2(x))))
        return self.attn(x)


class Down(nn.Module):
    def __init__(self, i, o, act, attn):
        super().__init__(); self.pool = nn.MaxPool2d(2); self.conv = DoubleConv(i, o, act, attn)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):
    def __init__(self, c_low, c_skip, c_out, act, attn):
        super().__init__(); self.conv = DoubleConv(c_low + c_skip, c_out, act, attn)

    def forward(self, low, skip):
        low = F.interpolate(low, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([skip, low], 1))


class ClsHead(nn.Module):
    """Lightweight classifier on the 1/16 bottleneck + 1/8 decoder feature (spatial until the final pool,
    so a classification gate map exists). Replaces the full-resolution 512-filter branch of the first draft."""
    def __init__(self, c5, cu1, act, n_cls, width=128, p=0.3):
        super().__init__()
        self.proj = nn.Conv2d(c5 + cu1, width, 1, bias=False); self.bn1 = nn.BatchNorm2d(width); self.act1 = make_act(act, width)
        self.conv = nn.Conv2d(width, width, 3, padding=1, bias=False); self.bn2 = nn.BatchNorm2d(width); self.act2 = make_act(act, width)
        self.drop, self.fc = nn.Dropout(p), nn.Linear(width, n_cls)
        self.last_feat = None

    def forward(self, x5, u1, keep=False):
        u1 = F.adaptive_avg_pool2d(u1, x5.shape[-2:])
        z = _first(self.act1(self.bn1(self.proj(torch.cat([x5, u1], 1)))))
        z = _first(self.act2(self.bn2(self.conv(z))))
        self.last_feat = z if keep else None
        return self.fc(self.drop(z.mean((2, 3))))


class DualTaskUNet(nn.Module):
    def __init__(self, act="saga", attn=None, base=32, in_ch=1, n_cls=3):
        super().__init__()
        b = base
        self.inc = DoubleConv(in_ch, b, act, attn)
        self.down1, self.down2 = Down(b, 2 * b, act, attn), Down(2 * b, 4 * b, act, attn)
        self.down3, self.down4 = Down(4 * b, 8 * b, act, attn), Down(8 * b, 16 * b, act, attn)
        self.up1, self.up2 = Up(16 * b, 8 * b, 8 * b, act, attn), Up(8 * b, 4 * b, 4 * b, act, attn)
        self.up3, self.up4 = Up(4 * b, 2 * b, 2 * b, act, attn), Up(2 * b, b, b, act, attn)
        self.seg_out = nn.Conv2d(b, 1, 1)
        self.cls_head = ClsHead(16 * b, 8 * b, act, n_cls)
        self.in_ch = in_ch; self.keep_feats = False; self._feats = {}

    def forward(self, x):
        assert x.dim() == 4 and x.size(1) == self.in_ch, f"expected (B,{self.in_ch},H,W), got {tuple(x.shape)}"
        z = (x - 0.5) / 0.5
        x1 = self.inc(z); x2 = self.down1(x1); x3 = self.down2(x2); x4 = self.down3(x3); x5 = self.down4(x4)
        u1 = self.up1(x5, x4); u2 = self.up2(u1, x3); u3 = self.up3(u2, x2); u4 = self.up4(u3, x1)
        seg = self.seg_out(u4)
        cls = self.cls_head(x5, u1, keep=self.keep_feats)
        self._feats = {"seg": u4, "cls": self.cls_head.last_feat} if self.keep_feats else {}
        return seg, cls

    def randomization_order(self):
        """Top-down order for cascading randomisation (Adebayo et al. 2018)."""
        return [["seg_out", "cls_head"], ["up4"], ["up3"], ["up2"], ["up1"], ["down4"], ["down3"], ["down2"], ["down1"], ["inc"]]


class AttentionGate(nn.Module):
    """Additive attention gate (Oktay et al., 2018) on a skip connection.  psi = sigmoid(BN(conv1x1(ReLU(Wx x + Wg g)))), skip' = skip * psi.
    The gating signal g is the decoder feature already resized to the skip resolution (implementation choice, stated in protocol A4).
    The ReLU inside the gate is kept in every arm.  `force_one` makes the gate the identity (used only by the G1 gate test)."""
    def __init__(self, c_skip, c_gate, c_mid=None):
        super().__init__()
        c_mid = c_mid or max(c_skip // 2, 1)
        self.wx = nn.Conv2d(c_skip, c_mid, 1, bias=False); self.wg = nn.Conv2d(c_gate, c_mid, 1, bias=True)
        self.psi_conv = nn.Conv2d(c_mid, 1, 1, bias=True); self.psi_bn = nn.BatchNorm2d(1)
        self.psi = None; self.force_one = False

    def forward(self, x, g):
        psi = torch.sigmoid(self.psi_bn(self.psi_conv(F.relu(self.wx(x) + self.wg(g)))))
        self.psi = psi.detach()          # kept for the attention-gate map; no graph reference
        return x if self.force_one else x * psi


class AttUp(Up):
    def __init__(self, c_low, c_skip, c_out, act, attn):
        super().__init__(c_low, c_skip, c_out, act, attn)
        self.att = AttentionGate(c_skip, c_low)

    def forward(self, low, skip):
        low = F.interpolate(low, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        skip = self.att(skip, low)
        return self.conv(torch.cat([skip, low], 1))


class DualTaskAttUNet(DualTaskUNet):
    """DualTaskUNet with an attention gate on each of the four skip connections.  Same widths, depth, heads and randomization_order."""
    def __init__(self, act="saga", attn=None, base=32, in_ch=1, n_cls=3):
        super().__init__(act, attn, base, in_ch, n_cls)
        b = base
        self.up1, self.up2 = AttUp(16 * b, 8 * b, 8 * b, act, attn), AttUp(8 * b, 4 * b, 4 * b, act, attn)
        self.up3, self.up4 = AttUp(4 * b, 2 * b, 2 * b, act, attn), AttUp(2 * b, b, b, act, attn)

    def attention_gates(self):
        return [self.up1.att, self.up2.att, self.up3.att, self.up4.att]

    def set_force_one(self, flag):
        for g in self.attention_gates():
            g.force_one = bool(flag)

    def attention_maps(self):
        """Attention-coefficient maps of the last forward pass: {'mean': mean of the four gates at full size, 'fine': finest gate (up4)}.
        Returns None if no forward pass has happened."""
        ps = [g.psi for g in self.attention_gates()]
        if any(p is None for p in ps):
            return None
        hw = ps[-1].shape[-2:]
        up = [F.interpolate(p, size=hw, mode="bilinear", align_corners=False) for p in ps]
        return dict(mean=torch.stack(up).mean(0), fine=ps[-1])


def check_randomization_coverage(model):
    """Warn if a parameter-bearing module is not reached by randomization_order() or cannot be re-initialised by interp.reinit_module."""
    import warnings
    from saga import SAGA as _S
    groups = [n for grp in model.randomization_order() for n in grp]
    inside_saga = {id(t) for s in model.modules() if isinstance(s, _S) for t in s.modules() if t is not s}
    ok_types = (nn.Conv2d, nn.Linear, nn.BatchNorm2d, nn.PReLU, _S)
    bad = []
    for name, mod in model.named_modules():
        if id(mod) in inside_saga or not list(mod.parameters(recurse=False)) and not isinstance(mod, _S):
            continue
        if not any(name == g or name.startswith(g + ".") for g in groups):
            bad.append(f"{name} (not in randomization_order)")
        elif not isinstance(mod, ok_types):
            bad.append(f"{name} ({type(mod).__name__} not re-initialisable)")
    if bad:
        warnings.warn("randomization coverage gaps: " + "; ".join(bad))
    return bad


def build_model(name, base=32, in_ch=1, n_cls=3):
    from saga_backend import configure
    configure()   # once per process: Triton if it works, otherwise the eager PyTorch path
    """name: one of ACTS, or '<act>_se' for the SE-attention baseline (e.g. relu_se)."""
    au = name.startswith("au_")            # 'au_<act>' = Attention U-Net with that activation (protocol A4)
    if au:
        name = name[3:]
    attn = "se" if name.endswith("_se") else None
    act = name.replace("_se", "")
    assert act in ACTS, f"unknown activation {act}"
    model = (DualTaskAttUNet if au else DualTaskUNet)(act, attn, base, in_ch, n_cls)
    check_randomization_coverage(model)
    return model


def count_params(m):
    return sum(p.numel() for p in m.parameters())  # same definition as evaluate.py
