"""Build code_A4 from code_A3: Attention U-Net backbone (act names 'au_<act>'), attention-gate map ('ag','ag_fine') in explain/evaluate.
Run once on the server: python3 patch_A4.py   (refuses to overwrite an existing code_A4)."""
import shutil, sys
from pathlib import Path
A = Path("/dist_home/siju/AFS"); src, dst = A / "code_A3", A / "code_A4"
if dst.exists():
    sys.exit("code_A4 exists, not overwritten")
shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

def sub(fn, old, new, count=1):
    p = dst / fn; t = p.read_text()
    assert t.count(old) == count, f"{fn}: anchor found {t.count(old)}x: {old[:60]!r}"
    p.write_text(t.replace(old, new))

# ---------------- models.py: Attention U-Net ----------------
sub("models.py", "def check_randomization_coverage(model):", '''class AttentionGate(nn.Module):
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


def check_randomization_coverage(model):''')
sub("models.py", '''    attn = "se" if name.endswith("_se") else None
    act = name.replace("_se", "")
    assert act in ACTS, f"unknown activation {act}"
    model = DualTaskUNet(act, attn, base, in_ch, n_cls)''', '''    au = name.startswith("au_")            # 'au_<act>' = Attention U-Net with that activation (protocol A4)
    if au:
        name = name[3:]
    attn = "se" if name.endswith("_se") else None
    act = name.replace("_se", "")
    assert act in ACTS, f"unknown activation {act}"
    model = (DualTaskAttUNet if au else DualTaskUNet)(act, attn, base, in_ch, n_cls)''')

# ---------------- gates.py: attention-gate map next to the other maps ----------------
sub("gates.py", "    model.keep_feats = False; model._feats = {}; model.cls_head.last_feat = None  # drop graph refs (keeps model deep-copyable)\n",
    "    model.keep_feats = False; model._feats = {}; model.cls_head.last_feat = None  # drop graph refs (keeps model deep-copyable)\n"
    "    ag = model.attention_maps() if hasattr(model, \"attention_maps\") else None   # Attention U-Net only (psi of the last forward pass)\n")
sub("gates.py", "        x0 = x.detach()  # non-learned controls",
    "        if ag is not None:   # intrinsic attention-gate maps, normalised exactly like the other maps\n"
    "            maps[\"ag\"] = _to_input(ag[\"mean\"], (H, W), sigma, _norm_pos); maps[\"ag_fine\"] = _to_input(ag[\"fine\"], (H, W), sigma, _norm_pos)\n"
    "            raw[\"ag\"] = gaussian_blur(F.interpolate(ag[\"mean\"], size=(H, W), mode=\"bilinear\", align_corners=False), sigma)\n"
    "        x0 = x.detach()  # non-learned controls")

# ---------------- evaluate.py / interp.py ----------------
sub("evaluate.py", '"gradcam", "saliency", "sobel", "localvar", "random"]\nPOSTHOC = ("gradcam", "saliency", "sobel", "localvar", "random")',
    '"gradcam", "saliency", "sobel", "localvar", "random", "ag", "ag_fine"]\nPOSTHOC = ("gradcam", "saliency", "sobel", "localvar", "random", "ag", "ag_fine")')
sub("evaluate.py", "    variants = [v for v in VARIANTS if saga or v in POSTHOC]",
    "    has_ag = hasattr(model, \"attention_maps\")\n    variants = [v for v in VARIANTS if (saga or v in POSTHOC) and (has_ag or not v.startswith(\"ag\"))]")
sub("interp.py", 'variants=("gea", "effect", "gate_max", "gradcam")', 'variants=("gea", "effect", "gate_max", "gradcam", "ag")')
print("code_A4 written; files changed: models.py gates.py evaluate.py interp.py")
