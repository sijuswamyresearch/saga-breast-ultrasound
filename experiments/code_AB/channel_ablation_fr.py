"""A4.6 F5: channel ablation on FReLU (or SAGA) networks. python channel_ablation_fr.py --act frelu --set au_mild [--only_first K --n_img N --out DIR]"""
import argparse, csv, glob, json, os, sys
sys.path.insert(0, "/dist_home/siju/AFS/code_GF")
import numpy as np, torch
import gates_FR; gates_FR.install()
from evaluate import load_run, pick_idx
from gates import GateTap, seg_score_weights
A = "/dist_home/siju/AFS"
SETS_ALL = {"saga": {"unet_clean": f"{A}/study/runs/busi/saga", "unet_mild": f"{A}/study_0.025/runs/busi/saga", "au_clean": f"{A}/study_A4/reg0.0/runs/busi/au_saga", "au_mild": f"{A}/study_A4/reg0.025/runs/busi/au_saga"},
            "frelu": {"unet_clean": f"{A}/study/runs/busi/frelu", "unet_mild": f"{A}/study_0.025/runs/busi/frelu", "au_clean": f"{A}/study_A4/reg0.0/runs/busi/au_frelu", "au_mild": f"{A}/study_A4/reg0.025/runs/busi/au_frelu"}}
p = argparse.ArgumentParser(); p.add_argument("--act", required=True, choices=["saga", "frelu"]); p.add_argument("--set", required=True, choices=list(SETS_ALL["saga"])); p.add_argument("--n_img", type=int, default=40)
p.add_argument("--only_first", type=int, default=0); p.add_argument("--out", default=f"{A}/study_GF/ablation_frelu"); a = p.parse_args(); SETS = SETS_ALL[a.act]
dev = "cuda" if torch.cuda.is_available() else "cpu"; KS = (0.001, 0.0025, 0.005, 0.01, 0.02, 0.05); NRAND = 5
from saga import SAGA
from models import FReLU

def channel_scores(model, x):
    """Per image. Returns names of SAGA layers with a gradient, and per-layer dict of channel score vectors."""
    model.eval(); x = x.detach().clone().requires_grad_(True)
    try:
        with GateTap(model) as tap:
            seg, cls = model(x); score = (seg * seg_score_weights(seg)).sum(); recs = tap.records
            grads = torch.autograd.grad(score, [r["out"] for r in recs], allow_unused=True)
    finally:
        model.keep_feats = False; model._feats = {}
        if hasattr(model, "cls_head"): model.cls_head.last_feat = None
    S = {}
    with torch.no_grad():
        for r, g in zip(recs, grads):
            if g is None: continue
            out, xin, gate = r["out"].detach(), r["x"].detach(), r["gate"].detach(); e = out - xin
            S[r["name"]] = dict(gea=(e * g).sum((2, 3))[0], gea_g1=((e / gate.clamp_min(1e-6)) * g).sum((2, 3))[0],
                                effect=e.abs().mean((2, 3))[0], gradcam=(g.mean((2, 3)) * out.mean((2, 3)))[0])
    return S

class Ablate:
    """Forward hooks that set out_c = x_c (the SAGA effect of channel c removed) for the channels given in masks {layer name: bool (C,)}."""
    def __init__(self, model, masks): self.model, self.masks, self.h = model, masks, []
    def __enter__(self):
        for n, m in self.model.named_modules():
            if isinstance(m, (SAGA, FReLU)) and n in self.masks:
                msk = self.masks[n].to(dev).view(1, -1, 1, 1).float()
                self.h.append(m.register_forward_hook(lambda mod, args, out, msk=msk: out * (1 - msk) + args[0] * msk))
        return self
    def __exit__(self, *e):
        for h in self.h: h.remove()

def dice_of(model, x, gt, masks):
    with torch.no_grad(), Ablate(model, masks):
        seg = model(x)[0]
    pr = (seg[0, 0] > 0); inter = (pr & gt).sum().item(); den = pr.sum().item() + gt.sum().item()
    return 2 * inter / den if den else 1.0, seg

def masks_from(order, names, sizes, k):
    flat = torch.cat([torch.full((s,), i) for i, s in enumerate(sizes)]); idx = torch.cat([torch.arange(s) for s in sizes])
    sel = order[:k]; M = {n: torch.zeros(s, dtype=torch.bool) for n, s in zip(names, sizes)}
    for j in sel.tolist(): M[names[flat[j]]][idx[j]] = True
    return M

def wcsv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

dirs = sorted(glob.glob(SETS[a.set] + "/fold*_seed*"))
if a.only_first: dirs = dirs[:a.only_first]
print(a.set, len(dirs), "runs", flush=True)
for rd in dirs:
    tag = os.path.basename(rd); out = f"{a.out}/{a.act}/{a.set}/{tag}"; os.makedirs(out, exist_ok=True)
    if os.path.exists(f"{out}/done.json"): print("skip", tag); continue
    cfg, model, test = load_run(rd, dev, "test"); rows = []; rng = np.random.default_rng(0); sanity = []
    for i in pick_idx(test, a.n_img, seed=1, lesion_only=True):
        x, m, _ = test.batch(np.array([i]), dev); gt = m[0, 0] > 0.5
        S = channel_scores(model, x); names = list(S); sizes = [S[n]["gea"].numel() for n in names]; P = sum(sizes)
        base, seg0 = dice_of(model, x, gt, {})
        # sanity: an empty ablation set reproduces the logits
        with torch.no_grad(), Ablate(model, {n: torch.zeros(s, dtype=torch.bool) for n, s in zip(names, sizes)}):
            seg_e = model(x)[0]
        sanity.append(float((seg_e - seg0).abs().max()))
        orders = {}
        for key in (("gea", "effect", "gradcam") if a.act == "frelu" else ("gea", "gea_g1", "effect", "gradcam")):   # for FReLU the gate-free order equals GEA
            sc = torch.cat([S[n][key] for n in names]).cpu(); orders[key] = torch.argsort(sc, descending=True)
        orders["gea_reverse"] = torch.argsort(torch.cat([S[n]["gea"] for n in names]).cpu(), descending=False)
        orders["gea_small"] = torch.argsort(torch.cat([S[n]["gea"] for n in names]).cpu().abs(), descending=False)   # negative control: smallest |score|
        for k in KS:
            kk = max(1, int(round(k * P)))
            for key, od in orders.items():
                d, _ = dice_of(model, x, gt, masks_from(od, names, sizes, kk)); rows.append(dict(id=test.ids[i], order=key, draw=0, k=k, n_channels=kk, pool=P, base_dice=base, dice=d, drop=base - d))
            for dr in range(NRAND):
                od = torch.from_numpy(rng.permutation(P)); d, _ = dice_of(model, x, gt, masks_from(od, names, sizes, kk))
                rows.append(dict(id=test.ids[i], order="random", draw=dr, k=k, n_channels=kk, pool=P, base_dice=base, dice=d, drop=base - d))
    wcsv(f"{out}/channel_ablation.csv", rows); json.dump(dict(run=rd, n_rows=len(rows), max_empty_ablation_logit_diff=max(sanity)), open(f"{out}/done.json", "w"))
    print("done", tag, len(rows), "empty-ablation max logit diff", max(sanity), flush=True)
