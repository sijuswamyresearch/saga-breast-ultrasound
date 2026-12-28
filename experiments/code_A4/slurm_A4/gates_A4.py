"""Protocol A4, Stage 0 assumption gates G1, G3, G4 (architecture level; G2, G5, G6 need trained runs: see stage1_check_A4.py).
Usage: SAGA_BACKEND=eager python gates_A4.py [--device cpu|cuda] [--base 8] [--size 64]   -> writes gates_A4_result.json, exit 1 on any failure."""
import argparse, json, sys, warnings
import torch
sys.path.insert(0, "/dist_home/siju/AFS/code_A4")
from models import build_model, count_params, DualTaskAttUNet, check_randomization_coverage
from gates import GateTap, explain
from interp import reinit_module
from saga import SAGA

p = argparse.ArgumentParser(); p.add_argument("--device", default="cpu"); p.add_argument("--base", type=int, default=8); p.add_argument("--size", type=int, default=64)
p.add_argument("--out", default="gates_A4_result.json"); a = p.parse_args()
dev, res = a.device, {}
torch.manual_seed(0)
x = torch.rand(2, 1, a.size, a.size, device=dev)


def n_saga(m):
    return sum(isinstance(s, SAGA) for s in m.modules())


for act in ("relu", "frelu", "saga"):
    plain = build_model(act, a.base).to(dev).eval(); au = build_model("au_" + act, a.base).to(dev).eval()
    assert isinstance(au, DualTaskAttUNet)
    miss, unexp = au.load_state_dict(plain.state_dict(), strict=False)
    g1_keys = (not unexp) and all(".att." in k for k in miss)
    # G1: attention coefficients forced to one must reproduce the plain U-Net exactly
    with torch.no_grad():
        ps, pc = plain(x); au.set_force_one(True); s1, c1 = au(x); au.set_force_one(False); s2, c2 = au(x)
    g1_same = bool(torch.allclose(ps, s1, atol=1e-5) and torch.allclose(pc, c1, atol=1e-5))
    g1_diff = bool((s2 - ps).abs().max() > 1e-4)      # the gates really do something when active
    shapes = bool(s2.shape == ps.shape and c2.shape == pc.shape)
    # G3: gate recording finds every SAGA layer
    with GateTap(au) as tap:
        au(x)
    g3 = (len(tap.records) == n_saga(au) == n_saga(plain)) if act == "saga" else (len(tap.records) == 0)
    # explain() works and returns the right map set
    ex = explain(au, x, "seg")["maps"]; ex_c = explain(au, x, "cls")["maps"]
    keys_ok = ("ag" in ex and "ag_fine" in ex and "gradcam" in ex and ("gea" in ex) == (act == "saga") and "ag" in ex_c)
    shp_ok = all(m.shape == (2, 1, a.size, a.size) for m in ex.values())
    # G4: randomization order covers the attention-gate parameters and re-initialisation changes them
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); gaps = check_randomization_coverage(au)
    before = au.up4.att.wx.weight.detach().clone(); reinit_module(au.get_submodule("up4"))
    g4 = (not gaps) and bool((au.up4.att.wx.weight - before).abs().max() > 0)
    res[act] = dict(params_unet=count_params(plain), params_attunet=count_params(au), missing_keys_only_att=bool(g1_keys), G1_identity_when_forced=g1_same,
                    G1_gates_change_output=g1_diff, shapes=shapes, G3_saga_layers_recorded=int(len(tap.records)), G3_ok=bool(g3), explain_keys_ok=bool(keys_ok),
                    explain_shapes_ok=bool(shp_ok), G4_randomization_covers_att=bool(g4), coverage_gaps=gaps)
    print(act, res[act], flush=True)
ok = all(v["missing_keys_only_att"] and v["G1_identity_when_forced"] and v["G1_gates_change_output"] and v["shapes"] and v["G3_ok"] and v["explain_keys_ok"]
         and v["explain_shapes_ok"] and v["G4_randomization_covers_att"] for v in res.values())
res["ALL_PASS"] = ok; json.dump(res, open(a.out, "w"), indent=1); print("ALL_PASS" if ok else "FAILED"); sys.exit(0 if ok else 1)
