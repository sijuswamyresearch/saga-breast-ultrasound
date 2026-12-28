"""A4.6 gates G1 to G4, one checkpoint per set. Writes study_GF/frelu_gates/gates_result.json. python check_FR.py"""
import json, os, sys, subprocess
sys.path.insert(0, "/dist_home/siju/AFS/code_GF")
import numpy as np, pandas as pd, torch
import gates_FR; gates_FR.install()
from evaluate import load_run, pick_idx
from gates import explain, GateTap
from models import FReLU
import interp as I
A = "/dist_home/siju/AFS"; OUT = f"{A}/study_GF/frelu_gates"; os.makedirs(OUT, exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"
R = {}; SETS = ["unet_clean", "unet_mild", "au_clean", "au_mild"]
ROOT = {"saga": {"unet_clean": f"{A}/study/runs/busi/saga", "unet_mild": f"{A}/study_0.025/runs/busi/saga", "au_clean": f"{A}/study_A4/reg0.0/runs/busi/au_saga", "au_mild": f"{A}/study_A4/reg0.025/runs/busi/au_saga"},
        "frelu": {"unet_clean": f"{A}/study/runs/busi/frelu", "unet_mild": f"{A}/study_0.025/runs/busi/frelu", "au_clean": f"{A}/study_A4/reg0.0/runs/busi/au_frelu", "au_mild": f"{A}/study_A4/reg0.025/runs/busi/au_frelu"}}
for st in SETS:
    r = {}
    # G1a: SAGA localization values against the saved A4.4 output (3 images, both tasks, gea and gea_mid)
    rd = f"{ROOT['saga'][st]}/fold0_seed0"; cfg, model, test = load_run(rd, dev, "test")
    saved = pd.read_csv(f"{A}/study_GF/{st}/fold0_seed0/localization.csv"); worst = 0.0; n = 0
    for task in ("seg", "cls"):
        for i in pick_idx(test, 0, seed=0, lesion_only=True)[:3]:
            x, m, _ = test.batch(np.array([i]), dev); maps = explain(model, x, task)["maps"]; gt = m[0, 0].cpu().numpy() > 0.5
            for v in ("gea", "gea_mid"):
                s = I.localization_scores(maps[v][0, 0].cpu().numpy(), gt); q = saved[(saved.task == task) & (saved.variant == v) & (saved.id == test.ids[i])]
                for k, val in s.items(): worst = max(worst, abs(float(q[k].iloc[0]) - float(val))); n += 1
    r["G1a_max_abs_diff_localization"] = worst; r["G1a_n_values"] = n; r["G1a_pass"] = worst < 1e-4
    # G2 and G4: FReLU checkpoint
    rd = f"{ROOT['frelu'][st]}/fold0_seed0"; cfg, model, test = load_run(rd, dev, "test"); model.eval()
    ids = pick_idx(test, 0, seed=0, lesion_only=True)[:20]; d_logit = d_max = 0.0; emin = 1.0; ok_sd = 0; nsd = 0; ntap = 0
    for j, i in enumerate(ids):
        x, _, _ = test.batch(np.array([i]), dev)
        with torch.no_grad():
            s0, c0 = model(x)
            with GateTap(model) as tap:
                s1, c1 = model(x)
            if j < 3:
                d_logit = max(d_logit, float((s0 - s1).abs().max()), float((c0 - c1).abs().max())); ntap = len(tap.records)
                mods = dict(model.named_modules())
                for rec in tap.records:
                    mm = mods[rec["name"]]; t = torch.max(rec["x"], mm.bn(mm.conv(rec["x"])))
                    d_max = max(d_max, float((rec["out"] - t).abs().max())); emin = min(emin, float((rec["out"] - rec["x"]).min())); assert bool((rec["gate"] == 1).all())
        mp = explain(model, x, "seg")["maps"]["gea_mid"]; nsd += 1; ok_sd += int(float(mp.flatten().std()) > 1e-8)
    r.update(G2_n_frelu_layers=ntap, G2_max_logit_diff_tap=d_logit, G2_max_abs_out_minus_max_x_T=d_max, G2_min_effect=emin, G2_pass=bool(d_logit == 0.0 and d_max < 1e-5 and emin > -1e-6 and ntap > 0),
             G4_share_nonconstant_map=ok_sd / nsd, G4_pass=ok_sd / nsd >= 0.9)
    R[st] = r; print(st, r, flush=True)
json.dump(R, open(f"{OUT}/gates_result.json", "w"), indent=1)
