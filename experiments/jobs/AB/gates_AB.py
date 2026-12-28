"""A4.10 assumption gates G1 to G5 (protocol A4.10.4). python gates_AB.py --out DIR            (real checkpoints, GPU)
python gates_AB.py --mock --out DIR   (random-initialised small network, no data and no checkpoint: dry run of G2, G3, G4 on CPU)
A failed gate is reported with its numbers and the script exits with code 1."""
import argparse, ast, glob, json, os, sys, types
sys.path.insert(0, os.environ.get("CODE_DIR", "/dist_home/siju/AFS/code_AB"))
import numpy as np, pandas as pd, torch
import abcam

A = "/dist_home/siju/AFS"
SETS = {"unet_clean": f"{A}/study/runs/busi/saga", "unet_mild": f"{A}/study_0.025/runs/busi/saga",
        "au_clean": f"{A}/study_A4/reg0.0/runs/busi/au_saga", "au_mild": f"{A}/study_A4/reg0.025/runs/busi/au_saga"}
p = argparse.ArgumentParser(); p.add_argument("--out", required=True); p.add_argument("--mock", action="store_true"); a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
R = {"device": dev, "mock": a.mock}; ok_all = True


def a45_ablate_class():
    """Take the class `Ablate` of the A4.5 script by its source (the script runs on import, so it cannot be imported)."""
    src = open(f"{A}/code_GF/channel_ablation.py").read(); tree = ast.parse(src)
    node = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Ablate"][0]
    ns = {"torch": torch, "SAGA": __import__("saga").SAGA, "dev": dev}
    exec(compile(ast.Module([node], []), "channel_ablation.py", "exec"), ns); return ns["Ablate"]


def get_cases():
    """(label, model, x list, test images) per set. Mock: one random small network and random images."""
    if a.mock:
        from models import build_model
        torch.manual_seed(0); m = build_model("saga", 8).to(dev).eval()
        for mod in m.modules():                       # give the batch norms non-trivial statistics so that nothing is constant
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.running_mean.normal_(0, 0.1); mod.running_var.uniform_(0.5, 1.5)
        xs = [torch.rand(1, 1, 64, 64, device=dev) for _ in range(20)]
        return [("mock", m, xs, None)]
    from evaluate import load_run, pick_idx
    out = []
    for st, root in SETS.items():
        rd = sorted(glob.glob(root + "/fold*_seed*"))[0]; cfg, m, test = load_run(rd, dev, "test")
        idx = pick_idx(test, 0, seed=0, lesion_only=True)[:20]
        xs = [test.batch(np.array([i]), dev)[0] for i in idx]; out.append((st, m, xs, (rd, test, idx)))
    return out


cases = get_cases(); Ablate = a45_ablate_class()

# ---- G1 reproduction (real checkpoints only), as amended in A4.10.11
# GEA-mid: the saved A4.4 values (study_GF/<set>/fold0_seed0/localization.csv), all four sets, limit 1e-4.
# Grad-CAM: the analysis/localization.csv of the run. It must match (limit 1e-4) in the two Attention U-Net sets only. In the U-Net sets the difference is reported without a verdict.
if not a.mock:
    from gates import explain
    import interp as I
    g1 = {}
    for st, m, xs, (rd, test, idx) in cases:
        refs = {"gea_mid": pd.read_csv(f"{A}/study_GF/{st}/fold0_seed0/localization.csv"), "gradcam": pd.read_csv(f"{rd}/analysis/localization.csv")}
        TOL = {"auroc": 1e-4, "mass_ratio": 1e-4, "topk_iou": 1e-3, "pointing": 1e-3}   # A4.10.13: the two discrete measures have 1e-3
        worst = {"gea_mid": 0.0, "gradcam": 0.0}; ratio = {"gea_mid": 0.0, "gradcam": 0.0}; per = {"gea_mid": {}, "gradcam": {}}
        n = {"gea_mid": 0, "gradcam": 0}; missing = {"gea_mid": 0, "gradcam": 0}
        for k in range(3):
            x, mk, _ = test.batch(np.array([idx[k]]), dev); gt = mk[0, 0].cpu().numpy() > 0.5
            for task in ("seg", "cls"):
                maps = explain(m, x, task)["maps"]
                for v in ("gea_mid", "gradcam"):
                    s = I.localization_scores(maps[v][0, 0].cpu().numpy(), gt); sv = refs[v]
                    row = sv[(sv.task == task) & (sv.variant == v) & (sv.id == test.ids[idx[k]])]
                    if s is None or not len(row):
                        missing[v] += 1; continue
                    for q in ("auroc", "pointing", "mass_ratio", "topk_iou"):
                        d_ = abs(s[q] - float(row[q].iloc[0])); worst[v] = max(worst[v], d_); ratio[v] = max(ratio[v], d_ / TOL[q]); per[v][q] = max(per[v].get(q, 0.0), d_); n[v] += 1
        gea_ok = bool(ratio["gea_mid"] < 1 and missing["gea_mid"] == 0 and n["gea_mid"] > 0)
        gc_req = st.startswith("au"); gc_ok = bool(ratio["gradcam"] < 1 and missing["gradcam"] == 0 and n["gradcam"] > 0)
        g1[st] = dict(gea_mid=dict(max_abs_diff=worst["gea_mid"], max_diff_by_measure=per["gea_mid"], n_values=n["gea_mid"], missing=missing["gea_mid"], ok=gea_ok),
                      gradcam=dict(max_abs_diff=worst["gradcam"], max_diff_by_measure=per["gradcam"], n_values=n["gradcam"], missing=missing["gradcam"], required=gc_req, ok=gc_ok),
                      ok=bool(gea_ok and (gc_ok or not gc_req)))
    R["G1"] = g1; ok_all &= all(v["ok"] for v in g1.values())

# ---- G2 ablation check against the A4.5 function; empty ablation exact
g2 = {}
for st, m, xs, _ in cases:
    x = xs[0]; layers = abcam.stride4_layers(m); worst, worst_zero = 0.0, 0.0
    with torch.no_grad():
        base = m(x)
        empty = abcam.ablated_logits(m, x, layers[0], -1, "effect")
        empty_diff = max(float((empty[0] - base[0]).abs().max()), float((empty[1] - base[1]).abs().max()))
        for ly in layers:
            mod = dict(m.named_modules())[ly]; C = mod.spatial_conv.weight.shape[0]
            for ch in sorted({0, C // 2, C - 1}):
                new = abcam.ablated_logits(m, x, ly, ch, "effect"); msk = torch.zeros(C, dtype=torch.bool); msk[ch] = True
                with Ablate(m, {ly: msk}):
                    old = m(x)
                worst = max(worst, float((new[0] - old[0]).abs().max()), float((new[1] - old[1]).abs().max()))
                newz = abcam.ablated_logits(m, x, ly, ch, "zero")
                def hz(mod_, args, out, ch=ch):
                    o = out.clone(); o[:, ch] = 0; return o
                h = mod.register_forward_hook(hz)
                try:
                    oz = m(x)
                finally:
                    h.remove()
                worst_zero = max(worst_zero, float((newz[0] - oz[0]).abs().max()), float((newz[1] - oz[1]).abs().max()))
    g2[st] = dict(max_diff_effect_vs_A45=worst, max_diff_zero_vs_manual=worst_zero, empty_ablation_max_diff=empty_diff, n_layers=len(layers),
                  ok=bool(worst < 1e-5 and worst_zero < 1e-5 and empty_diff == 0.0))
R["G2"] = g2; ok_all &= all(v["ok"] for v in g2.values())

# ---- G3 batching invariance and determinism
g3 = {}
for st, m, xs, _ in cases:
    x = xs[1]; ref = abcam.reference(m, x); ly = abcam.stride4_layers(m)[0]; worst = 0.0
    for mode in abcam.MODES:
        d1 = abcam.channel_drops(m, x, ly, mode, ref, chunk=1); d64 = abcam.channel_drops(m, x, ly, mode, ref, chunk=64)
        worst = max(worst, float((d1["seg"] - d64["seg"]).abs().max()), float((d1["cls"] - d64["cls"]).abs().max()))
    m1, m2 = abcam.abc_maps(m, x), abcam.abc_maps(m, x)
    det = max(float((m1[t][k] - m2[t][k]).abs().max()) for t in ("seg", "cls") for k in ("abc", "abc_effect"))
    scale = max(1.0, abs(ref["s_seg"]), abs(ref["s_cls"]))   # the score is a sum over pixels, so the tolerance is relative to its size
    g3[st] = dict(max_diff_chunk1_vs_64=worst, score_scale=scale, relative_diff=worst / scale, max_diff_repeat=det, ok=bool(worst / scale < 1e-3 and det <= 1e-6))
R["G3"] = g3; ok_all &= all(v["ok"] for v in g3.values())

# ---- G4 non-degenerate maps (segmentation task, first 20 images)
g4 = {}
for st, m, xs, _ in cases:
    nd = {"abc": 0, "abc_effect": 0}
    for x in xs:
        mp = abcam.abc_maps(m, x)["seg"]
        for k in nd:
            nd[k] += int(float(mp[k].std()) > 1e-8)
    g4[st] = dict(n_images=len(xs), share_nonconstant={k: v / len(xs) for k, v in nd.items()}, ok=bool(all(v / len(xs) >= 0.9 for v in nd.values())))
R["G4"] = g4; ok_all &= all(v["ok"] for v in g4.values())

# ---- G5 cost (real checkpoints only)
if not a.mock:
    import run_AB
    g5 = {}; total_h = 0.0
    for st in ("unet_clean", "au_clean"):
        r = run_AB.main(types.SimpleNamespace(set=st, run_index=0, loc_limit=0, n_faith=30, chunk=64, max_images=5, time_only=True, out=a.out))
        h = r["sec_per_image"] * r["n_images_full"] * 30 / 3600.0; g5[st] = dict(sec_per_image=r["sec_per_image"], images_per_run=r["n_images_full"], hours_for_30_runs=h); total_h += h
    n_loc_per_run = g5["unet_clean"]["images_per_run"]
    limit_applies = bool(n_loc_per_run > 100)
    loc_limit = 100 if (total_h > 30 and limit_applies) else 0
    g5.update(projected_total_gpu_hours=total_h, threshold_hours=30, loc_limit=loc_limit, reduction_rule_applicable=limit_applies,
              ok=bool(total_h <= 30 or limit_applies))
    R["G5"] = g5; ok_all &= g5["ok"]
    # write-path smoke check (code fault test, not a protocol gate): two images, all output files written, no non-finite numbers. Output deleted, values not printed.
    import shutil
    sd = f"{a.out}/smoke_tmp"; sm = {}
    try:
        run_AB.main(types.SimpleNamespace(set="unet_clean", run_index=0, loc_limit=0, n_faith=30, chunk=64, max_images=2, time_only=False, out=sd))
        td = glob.glob(f"{sd}/unet_clean/fold*_seed*")[0]
        for fn in ("localization.csv", "faithfulness.csv", "channel_agree.csv", "map_agree.csv"):
            df = pd.read_csv(f"{td}/{fn}"); num = df.select_dtypes("number")
            sm[fn] = dict(rows=len(df), all_finite=bool(np.isfinite(num.values).all()))
        sm["done_json"] = os.path.exists(f"{td}/done.json"); sm["ok"] = bool(all(v["rows"] > 0 and v["all_finite"] for k, v in sm.items() if k.endswith(".csv")) and sm["done_json"])
    except Exception as e:
        sm = dict(ok=False, error=repr(e))
    shutil.rmtree(sd, ignore_errors=True); R["smoke_write_path"] = sm; ok_all &= sm["ok"]
    os.makedirs(a.out, exist_ok=True); json.dump(dict(loc_limit=loc_limit), open(f"{a.out}/AB_config.json", "w"))

R["all_passed"] = bool(ok_all)
os.makedirs(a.out, exist_ok=True); json.dump(R, open(f"{a.out}/gates_AB_result.json", "w"), indent=1, default=float)
print(json.dumps(R, indent=1, default=float)); sys.exit(0 if ok_all else 1)
