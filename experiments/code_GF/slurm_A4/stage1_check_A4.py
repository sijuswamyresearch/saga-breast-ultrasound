"""Protocol A4 Stage 1 (validation images of fold 0 only; no test image is read).  Gates G2 (AG coefficients vary), G5 (same pipeline), G6 (training parity)
and the validation lesion Dice of every arm.  Usage: python stage1_check_A4.py [--arms au_relu au_frelu au_saga]  -> study_A4/stage1_validation.csv + stage1_gates.json"""
import argparse, csv, json, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, "/dist_home/siju/AFS/code_A4")
from evaluate import load_run
from metrics import predict_dataset, per_image_table, summarize
from gates import explain
A = "/dist_home/siju/AFS"; dev = "cuda" if torch.cuda.is_available() else "cpu"
p = argparse.ArgumentParser(); p.add_argument("--arms", nargs="*", default=["au_relu", "au_frelu", "au_saga"]); a = p.parse_args(); OUTSUF = "_" + "_".join(a.arms) if a.arms != ["au_relu", "au_frelu", "au_saga"] else ""
IGN = {"out_dir", "lr_file", "no_test", "run_name", "data_root", "act", "tag", "n_params", "train_code_hash", "env", "meta"}
def REF(reg, ref, arm):   # U-Net counterpart runs; the k1 arm has its reference in the A3 Stage 1 folder
    return f"{A}/study_A3/reg{reg}/runs/busi/saga_k1" if arm == "au_saga_k1" else f"{A}/{ref}/runs/busi/{arm[3:]}"


rows, g2, g5 = [], [], []
for reg, ref in (("0.025", "study_0.025"), ("0.0", "study")):
    for arm in a.arms:
        for s in range(3):
            rd = f"{A}/study_A4/reg{reg}/runs/busi/{arm}/fold0_seed{s}"
            cfg, model, val = load_run(rd, dev, "val")
            sp, cp = predict_dataset(model, val, dev); r = summarize(per_image_table(val, sp, cp))
            # G2: SD over validation images of the (mean-over-pixels) attention coefficient of each gate, and of the 4-gate map
            ref_cfg = json.load(open(f"{REF(reg, ref, arm)}/fold0_seed{s}/config.json"))
            g5.append(dict(regime=reg, arm=arm, seed=s, same_pipeline=all(cfg.get(k) == ref_cfg.get(k) for k in set(cfg) | set(ref_cfg) if k not in IGN)))
            m = []
            for i in range(len(val)):
                xx, _, _ = val.batch(np.array([i]), dev)
                with torch.no_grad():
                    model(xx)
                m.append([float(g.psi.mean()) for g in model.attention_gates()])
            m = np.array(m)
            g2.append(dict(regime=reg, arm=arm, seed=s, **{f"psi_sd_gate{k + 1}": float(m[:, k].std()) for k in range(4)}, psi_mean=float(m.mean())))
            rows.append(dict(regime=reg, arm=arm, seed=s, n_val=len(val), val_dice=r["dice_lesion"])); print(rows[-1], flush=True)
d = pd.DataFrame(rows); d.to_csv(f"{A}/study_A4/stage1_validation{OUTSUF}.csv", index=False)
print(d.groupby(["regime", "arm"]).val_dice.agg(["mean", "std"]).round(4).to_string())
# G6: validation Dice of each arm within 0.10 of its U-Net counterpart (fold 0, same seeds), counterpart from the main-study runs
unet = []
for reg, ref in (("0.025", "study_0.025"), ("0.0", "study")):
    for arm in a.arms:
        for s in range(3):
            cfg, model, val = load_run(f"{REF(reg, ref, arm)}/fold0_seed{s}", dev, "val")
            sp, cp = predict_dataset(model, val, dev); unet.append(dict(regime=reg, arm=arm, seed=s, unet_val_dice=summarize(per_image_table(val, sp, cp))["dice_lesion"]))
m = d.merge(pd.DataFrame(unet), on=["regime", "arm", "seed"]); m["diff"] = m.val_dice - m.unet_val_dice
g6 = m.groupby(["regime", "arm"])[["val_dice", "unet_val_dice", "diff"]].mean().round(4); print(g6.to_string())
G2 = pd.DataFrame(g2); print(G2.groupby(["regime", "arm"]).mean(numeric_only=True).round(4).to_string())
out = dict(G2_min_psi_sd_over_images=float(G2[[c for c in G2 if c.startswith("psi_sd")]].min().min()), G2_pass=bool((G2[[c for c in G2 if c.startswith("psi_sd")]] > 0.01).all().all()),
           G5_all_same_pipeline=bool(pd.DataFrame(g5).same_pipeline.all()), G6_max_abs_diff=float(g6["diff"].abs().max()), G6_pass=bool((g6["diff"].abs() <= 0.10).all()))
json.dump(out, open(f"{A}/study_A4/stage1_gates{OUTSUF}.json", "w"), indent=1); G2.to_csv(f"{A}/study_A4/stage1_G2_psi{OUTSUF}.csv", index=False); print(out)
