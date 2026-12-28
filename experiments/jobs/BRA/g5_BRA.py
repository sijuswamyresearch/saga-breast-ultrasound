"""Protocol A4.9.10.6, gate G5: validation lesion Dice of the two fault-check runs (>= 0.30) and their run time.  Validation images only.
Usage (from code_BRA): python slurm_BRA/g5_BRA.py --out study_BRA/g5_BRA_result.json"""
import argparse, csv, json, os, sys
import numpy as np, torch
A = "/dist_home/siju/AFS"; sys.path.insert(0, f"{A}/code_BRA"); os.chdir(f"{A}/code_BRA")
p = argparse.ArgumentParser(); p.add_argument("--out", default="g5_BRA_result.json"); p.add_argument("--study", default=f"{A}/study_BRA"); a = p.parse_args()
from evaluate import load_run
from metrics import predict_dataset, per_image_table
dev = "cuda" if torch.cuda.is_available() else "cpu"; R = {}
for arm in ("au_relu", "saga"):
    d = f"{a.study}/G5/reg0.0/runs/busi/{arm}/fold0_seed0"
    cfg, model, val = load_run(d, dev, "val")
    sp, cp = predict_dataset(model, val, dev); rows = per_image_table(val, sp, cp)
    dice = float(np.mean([r["dice"] for r in rows if r["label"] > 0]))
    h = list(csv.DictReader(open(f"{d}/history.csv")))
    R[arm] = dict(val_lesion_dice=dice, n_val=len(rows), epochs_run=len(h), train_seconds=float(sum(float(x["sec"]) for x in h)), pass_=bool(dice >= 0.30))
    print(arm, R[arm], flush=True)
R["pass"] = all(R[k]["pass_"] for k in ("au_relu", "saga"))
json.dump(R, open(a.out, "w"), indent=1); print("PASS" if R["pass"] else "FAILED"); sys.exit(0 if R["pass"] else 1)
