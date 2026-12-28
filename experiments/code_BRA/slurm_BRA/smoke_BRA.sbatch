#!/bin/bash
#SBATCH --job-name=bra_smoke
#SBATCH --output=/dist_home/siju/AFS/slurm_logs_BRA/%x_%j.out
# Crash test only (2 epochs, tiny analysis sizes).  Output goes to study_BRA/smoke and is deleted afterwards.  No value from it is a result.
set -uo pipefail
source "${CODE_DIR:-/dist_home/siju/AFS/code_BRA}/slurm_BRA/env_BRA.sh"; cd "$CODE_DIR"
OUTD="$STUDY/smoke"; mkdir -p "$OUTD"; SECONDS=0
for ARM in saga au_saga; do
  python train.py --data_root "$DATA_ROOT" --fold_file "$FOLD_FILE" --act "$ARM" --fold 0 --seed 0 --aug_speckle 0.0 --lr "$LR" --epochs 2 --out_dir "$OUTD" || { echo "SMOKE FAIL train $ARM"; exit 1; }
  RD="$OUTD/busi/$ARM/fold0_seed0"
  python evaluate.py --run_dir "$RD" --do speckle,interp,sanity --n_loc 8 --n_faith 4 --n_sanity 4 --sanity_seeds 1 || { echo "SMOKE FAIL evaluate $ARM"; exit 1; }
  python - "$RD" <<'P'
import sys, os, json, glob, numpy as np, pandas as pd, torch
sys.path.insert(0, os.getcwd()); rd = sys.argv[1]
from evaluate import load_run
from gates import GateTap, name_stride
dev = "cuda" if torch.cuda.is_available() else "cpu"
cfg, model, test = load_run(rd, dev, "test")
with torch.no_grad(), GateTap(model) as tap:
    model(test.batch(np.arange(4), dev)[0])
names = [r["name"] for r in tap.records]; st = [name_stride(n) for n in names]
print("GATE LAYERS", len(names), "shallow(stride<=2)", sum(s <= 2 for s in st), "all gates finite", all(bool(torch.isfinite(r["gate"]).all()) for r in tap.records))
bad = []
for f in glob.glob(rd + "/analysis/*.csv") + [rd + "/per_image.csv"]:
    t = pd.read_csv(f); num = t.select_dtypes("number")
    if not np.isfinite(num.values[~np.isnan(num.values)]).all():
        bad.append(f)
print("NON-FINITE FILES", bad, "| n analysis files", len(glob.glob(rd + "/analysis/*.csv")), "| per_image rows", len(pd.read_csv(rd + "/per_image.csv")))
P
done
echo "SMOKE DONE in $SECONDS s"
