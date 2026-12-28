#!/bin/bash
#SBATCH --job-name=saga_merge
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=slurm_logs/%x_%j.out
# Merges the per-method learning-rate files and FAILS if any tuned method is missing (so training never starts with untuned rates).
set -uo pipefail
CODE_DIR="${CODE_DIR:-/dist_home/siju/AFS/sagaseg/code}"; source "$CODE_DIR/slurm/env.sh"
TASKS="${TASKS_FILE:-$STUDY/tasks_tune.txt}"; cd "$CODE_DIR"
python run_experiments.py --merge_lrs --out "$STUDY/runs" || { rm -rf "$LOCAL_ROOT"; exit 1; }
missing=0
while read -r ACT GL; do
  [ -z "$ACT" ] && continue; TAG="$ACT"; [ "$GL" != "none" ] && TAG="${ACT}_gl${GL}"
  [ -f "$STUDY/runs/lrs/$TAG.json" ] || { echo "MISSING learning rate for $TAG"; missing=1; }
done < "$TASKS"
rm -rf "$LOCAL_ROOT"; exit $missing
