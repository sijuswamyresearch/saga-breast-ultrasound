#!/bin/bash
#SBATCH --job-name=saga_post
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x_%j.out
# Extra analyses on FINISHED runs (relu, frelu, saga): POST_DO (default "normal,gatemaps"). Models are not retrained.
set -uo pipefail
CODE_DIR="${CODE_DIR:-/dist_home/siju/AFS/sagaseg/code}"; source "$CODE_DIR/slurm/env.sh"; cd "$CODE_DIR"
DO="${POST_DO:-normal,gatemaps}"
V=$(python -c "import json;print(json.load(open('$STUDY/results/chosen_variant.json'))['chosen'])" 2>/dev/null || echo gea)
echo "analyses: $DO | gate variant for figures: $V"
for m in relu frelu saga; do
  for rd in "$STUDY/runs/$DATASET/$m"/fold*_seed*; do
    [ -f "$rd/best.pt" ] || continue
    python evaluate.py --run_dir "$rd" --do "$DO" --map_variant "$V" || echo "FAILED: $rd"
  done
done
rm -rf "$LOCAL_ROOT"
