#!/bin/bash
#SBATCH --job-name=saga_aggregate
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/%x_%j.out
set -uo pipefail
CODE_DIR="${CODE_DIR:-/dist_home/siju/AFS/sagaseg/code}"; source "$CODE_DIR/slurm/env.sh"; cd "$CODE_DIR"
mkdir -p "$STUDY/results"
python aggregate.py --runs "$STUDY/runs" --out "$STUDY/results"
rc=$?
python slurm/make_tasks.py --mode status --acts $ACTS_ALL --extra $EXTRA_ALL --folds 0 1 2 3 4 --seeds $SEEDS --dataset "$DATASET" --out "$STUDY" | tee "$STUDY/results/status.txt"
rm -rf "$LOCAL_ROOT"; exit $rc
