#!/bin/bash
#SBATCH --job-name=saga_probe
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x_%j.out
# Gate-statistics probe on the finished checkpoints (SAGA vs ReLU vs FReLU). Reads data from DATA_ROOT stored in each run config.
set -uo pipefail
CODE_DIR="${CODE_DIR:-/dist_home/siju/AFS/sagaseg/code}"; source "$CODE_DIR/slurm/env.sh"; cd "$CODE_DIR"
mkdir -p "$STUDY/results"
python gate_probe.py --run_dirs "$STUDY/runs/$DATASET/saga/fold*_seed*" "$STUDY/runs/$DATASET/relu/fold*_seed*" "$STUDY/runs/$DATASET/frelu/fold*_seed*" --out "$STUDY/results/gate_probe.csv"
rc=$?; rm -rf "$LOCAL_ROOT"; exit $rc
