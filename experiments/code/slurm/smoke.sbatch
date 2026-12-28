#!/bin/bash
#SBATCH --job-name=saga_smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=slurm_logs/%x_%j.out
# End-to-end smoke test on synthetic data (checks environment, GPU, Triton, driver, analyses, aggregation). Not a result.
set -uo pipefail
CODE_DIR="${CODE_DIR:-/dist_home/siju/AFS/sagaseg/code}"; export DATASET=synthetic; source "$CODE_DIR/slurm/env.sh"; cd "$CODE_DIR"
python -c "import torch;print('cuda available:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
OUTS="$LOCAL_ROOT/smoke"
python run_experiments.py --dataset synthetic --acts relu saga --folds 0 --seeds 0 --epochs 3 --base 8 --size 64 --n_synth 150 --select_on_val \
  --eval_args "--n_faith 2 --n_sanity 3 --sanity_seeds 2 --K 3 --n_qual 3" --out "$OUTS/runs"
rc=$?; mkdir -p "$PROJ/smoke"; sync_dir "$OUTS" "$PROJ/smoke"; rm -rf "$LOCAL_ROOT"; exit $rc
