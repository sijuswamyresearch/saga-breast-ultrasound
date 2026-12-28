#!/bin/bash
#SBATCH --job-name=ab_check
#SBATCH --output=/dist_home/siju/AFS/slurm_logs_AB/%x_%j.out
# usage: sbatch check_AB.sbatch      (gates G1 to G5 of A4.10.4)
set -uo pipefail
source "${CODE_DIR:-/dist_home/siju/AFS/code_AB}/slurm_AB/env_AB.sh"; cd "$CODE_DIR"
mkdir -p "$STUDY"
python slurm_AB/gates_AB.py --out "$STUDY"
