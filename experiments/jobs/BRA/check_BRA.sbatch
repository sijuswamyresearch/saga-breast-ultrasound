#!/bin/bash
#SBATCH --job-name=bra_check
#SBATCH --output=/dist_home/siju/AFS/slurm_logs_BRA/%x_%j.out
# usage: sbatch check_BRA.sbatch gates | g5      (gates = G1 to G4 ; g5 = fault check on the two G5 runs, validation images only)
set -uo pipefail
source "${CODE_DIR:-/dist_home/siju/AFS/code_BRA}/slurm_BRA/env_BRA.sh"; cd "$CODE_DIR"
mkdir -p "$STUDY"
case "$1" in
  gates) python slurm_BRA/gates_BRA.py --out "$STUDY/gates_BRA_result.json";;
  g5)    python slurm_BRA/g5_BRA.py --out "$STUDY/g5_BRA_result.json";;
esac
