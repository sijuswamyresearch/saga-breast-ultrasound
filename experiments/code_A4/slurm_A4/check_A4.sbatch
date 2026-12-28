#!/bin/bash
#SBATCH --job-name=a4_check
#SBATCH --output=/dist_home/siju/AFS/slurm_logs_A4/%x_%j.out
# usage: sbatch check_A4.sbatch gates | stage1      (gates = Stage 0 assumption gates G1, G3, G4 ; stage1 = G2, G5, G6 + validation Dice)
set -uo pipefail
source "${CODE_DIR:-/dist_home/siju/AFS/code_A4}/slurm_A4/env_A4.sh"; cd "$CODE_DIR"
case "$1" in
  gates)  mkdir -p "$STUDY"; python slurm_A4/gates_A4.py --device cuda --base 32 --size 128 --out "$STUDY/gates_A4_result.json";;
  stage1) python slurm_A4/stage1_check_A4.py --arms $ARMS;;
esac
