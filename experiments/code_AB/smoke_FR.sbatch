#!/bin/bash
#SBATCH --job-name=fr_smoke
#SBATCH --output=/dist_home/siju/AFS/slurm_logs_A4/%x_%j.out
set -uo pipefail
export SAGA_BACKEND=eager
source /dist_home/siju/AFS/env/bin/activate
cd /dist_home/siju/AFS/code_GF
for act in frelu saga; do
  SECONDS=0; python frelu_study.py --act $act --set au_clean --only_first 1 --max_loc 5 --n_faith 3 --n_sanity 5 --sanity_seeds 1 --out /dist_home/siju/AFS/study_GF/frelu_gates/smoke; echo "$act seconds $SECONDS"
done
