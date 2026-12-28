#!/bin/bash
#SBATCH --job-name=ch_abl
#SBATCH --output=/dist_home/siju/AFS/slurm_logs_A4/%x_%A_%a.out
set -uo pipefail
export SAGA_BACKEND=eager
source /dist_home/siju/AFS/env/bin/activate
SETS=(x unet_clean unet_mild au_clean au_mild)
cd /dist_home/siju/AFS/code_GF && python channel_ablation.py --set "${SETS[$SLURM_ARRAY_TASK_ID]}"
