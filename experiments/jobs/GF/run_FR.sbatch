#!/bin/bash
#SBATCH --job-name=fr_run
#SBATCH --output=/dist_home/siju/AFS/slurm_logs_A4/%x_%A_%a.out
# A4.7 run plan. Tasks 1-8: maps and controls (act x set). Tasks 9-12: FReLU channel ablation. Finished runs are skipped, so a task can be resubmitted.
set -uo pipefail
export SAGA_BACKEND=eager
source /dist_home/siju/AFS/env/bin/activate
cd /dist_home/siju/AFS/code_GF
ACTS=(x frelu frelu frelu frelu saga saga saga saga)
SETS=(x unet_clean unet_mild au_clean au_mild unet_clean unet_mild au_clean au_mild)
i=$SLURM_ARRAY_TASK_ID
if [ "$i" -le 8 ]; then python frelu_study.py --act "${ACTS[$i]}" --set "${SETS[$i]}"
else ABL=(x x x x x x x x x unet_clean unet_mild au_clean au_mild); python channel_ablation_fr.py --act frelu --set "${ABL[$i]}"; fi
