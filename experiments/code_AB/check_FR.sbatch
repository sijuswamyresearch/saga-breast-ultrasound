#!/bin/bash
#SBATCH --job-name=fr_gate
#SBATCH --output=/dist_home/siju/AFS/slurm_logs_A4/%x_%j.out
set -uo pipefail
export SAGA_BACKEND=eager
source /dist_home/siju/AFS/env/bin/activate
cd /dist_home/siju/AFS/code_GF
python check_FR.py
# G1b: SAGA channel ablation on the first checkpoint per set must match A4.5 exactly; G3 and the FReLU trial: 3 images, FReLU, empty-ablation check
for s in unet_clean unet_mild au_clean au_mild; do
  python channel_ablation_fr.py --act saga --set $s --only_first 1 --out /dist_home/siju/AFS/study_GF/frelu_gates/abl_saga
  python channel_ablation_fr.py --act frelu --set $s --only_first 1 --n_img 3 --out /dist_home/siju/AFS/study_GF/frelu_gates/abl_frelu
done
