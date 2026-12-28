#!/bin/bash
# A3 Stage 2: saga_k1, test split evaluated once. usage: run_stage2.sh <gpu> <reg> <folds...>
GPU=$1; REG=$2; shift; shift
cd /dist_home/siju/AFS/code_A3
OUT=/dist_home/siju/AFS/study_A3_stage2/reg$REG
mkdir -p "$OUT"
for FOLD in "$@"; do for SEED in 0 1 2; do
  [ -f "$OUT/runs/busi/saga_k1/fold${FOLD}_seed$SEED/per_image.csv" ] && continue
  CUDA_VISIBLE_DEVICES=$GPU ../env/bin/python train.py --data_root "/dist_home/siju/AFS/Curated BUSI" --act saga_k1 --fold $FOLD --seed $SEED --aug_speckle $REG --lr 0.0003 --out_dir "$OUT/runs" > "$OUT/log_saga_k1_f${FOLD}_s$SEED.txt" 2>&1
done; done
echo ALLDONE
