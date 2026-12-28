#!/bin/bash
# A1 Stage 1: validation-only (--no_test). usage: run_stage1.sh <gpu> <acts...>
GPU=$1; shift
cd /dist_home/siju/AFS/code_A1
mkdir -p /dist_home/siju/AFS/study_A1/reg0.0 /dist_home/siju/AFS/study_A1/reg0.025
for ACT in "$@"; do for REG in 0.0 0.025; do for SEED in 0 1 2; do
  OUT=/dist_home/siju/AFS/study_A1/reg$REG
  [ -f "$OUT/runs/busi/$ACT/fold0_seed$SEED/best.pt" ] && continue
  CUDA_VISIBLE_DEVICES=$GPU ../env/bin/python train.py --data_root "/dist_home/siju/AFS/Curated BUSI" --act $ACT --fold 0 --seed $SEED --aug_speckle $REG --lr 0.0003 --no_test --out_dir "$OUT/runs" > "$OUT/log_${ACT}_s$SEED.txt" 2>&1
done; done; done
echo ALLDONE
