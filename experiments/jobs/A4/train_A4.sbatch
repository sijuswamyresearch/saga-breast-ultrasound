#!/bin/bash
#SBATCH --job-name=a4_train
#SBATCH --output=/dist_home/siju/AFS/slurm_logs_A4/%x_%A_%a.out
# One array task = one run (stage, arm, regime, fold, seed): training, then (Stage 2 only) the test evaluation and all analyses.
# Stage 1 uses --no_test, so no test image is read.  Resources and array size are set by submit_A4.sh.
set -uo pipefail
source "${CODE_DIR:-/dist_home/siju/AFS/code_A4}/slurm_A4/env_A4.sh"
read -r STAGE ARM REG FOLD SEED <<< "$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$TASKS_FILE")"
[ -z "${ARM:-}" ] && { echo "no task ${SLURM_ARRAY_TASK_ID} in $TASKS_FILE"; exit 1; }
CELL="busi/$ARM/fold${FOLD}_seed${SEED}"; DEST="$STUDY/reg$REG/runs"
echo "[task $SLURM_ARRAY_TASK_ID] stage $STAGE $CELL reg $REG on $(hostname) | $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) | local $LOCAL_ROOT"
mkdir -p "$DEST/busi/$ARM"
KEEP=0
back() { sync_dir "$LOCAL_ROOT/runs/$CELL" "$DEST/$CELL" || KEEP=1; }
cleanup() { back; if [ "$KEEP" = 1 ]; then echo "!!! COPY-BACK FAILED, results kept in $LOCAL_ROOT on $(hostname)"; else rm -rf "$LOCAL_ROOT"; fi; }
PYPID=""
trap '[ -n "$PYPID" ] && { kill -TERM "$PYPID" 2>/dev/null; sleep 5; }; mkdir -p "$LOCAL_ROOT/runs/$CELL"; echo "killed (time limit or scancel)" > "$LOCAL_ROOT/runs/$CELL/FAILED"; cleanup; exit 143' TERM
cd "$CODE_DIR"
NT=(); [ "$STAGE" = 1 ] && NT=(--no_test)
python train.py --data_root "$DATA_ROOT" --act "$ARM" --fold "$FOLD" --seed "$SEED" --aug_speckle "$REG" --lr "$LR" --epochs "$EPOCHS" "${NT[@]}" --out_dir "$LOCAL_ROOT/runs" &
PYPID=$!; wait "$PYPID"; rc=$?; PYPID=""
if [ "$rc" = 0 ] && [ "$STAGE" = 2 ]; then
  python evaluate.py --run_dir "$LOCAL_ROOT/runs/$CELL" --do "$EVAL_DO" &
  PYPID=$!; wait "$PYPID"; rc=$?; PYPID=""
fi
[ "$rc" != 0 ] && echo "run failed with exit code $rc" > "$LOCAL_ROOT/runs/$CELL/FAILED"
cleanup; echo "[task $SLURM_ARRAY_TASK_ID] finished, exit $rc"; [ "$KEEP" = 1 ] && exit 99; exit $rc
