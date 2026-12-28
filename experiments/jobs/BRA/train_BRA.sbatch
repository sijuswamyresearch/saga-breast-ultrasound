#!/bin/bash
#SBATCH --job-name=bra_train
#SBATCH --output=/dist_home/siju/AFS/slurm_logs_BRA/%x_%A_%a.out
# One array task = one run (stage, arm, regime, fold, seed).  Stage g5 = fault/timing run (validation only, --no_test, output under $STUDY/G5).
# Stage 2 = training, test evaluation and the analyses of A4.9.7.  Resources and array size are set by submit_BRA.sh.
set -uo pipefail
source "${CODE_DIR:-/dist_home/siju/AFS/code_BRA}/slurm_BRA/env_BRA.sh"
read -r STAGE ARM REG FOLD SEED <<< "$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$TASKS_FILE")"
[ -z "${ARM:-}" ] && { echo "no task ${SLURM_ARRAY_TASK_ID} in $TASKS_FILE"; exit 1; }
CELL="busi/$ARM/fold${FOLD}_seed${SEED}"
if [ "$STAGE" = g5 ]; then DEST="$STUDY/G5/reg$REG/runs"; else DEST="$STUDY/reg$REG/runs"; fi
echo "[task $SLURM_ARRAY_TASK_ID] stage $STAGE $CELL reg $REG on $(hostname) | $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) | local $LOCAL_ROOT | start $(date +%FT%T)"
mkdir -p "$DEST/busi/$ARM"
KEEP=0
back() { sync_dir "$LOCAL_ROOT/runs/$CELL" "$DEST/$CELL" || KEEP=1; }
cleanup() { back; if [ "$KEEP" = 1 ]; then echo "!!! COPY-BACK FAILED, results kept in $LOCAL_ROOT on $(hostname)"; else rm -rf "$LOCAL_ROOT"; fi; }
PYPID=""
trap '[ -n "$PYPID" ] && { kill -TERM "$PYPID" 2>/dev/null; sleep 5; }; mkdir -p "$LOCAL_ROOT/runs/$CELL"; echo "killed (time limit or scancel)" > "$LOCAL_ROOT/runs/$CELL/FAILED"; cleanup; exit 143' TERM
cd "$CODE_DIR"
NT=(); [ "$STAGE" = g5 ] && NT=(--no_test)
SECONDS=0
python train.py --data_root "$DATA_ROOT" --fold_file "$FOLD_FILE" --act "$ARM" --fold "$FOLD" --seed "$SEED" --aug_speckle "$REG" --lr "$LR" --epochs "$EPOCHS" "${NT[@]}" --out_dir "$LOCAL_ROOT/runs" &
PYPID=$!; wait "$PYPID"; rc=$?; PYPID=""
echo "[task $SLURM_ARRAY_TASK_ID] training seconds: $SECONDS"
if [ "$rc" = 0 ] && { [ "$STAGE" = 2 ] || [ "$STAGE" = g5 ]; }; then
  case "$ARM" in saga|au_saga) DO="$EVAL_SAGA";; *) DO="$EVAL_ALL";; esac
  SPLIT=test; [ "$STAGE" = g5 ] && SPLIT=val       # G5: evaluation on VALIDATION images only, to time the analyses (A4.9.10.7)
  S2=$SECONDS
  python evaluate.py --run_dir "$LOCAL_ROOT/runs/$CELL" --split "$SPLIT" --do "$DO" &
  PYPID=$!; wait "$PYPID"; rc=$?; PYPID=""
  echo "[task $SLURM_ARRAY_TASK_ID] evaluation seconds: $((SECONDS-S2))"
fi
[ "$rc" != 0 ] && echo "run failed with exit code $rc" > "$LOCAL_ROOT/runs/$CELL/FAILED"
cleanup; echo "[task $SLURM_ARRAY_TASK_ID] finished, exit $rc, total seconds $SECONDS"; [ "$KEEP" = 1 ] && exit 99; exit $rc
