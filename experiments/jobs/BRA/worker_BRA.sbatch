#!/bin/bash
#SBATCH --job-name=bra_worker
#SBATCH --output=/dist_home/siju/AFS/slurm_logs_BRA/%x_%j.out
# A4.9.15.  One worker holds one GPU and runs Stage 2 tasks one after another until none is left or the deadline is near.
# Usage: sbatch [--time=3-00:00:00] worker_BRA.sbatch TASKS_FILE        (two workers = two GPUs).  Same train.py / evaluate.py commands as train_BRA.sbatch.
# Tasks are claimed with an atomic lock folder, so two workers never run the same task.  A lock whose owner job is gone is removed at worker start.
# Set DRYRUN=1 (with STUDY pointing to a scratch folder) to test the claiming logic without training.
set -uo pipefail
source "${CODE_DIR:-/dist_home/siju/AFS/code_BRA}/slurm_BRA/env_BRA.sh"
TASKS_FILE="${1:?usage: worker_BRA.sbatch TASKS_FILE}"; LOCKS="$STUDY/locks_stage2"; mkdir -p "$LOCKS"
WORK_BASE="$LOCAL_ROOT"; JID="${SLURM_JOB_ID:-dry$$}"
DEADLINE="${DEADLINE_SEC:-$((3*86400 - 90*60))}"      # stop claiming new tasks 90 minutes before a 3-day limit
MAXRUN="${MAXRUN_SEC:-10800}"                          # same 3 h guard per training or evaluation command as TIME_TRAIN
DRYRUN="${DRYRUN:-0}"
echo "[$JID] worker start $(date +%FT%T) on $(hostname) | $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1) | tasks $TASKS_FILE | deadline ${DEADLINE}s"
for l in "$LOCKS"/*; do
  [ -d "$l" ] || continue
  o=$(cat "$l/owner" 2>/dev/null || true)
  if [ -z "$o" ]; then find "$l" -maxdepth 0 -mmin +1 -exec rm -rf {} + 2>/dev/null && echo "removed ownerless old lock $l"; continue; fi
  if [ -z "$(squeue -h -j "$o" 2>/dev/null)" ]; then rm -rf "$l"; echo "removed stale lock $l (owner $o)"; fi
done
done_run() { [ -f "$1/metrics.json" ] && [ ! -e "$1/FAILED" ] && [ -f "$1/per_image.csv" ] && [ -f "$1/analysis/_done.json" ]; }
run_task() {
  local STAGE=$1 ARM=$2 REG=$3 FOLD=$4 SEED=$5
  local CELL="busi/$ARM/fold${FOLD}_seed${SEED}" DEST="$STUDY/reg$REG/runs" rc=0 DO
  export LOCAL_ROOT="$WORK_BASE/t_${ARM}_${REG}_${FOLD}_${SEED}"; rm -rf "$LOCAL_ROOT"; mkdir -p "$LOCAL_ROOT/runs" "$DEST/busi/$ARM"
  echo "[$JID] task stage $STAGE $CELL reg $REG start $(date +%FT%T)"
  if [ "$DRYRUN" = 1 ]; then echo "[dry] would run $CELL"; rm -rf "$LOCAL_ROOT"; return 0; fi
  local T0=$SECONDS
  ( cd "$CODE_DIR" && timeout "$MAXRUN" python train.py --data_root "$DATA_ROOT" --fold_file "$FOLD_FILE" --act "$ARM" --fold "$FOLD" --seed "$SEED" --aug_speckle "$REG" --lr "$LR" --epochs "$EPOCHS" --out_dir "$LOCAL_ROOT/runs" </dev/null ); rc=$?
  echo "[$JID] $CELL training seconds: $((SECONDS-T0)) rc $rc"
  if [ "$rc" = 0 ]; then
    case "$ARM" in saga|au_saga) DO="$EVAL_SAGA";; *) DO="$EVAL_ALL";; esac
    local T1=$SECONDS
    ( cd "$CODE_DIR" && timeout "$MAXRUN" python evaluate.py --run_dir "$LOCAL_ROOT/runs/$CELL" --split test --do "$DO" </dev/null ); rc=$?
    echo "[$JID] $CELL evaluation seconds: $((SECONDS-T1)) rc $rc"
  fi
  [ "$rc" != 0 ] && { mkdir -p "$LOCAL_ROOT/runs/$CELL"; echo "run failed with exit code $rc (worker $JID)" > "$LOCAL_ROOT/runs/$CELL/FAILED"; }
  if sync_dir "$LOCAL_ROOT/runs/$CELL" "$DEST/$CELL"; then rm -rf "$LOCAL_ROOT"; else echo "!!! COPY-BACK FAILED for $CELL, results kept in $LOCAL_ROOT on $(hostname)"; fi
  echo "[$JID] task done $CELL rc $rc at $(date +%FT%T), worker seconds $SECONDS"
}
n=0
while read -r STAGE ARM REG FOLD SEED; do
  [ -z "${ARM:-}" ] && continue
  if [ "$SECONDS" -gt "$DEADLINE" ]; then echo "[$JID] deadline reached, no new tasks"; break; fi
  d="$STUDY/reg$REG/runs/busi/$ARM/fold${FOLD}_seed${SEED}"
  done_run "$d" && continue
  lock="$LOCKS/${REG}_${ARM}_${FOLD}_${SEED}"
  mkdir "$lock" 2>/dev/null || continue
  echo "$JID" > "$lock/owner"; rm -f "$d/FAILED"
  run_task "$STAGE" "$ARM" "$REG" "$FOLD" "$SEED"; n=$((n+1))
done < "$TASKS_FILE"
echo "[$JID] worker finished after $n tasks at $(date +%FT%T)"
