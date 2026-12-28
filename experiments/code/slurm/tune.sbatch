#!/bin/bash
#SBATCH --job-name=saga_tune
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x_%A_%a.out
# One array task = learning-rate search for ONE method (fold 0, seed 0, validation images only).
set -uo pipefail
CODE_DIR="${CODE_DIR:-/dist_home/siju/AFS/sagaseg/code}"; source "$CODE_DIR/slurm/env.sh"
TASKS="${TASKS_FILE:-$STUDY/tasks_tune.txt}"
read -r ACT GL <<< "$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$TASKS")"
[ -z "${ACT:-}" ] && { echo "no task ${SLURM_ARRAY_TASK_ID} in $TASKS"; exit 1; }
TAG="$ACT"; [ "$GL" != "none" ] && TAG="${ACT}_gl${GL}"
echo "[tune $SLURM_ARRAY_TASK_ID] $TAG on $(hostname)"
mkdir -p "$STUDY/runs"
back() {
  mkdir -p "$STUDY/runs/lrs" "$STUDY/runs/tune" "$STUDY/runs/logs"
  [ -d "$LOCAL_ROOT/runs/lrs" ] && { sync_dir "$LOCAL_ROOT/runs/lrs" "$STUDY/runs/lrs" || KEEP=1; }
  [ -d "$LOCAL_ROOT/runs/tune" ] && { if command -v rsync >/dev/null 2>&1; then rsync -a --exclude '*.pt' "$LOCAL_ROOT/runs/tune/" "$STUDY/runs/tune/"; else sync_dir "$LOCAL_ROOT/runs/tune" "$STUDY/runs/tune"; fi; }
  [ -d "$LOCAL_ROOT/runs/logs" ] && sync_dir "$LOCAL_ROOT/runs/logs" "$STUDY/runs/logs"
}
PYPID=""
KEEP=0
cleanup() { back; if [ "$KEEP" = 1 ]; then echo "!!! COPY-BACK FAILED: results kept in $LOCAL_ROOT on $(hostname)"; else rm -rf "$LOCAL_ROOT"; fi; }
trap '[ -n "$PYPID" ] && { kill -TERM "$PYPID" 2>/dev/null; pkill -TERM -P "$PYPID" 2>/dev/null; sleep 8; }; cleanup; exit 143' TERM
cd "$CODE_DIR"
ARGS=(--dataset "$DATASET" --tune_only --folds 0 --seeds 0 --out "$LOCAL_ROOT/runs" --no_aggregate --tune_epochs "$TUNE_EPOCHS" --log_name "logs/tune_${TAG}.log")
[ "$DATASET" != "synthetic" ] && ARGS+=(--data_root "$DATA_ROOT")
if [ "$GL" = "none" ]; then ARGS+=(--acts "$ACT"); else ARGS+=(--acts --extra "$ACT:$GL"); fi
python run_experiments.py "${ARGS[@]}" --lrs $LRS --train_args "$TRAIN_ARGS" $DRIVER_EXTRA &
PYPID=$!; wait "$PYPID"; rc=$?; PYPID=""
cleanup; echo "[tune] exit $rc"; [ "$KEEP" = 1 ] && exit 99; exit $rc
