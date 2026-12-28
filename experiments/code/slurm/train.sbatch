#!/bin/bash
#SBATCH --job-name=saga_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=slurm_logs/%x_%A_%a.out
# One array task = one (method, fold, seed) cell: training + all analyses. Resources are overridden by submit_stage.sh from config.sh.
set -uo pipefail
CODE_DIR="${CODE_DIR:-/dist_home/siju/AFS/sagaseg/code}"; source "$CODE_DIR/slurm/env.sh"
TASKS="${TASKS_FILE:-$STUDY/tasks_train.txt}"
read -r ACT GL FOLD SEED <<< "$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$TASKS")"
[ -z "${ACT:-}" ] && { echo "no task ${SLURM_ARRAY_TASK_ID} in $TASKS"; exit 1; }
TAG="$ACT"; [ "$GL" != "none" ] && TAG="${ACT}_gl${GL}"
CELL="$DATASET/$TAG/fold${FOLD}_seed${SEED}"
echo "[task $SLURM_ARRAY_TASK_ID] $CELL on $(hostname) | gpu: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1) | local: $LOCAL_ROOT"
mkdir -p "$STUDY/runs/$DATASET/$TAG" "$LOCAL_ROOT/runs/$DATASET/$TAG"
[ -d "$STUDY/runs/$CELL" ] && sync_dir "$STUDY/runs/$CELL" "$LOCAL_ROOT/runs/$CELL"          # resume support
if [ -f "$STUDY/runs/lrs.json" ]; then cp "$STUDY/runs/lrs.json" "$LOCAL_ROOT/runs/lrs.json"; else echo "WARNING: no lrs.json -> default learning rate (untuned)"; fi
KEEP=0
back() {  # copy results back to AFS even when the job fails or is killed (partial runs carry a FAILED marker)
  sync_dir "$LOCAL_ROOT/runs/$CELL" "$STUDY/runs/$CELL" || KEEP=1
  [ -e "$LOCAL_ROOT/runs/$CELL/FAILED" ] || rm -f "$STUDY/runs/$CELL/FAILED"      # a successful retry must clear the old marker on AFS
  mkdir -p "$STUDY/runs/logs" "$STUDY/runs/manifests"
  [ -d "$LOCAL_ROOT/runs/logs" ] && { sync_dir "$LOCAL_ROOT/runs/logs" "$STUDY/runs/logs" || KEEP=1; }
  [ -d "$LOCAL_ROOT/runs/manifests" ] && { sync_dir "$LOCAL_ROOT/runs/manifests" "$STUDY/runs/manifests" || KEEP=1; }
}
cleanup() {  # NEVER delete node-local results if the copy to AFS failed (e.g. expired AFS token): they would be lost
  back
  if [ "$KEEP" = 1 ]; then echo "!!! COPY-BACK TO $STUDY FAILED. Results are kept in $LOCAL_ROOT on $(hostname); copy them manually."; else rm -rf "$LOCAL_ROOT"; fi
}
PYPID=""
# SLURM sends SIGTERM at the time limit: stop python, mark the cell as FAILED (so it is re-submitted), copy back what exists, exit.
trap '[ -n "$PYPID" ] && { kill -TERM "$PYPID" 2>/dev/null; pkill -TERM -P "$PYPID" 2>/dev/null; sleep 8; }; mkdir -p "$LOCAL_ROOT/runs/$CELL"; echo "killed by SIGTERM (time limit or scancel)" > "$LOCAL_ROOT/runs/$CELL/FAILED"; cleanup; exit 143' TERM
cd "$CODE_DIR"
ARGS=(--dataset "$DATASET" --folds "$FOLD" --seeds "$SEED" --epochs "$EPOCHS" --out "$LOCAL_ROOT/runs" --no_aggregate --select_on_val
      --log_name "logs/${TAG}_f${FOLD}_s${SEED}.log" --manifest_name "manifests/${TAG}_f${FOLD}_s${SEED}.csv")
[ "$DATASET" != "synthetic" ] && ARGS+=(--data_root "$DATA_ROOT")
if [ "$GL" = "none" ]; then ARGS+=(--acts "$ACT"); else ARGS+=(--acts --extra "$ACT:$GL"); fi
python run_experiments.py "${ARGS[@]}" --train_args "$TRAIN_ARGS" --eval_args "$EVAL_ARGS" $DRIVER_EXTRA &
PYPID=$!; wait "$PYPID"; rc=$?; PYPID=""
cleanup
echo "[task $SLURM_ARRAY_TASK_ID] finished with exit code $rc"; [ "$KEEP" = 1 ] && exit 99; exit $rc
