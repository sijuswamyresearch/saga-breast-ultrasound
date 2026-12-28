#!/bin/bash
# Usage:  bash submit_stage.sh <stage>      stage = 1 | 2 | probe | aggregate | status | smoke
#   1  tune learning rates (all methods) -> merge -> train fold 0 (all methods x seeds, + ablations) -> aggregate
#   2  folds 1-4 for the key methods -> aggregate
# Re-running a stage only submits what is still missing (failed/killed tasks are retried).
set -euo pipefail
CODE_DIR="${CODE_DIR:-/dist_home/siju/AFS/code}"; source "$CODE_DIR/slurm/config.sh"
mkdir -p "$PROJ/slurm_logs" "$STUDY/runs"; cd "$PROJ"
GPU=(--partition="$PARTITION" --gres="$GRES" --cpus-per-task="$CPUS" --mem="$MEM_GPU"); CPU=(--cpus-per-task=2 --mem="$MEM_CPU"); [ -n "$CPU_PARTITION" ] && CPU+=(--partition="$CPU_PARTITION")
[ -n "$CONSTRAINT" ] && GPU+=(--constraint="$CONSTRAINT")
STAMP=$(date +%Y%m%d_%H%M%S); ST="${1:?usage: submit_stage.sh <1|2|probe|aggregate|status|smoke>}"
S="$CODE_DIR/slurm"
case "$ST" in
  smoke)     sbatch "${GPU[@]}" --time=00:40:00 "$S/smoke.sbatch"; exit 0;;
  probe)     sbatch "${GPU[@]}" --time=02:00:00 "$S/probe.sbatch"; exit 0;;
  post)      sbatch "${GPU[@]}" --time=04:00:00 "$S/post.sbatch"; exit 0;;
  report)    "$ENV_DIR/bin/python" "$CODE_DIR/report.py" --runs "$STUDY/runs" --results "$STUDY/results" --dataset "$DATASET"; exit 0;;
  aggregate) sbatch "${CPU[@]}" "$S/aggregate.sbatch"; exit 0;;
  status)    python3 "$S/make_tasks.py" --mode status --acts $ACTS_ALL --extra $EXTRA_ALL --folds 0 1 2 3 4 --seeds $SEEDS --dataset "$DATASET" --out "$STUDY"; exit 0;;
  1) FOLDS="0";         ACTS="$ACTS_ALL"; EXTRA="$EXTRA_ALL"; TUNE=1;;
  2) FOLDS="1 2 3 4";   ACTS="$ACTS_KEY"; EXTRA="";           TUNE=0;;
  *) echo "unknown stage $ST"; exit 1;;
esac
DEP=()
if [ "$TUNE" = 1 ]; then
  export TASKS_FILE="$STUDY/tasks_tune_$STAMP.txt"
  python3 "$S/make_tasks.py" --mode tune --acts $ACTS --extra $EXTRA --dataset "$DATASET" --out "$STUDY" > "$TASKS_FILE"
  NT=$(wc -l < "$TASKS_FILE")
  if [ "$NT" -gt 0 ]; then
    jt=$(sbatch --parsable "${GPU[@]}" --time="$TIME_TUNE" --array=1-"$NT"%"$MAX_PARALLEL" "$S/tune.sbatch")
    jm=$(sbatch --parsable "${CPU[@]}" --dependency=afterok:"$jt" "$S/merge_lrs.sbatch")
    DEP=(--dependency=afterok:"$jm"); echo "tuning: array $jt ($NT methods) -> merge $jm"
  else echo "all learning rates already tuned"; fi
fi
export TASKS_FILE="$STUDY/tasks_train_$STAMP.txt"
python3 "$S/make_tasks.py" --mode train --acts $ACTS --extra $EXTRA --folds $FOLDS --seeds $SEEDS --dataset "$DATASET" --out "$STUDY" --incomplete --select_on_val > "$TASKS_FILE"
N=$(wc -l < "$TASKS_FILE"); echo "$N training tasks listed in $TASKS_FILE"
[ "$N" -eq 0 ] && { echo "nothing to train"; exit 0; }
jr=$(sbatch --parsable "${GPU[@]}" --time="$TIME_TRAIN" "${DEP[@]}" --array=1-"$N"%"$MAX_PARALLEL" "$S/train.sbatch")
ja=$(sbatch --parsable "${CPU[@]}" --dependency=afterany:"$jr" "$S/aggregate.sbatch")
echo "train array $jr ($N tasks, max $MAX_PARALLEL parallel) -> aggregate $ja ; logs in $PROJ/slurm_logs ; monitor with: squeue -u ${USER:-$(id -un)}"
