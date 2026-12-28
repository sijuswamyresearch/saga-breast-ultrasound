#!/bin/bash
# Usage: bash submit_A4.sh gates | stage1 | check1 | stage2 | status      (run on the login node)
#   gates   Stage 0: architecture gates G1, G3, G4 on one GPU (minutes)
#   stage1  Stage 1: validation-only runs, fold 0, arms x regimes x seeds (18 runs with 3 arms). No test image is read.
#   check1  Stage 1 scoring: G2, G5, G6 and validation Dice  -> study_A4/stage1_gates.json
#   stage2  Stage 2: test runs, all folds.  Refuses to start unless  $STUDY/STAGE1_SIGNED_OFF  exists (create it only after sub-addendum A4.1 is written).
# Re-running a stage submits only runs whose metrics.json (and, for Stage 2, analysis) is missing.
set -euo pipefail
CODE_DIR="${CODE_DIR:-/dist_home/siju/AFS/code_A4}"; source "$CODE_DIR/slurm_A4/config_A4.sh"
mkdir -p "$PROJ/slurm_logs_A4" "$STUDY"; cd "$PROJ"
GPU=(--partition="$PARTITION" --gres="$GRES" --cpus-per-task="$CPUS" --mem="$MEM"); S="$CODE_DIR/slurm_A4"; ST="${1:?usage: submit_A4.sh gates|stage1|check1|stage2|status}"
done_run() { local d="$STUDY/reg$1/runs/busi/$2/fold$3_seed$4"; [ -f "$d/metrics.json" ] && [ ! -e "$d/FAILED" ] && { [ "$5" = 1 ] || [ -f "$d/analysis/_done.json" ]; }; }
mktasks() {  # stage folds...
  local stage=$1; shift; local f="$STUDY/tasks_stage${stage}_$(date +%Y%m%d_%H%M%S).txt"; : > "$f"
  for reg in $REGS; do for arm in $ARMS; do for fold in "$@"; do for seed in $SEEDS; do
    done_run "$reg" "$arm" "$fold" "$seed" "$stage" || echo "$stage $arm $reg $fold $seed" >> "$f"
  done; done; done; done; echo "$f"
}
case "$ST" in
  gates)  sbatch "${GPU[@]}" --time=00:30:00 "$S/check_A4.sbatch" gates; exit 0;;
  check1) sbatch "${GPU[@]}" --time=01:00:00 "$S/check_A4.sbatch" stage1; exit 0;;
  status) for reg in $REGS; do for arm in $ARMS; do n1=$(ls -d "$STUDY"/reg$reg/runs/busi/$arm/fold*_seed*/metrics.json 2>/dev/null | wc -l); n2=$(ls -d "$STUDY"/reg$reg/runs/busi/$arm/fold*_seed*/analysis/_done.json 2>/dev/null | wc -l); echo "reg $reg $arm: trained $n1, analysed $n2"; done; done; squeue -u "${USER:-$(id -un)}" -o "%i %j %T %M %R" | head -20; exit 0;;
  stage1) TF=$(mktasks 1 0);;
  stage2) [ -f "$STUDY/STAGE1_SIGNED_OFF" ] || { echo "Stage 1 not signed off: write sub-addendum A4.1 to protocol A4, then  touch $STUDY/STAGE1_SIGNED_OFF"; exit 1; }
          TF=$(mktasks 2 0 1 2 3 4);;
  *) echo "unknown stage $ST"; exit 1;;
esac
N=$(wc -l < "$TF"); echo "$N runs listed in $TF"; [ "$N" -eq 0 ] && { echo "nothing to run"; exit 0; }
export TASKS_FILE="$TF"
jr=$(sbatch --parsable "${GPU[@]}" --time="$TIME_TRAIN" --array=1-"$N"%"$MAX_PARALLEL" --export=ALL "$S/train_A4.sbatch")
echo "submitted array $jr ($N runs, max $MAX_PARALLEL parallel). logs: $PROJ/slurm_logs_A4 ; monitor: bash $S/submit_A4.sh status"
