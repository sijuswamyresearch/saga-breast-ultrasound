#!/bin/bash
# Usage: bash submit_BRA.sh gates | g5 | g5check | stage2 | status      (run on the login node)
#   gates    G1 to G4 (data, split, overlap with BUSI, pipeline and regression tests)
#   g5       two fault/timing runs: au_relu and saga, fold 0, seed 0, clean regime, validation only.  Time of each run is in its log.
#   g5check  validation lesion Dice of the two G5 runs (must be >= 0.30)
#   stage2   240 test runs.  Refuses to start unless $STUDY/GATES_SIGNED_OFF exists (create it only after the result addendum for G1 to G5 is written
#            and TIME_TRAIN has been set from the G5 timing).
# Re-running a stage submits only runs whose metrics.json (and, for Stage 2, analysis) is missing.
set -euo pipefail
CODE_DIR="${CODE_DIR:-/dist_home/siju/AFS/code_BRA}"; source "$CODE_DIR/slurm_BRA/config_BRA.sh"
mkdir -p "$PROJ/slurm_logs_BRA" "$STUDY"; cd "$PROJ"
GPU=(--partition="$PARTITION" --gres="$GRES" --cpus-per-task="$CPUS" --mem="$MEM"); S="$CODE_DIR/slurm_BRA"; ST="${1:?usage: submit_BRA.sh gates|g5|g5check|stage2|status}"
done_run() { local d="$STUDY/reg$1/runs/busi/$2/fold$3_seed$4"; [ -f "$d/metrics.json" ] && [ ! -e "$d/FAILED" ] && [ -f "$d/per_image.csv" ] && [ -f "$d/analysis/_done.json" ]; }
case "$ST" in
  gates)   sbatch "${GPU[@]}" --time=00:40:00 "$S/check_BRA.sbatch" gates; exit 0;;
  g5check) sbatch "${GPU[@]}" --time=00:30:00 "$S/check_BRA.sbatch" g5; exit 0;;
  status)  for reg in $REGS; do for arm in $ARMS; do n1=$(ls -d "$STUDY"/reg$reg/runs/busi/$arm/fold*_seed*/metrics.json 2>/dev/null | wc -l); n2=$(ls -d "$STUDY"/reg$reg/runs/busi/$arm/fold*_seed*/analysis/_done.json 2>/dev/null | wc -l); echo "reg $reg $arm: trained $n1, analysed $n2"; done; done; squeue -u "${USER:-$(id -un)}" -o "%i %j %T %M %R" | head -20; exit 0;;
  g5)      TF="$STUDY/tasks_g5.txt"; printf 'g5 au_relu 0.0 0 0\ng5 saga 0.0 0 0\n' > "$TF"; N=2; MAXP=2; TL=06:00:00;;
  stage2)  [ -f "$STUDY/GATES_SIGNED_OFF" ] || { echo "Gates not signed off: write the G1 to G5 result addendum, set TIME_TRAIN, then  touch $STUDY/GATES_SIGNED_OFF"; exit 1; }
           TF="$STUDY/tasks_stage2_$(date +%Y%m%d_%H%M%S).txt"; : > "$TF"
           for reg in $REGS; do for arm in $ARMS; do for fold in 0 1 2 3 4; do for seed in $SEEDS; do done_run "$reg" "$arm" "$fold" "$seed" || echo "2 $arm $reg $fold $seed" >> "$TF"; done; done; done; done
           N=$(wc -l < "$TF"); MAXP="$MAX_PARALLEL"; TL="$TIME_TRAIN";;
  *) echo "unknown stage $ST"; exit 1;;
esac
echo "$N runs listed in $TF"; [ "$N" -eq 0 ] && { echo "nothing to run"; exit 0; }
export TASKS_FILE="$TF"
jr=$(sbatch --parsable "${GPU[@]}" --time="$TL" --array=1-"$N"%"$MAXP" --export=ALL "$S/train_BRA.sbatch")
echo "submitted array $jr ($N runs, max $MAXP parallel, time limit $TL). logs: $PROJ/slurm_logs_BRA ; monitor: bash $S/submit_BRA.sh status"
