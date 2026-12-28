#!/bin/bash
# Usage: bash submit_AB.sh gates | run | status      (run on the login node)
#   gates  G1 to G5 (A4.10.4). Writes $STUDY/gates_AB_result.json and $STUDY/AB_config.json.
#   run    60 runs, refuses to start unless $STUDY/GATES_SIGNED_OFF exists (create it only after the gate result is written in the protocol).
set -euo pipefail
CODE_DIR="${CODE_DIR:-/dist_home/siju/AFS/code_AB}"; source "$CODE_DIR/slurm_AB/config_AB.sh"
mkdir -p "$PROJ/slurm_logs_AB" "$STUDY"; cd "$PROJ"; S="$CODE_DIR/slurm_AB"; ST="${1:?usage: submit_AB.sh gates|run|status}"
GPU=(--partition="$PARTITION" --gres="$GRES" --cpus-per-task="$CPUS" --mem="$MEM")
case "$ST" in
  gates)  sbatch "${GPU[@]}" --time=01:00:00 "$S/check_AB.sbatch"; exit 0;;
  status) for s in $SETS_AB; do echo "$s: $(ls "$STUDY"/$s/fold*_seed*/done.json 2>/dev/null | wc -l) of 15 runs done"; done; squeue -u "${USER:-$(id -un)}" -o "%i %j %T %M %R" | head -20; exit 0;;
  run)    [ -f "$STUDY/GATES_SIGNED_OFF" ] || { echo "Gates not signed off: write the gate result in the protocol, then touch $STUDY/GATES_SIGNED_OFF"; exit 1; }
          jr=$(sbatch --parsable "${GPU[@]}" --time="$TIME_RUN" --array=0-59%"$MAX_PARALLEL" --export=ALL "$S/run_AB.sbatch"); echo "submitted array $jr (60 runs, max $MAX_PARALLEL parallel). logs: $PROJ/slurm_logs_AB"; exit 0;;
  *) echo "unknown $ST"; exit 1;;
esac
