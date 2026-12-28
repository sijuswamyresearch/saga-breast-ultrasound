#!/bin/bash
#SBATCH --job-name=ab_run
#SBATCH --output=/dist_home/siju/AFS/slurm_logs_AB/%x_%A_%a.out
# array task t (0 to 59): set = SETS_AB[t / 15], run index = t % 15.   usage: sbatch --array=0-59%2 run_AB.sbatch
set -uo pipefail
source "${CODE_DIR:-/dist_home/siju/AFS/code_AB}/slurm_AB/env_AB.sh"; cd "$CODE_DIR"
T="${SLURM_ARRAY_TASK_ID:?array task id needed}"; read -r -a SS <<< "$SETS_AB"; SET="${SS[$((T / 15))]}"; IDX=$((T % 15))
LIM=$(python -c "import json,os;print(json.load(open(os.environ[\"STUDY\"]+\"/AB_config.json\"))[\"loc_limit\"])")
echo "task $T set $SET run_index $IDX loc_limit $LIM"
python slurm_AB/run_AB.py --set "$SET" --run_index "$IDX" --loc_limit "$LIM" --out "$STUDY"
