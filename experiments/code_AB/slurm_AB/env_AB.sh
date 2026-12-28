#!/bin/bash
source "${CODE_DIR:-/dist_home/siju/AFS/code_AB}/slurm_AB/config_AB.sh"
[ -f "$ENV_DIR/bin/activate" ] && source "$ENV_DIR/bin/activate"
export LOCAL_ROOT="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/ab_${USER:-$(id -un)}_${SLURM_JOB_ID:-$$}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$LOCAL_ROOT"/{cache,mpl,triton}
export TRITON_CACHE_DIR="$LOCAL_ROOT/triton" MPLCONFIGDIR="$LOCAL_ROOT/mpl" XDG_CACHE_HOME="$LOCAL_ROOT/cache" TORCH_HOME="$LOCAL_ROOT/cache"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-$CPUS}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-$CPUS}"
