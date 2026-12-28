#!/bin/bash
source "${CODE_DIR:-/dist_home/siju/AFS/code_BRA}/slurm_BRA/config_BRA.sh"
[ -f "$ENV_DIR/bin/activate" ] && source "$ENV_DIR/bin/activate"
export LOCAL_ROOT="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/bra_${USER:-$(id -un)}_${SLURM_JOB_ID:-$$}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$LOCAL_ROOT"/{runs,cache,mpl,triton}
export TRITON_CACHE_DIR="$LOCAL_ROOT/triton" MPLCONFIGDIR="$LOCAL_ROOT/mpl" XDG_CACHE_HOME="$LOCAL_ROOT/cache" TORCH_HOME="$LOCAL_ROOT/cache"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-$CPUS}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-$CPUS}"
sync_dir() { if command -v rsync >/dev/null 2>&1; then rsync -a "$1/" "$2/"; else mkdir -p "$2"; cp -a "$1/." "$2/"; fi; }
