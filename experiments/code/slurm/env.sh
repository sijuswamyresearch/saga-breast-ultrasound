#!/bin/bash
# Sourced by every job. Loads modules, activates the environment, and puts ALL caches and temporary output on node-local disk.
source "$CODE_DIR/slurm/config.sh"
# --- environment modules (optional). Batch shells often lack the `module` function, so source its init script first.
if ! type module >/dev/null 2>&1; then
  for f in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /usr/share/Modules/init/bash /usr/share/lmod/lmod/init/bash /opt/modules/init/bash; do
    [ -f "$f" ] && { . "$f"; break; }
  done
fi
if [ -n "${MODULES_TO_LOAD:-}" ]; then
  if type module >/dev/null 2>&1; then module purge; module load $MODULES_TO_LOAD
  else echo "WARNING: 'module' is not available in this shell; continuing with the system tools"; fi
fi
[ -f "$ENV_DIR/bin/activate" ] && source "$ENV_DIR/bin/activate"
export LOCAL_ROOT="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/saga_${USER:-$(id -un)}_${SLURM_JOB_ID:-$$}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$LOCAL_ROOT"/{runs,cache,mpl,triton}
export TRITON_CACHE_DIR="$LOCAL_ROOT/triton" MPLCONFIGDIR="$LOCAL_ROOT/mpl" XDG_CACHE_HOME="$LOCAL_ROOT/cache" TORCH_HOME="$LOCAL_ROOT/cache"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-$CPUS}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-$CPUS}"
sync_dir() { if command -v rsync >/dev/null 2>&1; then rsync -a "$1/" "$2/"; else mkdir -p "$2"; cp -a "$1/." "$2/"; fi; }
