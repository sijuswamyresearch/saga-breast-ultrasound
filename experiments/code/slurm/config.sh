#!/bin/bash
# ============================ EDIT ONCE (every value can also be overridden from the environment) ============================
export PROJ="${PROJ:-/dist_home/siju/AFS/}"
export CODE_DIR="${CODE_DIR:-$PROJ/code}"
export DATA_ROOT="${DATA_ROOT:-/dist_home/siju/AFS/Curated BUSI}"       # contains images/ and masks/  (note the space: always quote)
export STUDY="${STUDY:-$PROJ/study}"        # final outputs on AFS: $STUDY/runs and $STUDY/results
export ENV_DIR="${ENV_DIR:-$PROJ/env}"    # python virtual environment
export DATASET="${DATASET:-busi}"   # 'busi' (real data) or 'synthetic' (smoke tests only)

# ---- SLURM resources: CHECK with `sinfo`, `scontrol show partition`, `sinfo -o "%P %G %l"` ----
export PARTITION="${PARTITION:-workq}"
export GRES="${GRES:-gpu:1}"                    # some sites use gpu:a100:1 or --gpus=1
export CPU_PARTITION="${CPU_PARTITION:-}"       # partition for CPU-only jobs (merge/aggregate); empty = cluster default
export CONSTRAINT="${CONSTRAINT:-}"             # e.g. a GPU model; use ONE GPU type for the whole study (results differ slightly across GPU types)
export CPUS="${CPUS:-4}"; export MEM_GPU="${MEM_GPU:-24G}"; export MEM_CPU="${MEM_CPU:-16G}"
export TIME_TRAIN="${TIME_TRAIN:-06:00:00}"     # one run + its analyses; measure on the first task and adjust
export TIME_TUNE="${TIME_TUNE:-04:00:00}"       # 3 learning rates x 40 epochs for one method
export MAX_PARALLEL="${MAX_PARALLEL:-6}"        # simultaneous array tasks (be considerate: fair-share)

# ---- study definition (see ANALYSIS_PLAN.md) ----
export ACTS_ALL="${ACTS_ALL:-relu silu gelu mish prelu frelu relu_se saga}"
export ACTS_KEY="${ACTS_KEY:-relu frelu saga}"
export EXTRA_ALL="${EXTRA_ALL:-saga:mask saga:image}"                   # ablations (stage 1 only); set empty to skip
export SEEDS="${SEEDS:-0 1 2}"
export EPOCHS="${EPOCHS:-100}"; export TUNE_EPOCHS="${TUNE_EPOCHS:-40}"; export LRS="${LRS:-0.0001 0.0003 0.001}"
export TRAIN_ARGS="${TRAIN_ARGS:---aug_speckle 0.0}"                    # primary protocol; keep identical for every method
export EVAL_ARGS="${EVAL_ARGS:-}"
export DRIVER_EXTRA="${DRIVER_EXTRA:-}"                                  # smoke tests: "--base 8 --size 64 --n_synth 150"

# ---- software environment ----
export MODULES_TO_LOAD="${MODULES_TO_LOAD:-}"    # e.g. "python/3.12 gcc"; leave EMPTY if the venv and the system gcc already work (a CUDA module is not needed: the PyTorch wheel bundles the CUDA runtime)
export SAGA_BACKEND="${SAGA_BACKEND:-auto}"      # auto = Triton fused kernel if it compiles, otherwise plain PyTorch; triton = strict; eager = never use Triton. Use ONE value for the whole study.
