#!/bin/bash
# Protocol A4.9 / A4.9.10 (BUS-BRA).  Sourced by every BRA job.  Everything can be overridden from the environment.
export PROJ="${PROJ:-/dist_home/siju/AFS}"
export CODE_DIR="${CODE_DIR:-$PROJ/code_BRA}"
export DATA_ROOT="${DATA_ROOT:-$PROJ/BUS-BRA}"
export FOLD_FILE="${FOLD_FILE:-$DATA_ROOT/folds.csv}"            # official K5P test folds + patient groups (A4.9.10.3)
export STUDY="${STUDY:-$PROJ/study_BRA}"                         # reg<R>/runs/busi/<arm>/fold<F>_seed<S>   ("busi" = the loader layout name, unchanged)
export ENV_DIR="${ENV_DIR:-$PROJ/env}"
export PARTITION="${PARTITION:-workq}"
export GRES="${GRES:-gpu:rtx6000:1}"                            # RTX 6000 Ada, as in every segmentation study
export CPUS="${CPUS:-4}"; export MEM="${MEM:-24G}"
export TIME_TRAIN="${TIME_TRAIN:-03:00:00}"                      # set in A4.9.14 from the G5 timing (longest estimate about 49 min)
export MAX_PARALLEL="${MAX_PARALLEL:-2}"                         # two RTX 6000 GPUs on the master node
export ARMS="${ARMS:-relu frelu saga saga_k1 au_relu au_frelu au_saga au_saga_k1}"
export REGS="${REGS:-0.025 0.0}"; export SEEDS="${SEEDS:-0 1 2}"
export LR="${LR:-0.0003}"; export EPOCHS="${EPOCHS:-100}"       # identical to the BUSI studies; no per-arm tuning
export SAGA_BACKEND=eager
export EVAL_ALL="${EVAL_ALL:-speckle}"                           # every arm (A4.9.7)
export EVAL_SAGA="${EVAL_SAGA:-speckle,interp,sanity}"           # saga and au_saga only (GEA maps, controls, randomization)
