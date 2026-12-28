#!/bin/bash
# Protocol A4 (Attention U-Net).  Sourced by every A4 job.  Everything can be overridden from the environment.
export PROJ="${PROJ:-/dist_home/siju/AFS}"
export CODE_DIR="${CODE_DIR:-$PROJ/code_A4}"
export DATA_ROOT="${DATA_ROOT:-$PROJ/Curated BUSI}"            # note the space: always quote
export STUDY="${STUDY:-$PROJ/study_A4}"                         # reg<R>/runs/busi/<arm>/fold<F>_seed<S>
export ENV_DIR="${ENV_DIR:-$PROJ/env}"
export PARTITION="${PARTITION:-workq}"
export GRES="${GRES:-gpu:rtx6000:1}"                            # same GPU model as the main study (RTX 6000 Ada)
export CPUS="${CPUS:-4}"; export MEM="${MEM:-24G}"
export TIME_TRAIN="${TIME_TRAIN:-04:00:00}"                      # one run + its analyses; measure on the first Stage 1 task and adjust
export MAX_PARALLEL="${MAX_PARALLEL:-4}"                         # simultaneous array tasks (shared cluster: keep small)
export ARMS="${ARMS:-au_relu au_frelu au_saga}"                  # add au_saga_k1 only if A3 Stage 2 supports it (protocol A4, Section 4)
export REGS="${REGS:-0.025 0.0}"; export SEEDS="${SEEDS:-0 1 2}"
export LR="${LR:-0.0003}"; export EPOCHS="${EPOCHS:-100}"       # identical to the main study; no per-arm tuning
export SAGA_BACKEND=eager                                        # Triton probe fails on this cluster (no Python.h); eager = what the main study used
export EVAL_DO="${EVAL_DO:-speckle,interp,sanity,stability,layers,intervene,efficiency,normal}"
