#!/bin/bash
# Protocol A4.10 (gradient-free baseline). Sourced by every AB job. Everything can be overridden from the environment.
export PROJ="${PROJ:-/dist_home/siju/AFS}"
export CODE_DIR="${CODE_DIR:-$PROJ/code_AB}"
export STUDY="${STUDY:-$PROJ/study_AB}"                         # <set>/fold<F>_seed<S>/ , results/
export ENV_DIR="${ENV_DIR:-$PROJ/env}"
export PARTITION="${PARTITION:-workq}"
export GRES="${GRES:-gpu:rtx6000:1}"                            # RTX 6000 Ada, as in every segmentation study
export CPUS="${CPUS:-4}"; export MEM="${MEM:-24G}"
export SAGA_BACKEND=eager
export TIME_RUN="${TIME_RUN:-04:00:00}"                         # set from the G5 timing before the run
export MAX_PARALLEL="${MAX_PARALLEL:-2}"
export SETS_AB="unet_clean unet_mild au_clean au_mild"
