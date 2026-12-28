# Running the study on the university SLURM server

Layout assumed (edit `slurm/config.sh` if different):
```
/dist_home/siju/AFS/Curated BUSI/          data  (contains images/ and masks/; NOTE the space: always quote)
/dist_home/siju/AFS/sagaseg/code/          this code  (train.py, run_experiments.py, ..., slurm/)
/dist_home/siju/AFS/sagaseg/env/           python virtual environment (created by env_setup.sh)
/dist_home/siju/AFS/sagaseg/study/runs     finished runs        /study/results   tables and figures
/dist_home/siju/AFS/sagaseg/slurm_logs/    job logs
```

## 1. What had to change (and what did not)
**No change to the scientific code or to any path handling.** The Python is path-agnostic and already handles a data folder with a space.
Four things differ from a notebook and are handled by the new `slurm/` folder and a few driver flags:

| issue | solution |
|---|---|
| The driver ran every run one after another | one **array task = one run** (method, fold, seed), so many runs go in parallel (`MAX_PARALLEL`) |
| Parallel tasks would overwrite shared files (`lrs.json`, `manifest.csv`, `study.log`, aggregation) | per-task logs/manifests (`--log_name`, `--manifest_name`), per-method LR files merged by one job (`--tune_only`, `--merge_lrs`), aggregation in a separate job (`--no_aggregate`) |
| AFS is slow for many small writes, tokens can expire, and it keeps caches badly | each task trains in **node-local scratch** (`$SLURM_TMPDIR`/`$TMPDIR`), then copies the finished run to AFS; Triton/matplotlib/torch caches are local; local results are **never deleted if the copy fails** (exit code 99) |
| Jobs get killed at the time limit | SIGTERM handler: stops python, writes a `FAILED` marker, copies what exists, exits 143; re-submission retries only missing/failed runs |
Also new: every run's `config.json` records host, GPU name, SLURM job id, torch/CUDA/saga versions (`env`), and the driver exits non-zero if a run failed.

## 2. Pre-flight checklist (ask the administrator or run these on the login node)
| question | how to find out | where it goes |
|---|---|---|
| GPU partition name, GPU request syntax | `sinfo -o "%P %G %l %D"`; ask for an example GPU job script | `PARTITION`, `GRES` in `config.sh` |
| GPU model(s); can I pin one model? | `sinfo -o "%P %G"`, `scontrol show node <n>` | `CONSTRAINT` (use ONE GPU type for the whole study) |
| NVIDIA driver / max CUDA version | `nvidia-smi` on a GPU node (`srun --partition=<p> --gres=gpu:1 --pty nvidia-smi`) | choose `TORCH_INDEX` (e.g. `.../whl/cu124`) in step 4 |
| Python module / C compiler (Triton needs `gcc`) | `module avail python gcc cuda` | uncomment `module load` lines in `env.sh` and `env_setup.sh` |
| Internet or package mirror on the login node? | `pip download six` | needed once for `env_setup.sh` (otherwise ask for offline wheels) |
| Do batch jobs keep an AFS token? Token lifetime? | `tokens` (shows expiry); ask whether jobs must use `aklog`/`k5start` | if jobs cannot write to AFS, set `STUDY` to a shared scratch/NFS path |
| AFS quota | `fs listquota /dist_home/siju/AFS` | ~35 MB checkpoint per run, about 2-5 GB for 66 runs plus results |
| Max wall time, array size, per-user job limit | `scontrol show partition <p>`, `scontrol show config \| grep -i MaxArraySize` | `TIME_TRAIN`, `MAX_PARALLEL` |
| Node-local scratch? | `echo $SLURM_TMPDIR $TMPDIR` inside a job | otherwise `/tmp` is used |

## 3. One-time setup
```bash
cd /dist_home/siju/AFS/sagaseg && unzip ~/sagaseg.zip && mv sagaseg code        # so that code/train.py and code/slurm/ exist
nano code/slurm/config.sh        # partition, GRES, time limits, paths (everything else can stay)
nano code/slurm/env.sh           # uncomment/adjust the `module load` line
TORCH_INDEX=https://download.pytorch.org/whl/cu124 bash code/slurm/env_setup.sh      # match your driver; omit for the default wheel
bash code/slurm/submit_stage.sh smoke        # 3-epoch synthetic end-to-end test on a GPU node; read slurm_logs/saga_smoke_*.out
```
The smoke job must print `cuda available: True` and finish; results are in `/dist_home/siju/AFS/sagaseg/smoke/`. Then do **one short real run**
before the study (check the `[data]` lines, the duplicate-threshold diagnostics, `cuda`):
```bash
cd /dist_home/siju/AFS/sagaseg && DATASET=busi EPOCHS=3 STUDY=$PWD/check ACTS_ALL="saga" ACTS_KEY="saga" EXTRA_ALL="" SEEDS="0" bash code/slurm/submit_stage.sh 1
```

## 4. Running the study (see ANALYSIS_PLAN.md and RUNBOOK.md for the decision gates)
```bash
cd /dist_home/siju/AFS/sagaseg
bash code/slurm/submit_stage.sh 1        # tune LRs (10 methods) -> merge -> fold 0: 8 methods + 2 ablations x 3 seeds (30 runs) -> aggregate
# DECISION GATE: read study/results (SAGA vs FReLU) before continuing
bash code/slurm/submit_stage.sh 2        # folds 1-4 for relu, frelu, saga x 3 seeds (36 runs) -> aggregate
bash code/slurm/submit_stage.sh probe    # gate-statistics probe on finished checkpoints
bash code/slurm/submit_stage.sh status   # how many runs are finished per method and fold
bash code/slurm/submit_stage.sh post     # extra analyses on finished runs (normal-tissue response, gate-map figures); POST_DO="normal,gatemaps" by default
bash code/slurm/submit_stage.sh report   # decision-gate report (integrity, E1/E2, allowed claims, interpretability checks, normal tissue); run after aggregate
squeue -u $USER                          # monitor;  tail -f slurm_logs/saga_train_<jobid>_<task>.out
```
Failed or killed tasks: just run the same `submit_stage.sh` command again; only missing/failed runs are re-submitted (a failed tuning or
merge step stops the chain on purpose, so that training never starts with untuned learning rates). Task lists are in `study/tasks_*.txt`.
External dataset: `python evaluate.py --run_dir <run> --do external --external name=/path/to/folder` (images/, masks/, optional labels.csv).

## 5. Time and resources (rough, from the Kaggle pilot; measure on your first task and adjust)
~15 min (ReLU-type) and ~25 min (SAGA) per 100-epoch run, plus analysis time (not yet measured; the defaults are `TIME_TRAIN=06:00:00`, 24 GB RAM, 4 CPUs).
With 6 tasks in parallel the 66 runs of stages 1-2 should take a day or less of wall-clock if GPUs are free; tuning about an hour. Queue waiting dominates.

## 6. Reproducibility on a cluster
Use one GPU model for the whole study (`CONSTRAINT`), keep `TRAIN_ARGS` identical for all methods, and do not edit the training code after stage 1 starts
(the driver retrains runs whose `train_code_hash` changed). Seeds are fixed, but GPU results are not bit-identical across hardware; report spread over seeds.

## 7. Troubleshooting
| symptom | likely cause / fix |
|---|---|
| `cuda available: False` | wrong torch wheel for the driver (`TORCH_INDEX`), or no GPU requested (`GRES`) |
| Triton / compile error, `gcc` not found | load a gcc module in `env.sh` |
| task log ends with `COPY-BACK ... FAILED` (exit 99) | AFS token expired or quota exceeded; results are kept in the printed node-local path: copy them by hand while the node is still allocated, or re-run |
| `Permission denied` writing to AFS from a job | batch jobs have no AFS token: ask the administrator, or set `STUDY` to shared scratch |
| `module: command not found` in the job log | batch shells lack the module function; `env.sh` now sources the init script if it exists. If you do not need modules (venv + system gcc already work) leave `MODULES_TO_LOAD` empty |
| `fatal error: Python.h: No such file or directory` (Triton) | Python development headers missing on the node: the pipeline falls back to the PyTorch SAGA path automatically (see 7b); optional fix as described there |
| tasks time out | raise `TIME_TRAIN`; killed runs restart from scratch (no mid-run resume) |
| `merge` job fails: `MISSING learning rate` | a tuning task failed; check its log, re-run `submit_stage.sh 1` |
| aggregation warns about unequal runs per method | some runs missing; re-submit before comparing methods |

## 7b. SAGA backend: Triton kernel or plain PyTorch
SAGA can run through a fused Triton kernel (fast) or through the package's plain PyTorch implementation (same maths, slower, more memory).
Triton compiles a small C helper on first use, which needs gcc **and the Python development headers (`Python.h`)** on the compute node.
`SAGA_BACKEND=auto` (default in `config.sh`) tries Triton once at start-up and falls back to the PyTorch path with one printed warning
(`[saga] backend = eager ...`). To force a choice use `SAGA_BACKEND=triton` (strict, fails if unavailable) or `SAGA_BACKEND=eager`.
Use ONE backend for the whole study: it is recorded in each run's `config.json` (`env.saga_backend`) and in `efficiency.json`; report it next to any latency/memory numbers.
To enable Triton, ask the administrator for the `python3.12-dev` package on the GPU nodes, or point gcc to headers of the same Python minor version
(e.g. from a conda/uv Python 3.12: `export CPATH=<that python>/include/python3.12`, put it in `env.sh`).

## 8. What has and has not been verified
Verified in a local emulation (no SLURM available): task-list generation, tune -> merge -> train -> aggregate logic, resume, SIGTERM kill with FAILED marker,
re-listing of failed tasks, stale-marker clearing, protection against a failed copy-back, and the submission script's dependency chain (with a fake `sbatch`).
**Not verified:** actual SLURM, your GPUs, AFS behaviour (tokens, quota, speed), the Triton kernel on your GPU model (on your cluster the first smoke test showed GPU, PyTorch-CUDA, data pipeline and ReLU analyses working; the Triton helper could not compile because `Python.h` is missing, which the automatic fallback handles). All site-specific values in `config.sh` / `env.sh` are
placeholders to check against your cluster.
