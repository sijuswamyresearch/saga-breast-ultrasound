> Running on the university SLURM server instead of Kaggle? Use `SLURM_README.md`; the stages below map to `submit_stage.sh 1`, `submit_stage.sh 2`, `submit_stage.sh probe`.

# Runbook (Kaggle) — staged plan with decision gates

Timings are rough, taken from the pilot on your GPU (ReLU ~9 s/epoch, SAGA ~15 s/epoch, ~90-100 epochs): about 15 min (ReLU-type)
and 25 min (SAGA) per run, plus analysis time (measure it on your first run). Check your weekly GPU quota; run every stage as a
committed version ("Save & Run All") and re-run the same cell in the next session: finished runs are skipped.

## Stage 0 — setup (day 1)
```python
!pip install -q saga-activation
!cp -r /kaggle/input/datasets/sijuswamy/f-script/sagaseg /kaggle/working/
%cd /kaggle/working/sagaseg
!python run_experiments.py --dataset synthetic --acts relu saga --folds 0 --seeds 0 --epochs 3 --base 8 --size 64 --n_synth 150 --select_on_val --eval_args "--n_faith 2 --n_sanity 3 --sanity_seeds 2 --K 3 --n_qual 3" --out /kaggle/working/smoke/runs
```
Then one real 3-epoch run (check `[data]` lines, `cuda`, `manifest.csv` complete). Look at the printed duplicate diagnostics and fix `--dup_thr`
(pass via `--train_args "--dup_thr 32"`) BEFORE the study; do not change it afterwards.

## Stage 1 — all activations on fold 0 (week 1)  → decision gate
```python
DATA = "/kaggle/input/datasets/sijuswamy/busi-dataset/Curated BUSI"
!python run_experiments.py --data_root "{DATA}" --tune --folds 0 --seeds 0 1 2 --acts relu silu gelu mish prelu frelu relu_se saga --train_args "--aug_speckle 0.5" --select_on_val --out /kaggle/working/study/runs
```
**Gate:** read `results/main_busi.csv`, `paired_stats.csv`, `speckle_paired_test.csv`. If FReLU matches SAGA, drop every gate-specific
claim (see ANALYSIS_PLAN.md section 6) before spending more compute.

## Stage 2 — remaining folds for the key methods (weeks 2-3)
```python
!python run_experiments.py --data_root "{DATA}" --folds 1 2 3 4 --seeds 0 1 2 --acts relu frelu saga --train_args "--aug_speckle 0.5" --select_on_val --out /kaggle/working/study/runs
```
(`lrs.json` from Stage 1 is reused. Add the best other baseline if the quota allows. Fold 0 results for the other activations stay as the
single-fold comparison and must be labelled as such.)

## Stage 3 — cheap extra evidence (any time after Stage 1)
```python
!python gate_probe.py --run_dirs "/kaggle/working/study/runs/busi/saga/fold*_seed*" "/kaggle/working/study/runs/busi/relu/fold*_seed*" --out /kaggle/working/study/gate_probe.csv
```
Gate-intervention results are produced by the normal analysis (`gate_intervention_*.csv/pdf`).

## Stage 4 — external dataset (if licence/data allow)
Folder with `images/` and `masks/` (optional `labels.csv`):
```python
import glob, subprocess
for rd in sorted(glob.glob("/kaggle/working/study/runs/busi/*/fold*_seed*")):
    subprocess.run(["python", "evaluate.py", "--run_dir", rd, "--do", "external", "--external", "udiat=/kaggle/input/<your-external-dataset>"], check=True)
```

## Stage 5 — aggregate and write
```python
!python aggregate.py --runs /kaggle/working/study/runs --out /kaggle/working/study/results
```
Copy `results/` (tables, figures, `chosen_variant.json`, `code_manifest.json`) out of the notebook. Do not edit code after Stage 1 starts:
the driver detects changed training code (`train_code_hash`) and would retrain, and `code_manifest.json` documents what was used.
