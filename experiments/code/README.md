# sagaseg: gate-based interpretable dual-task (segmentation + classification) pipeline for breast ultrasound

Everything needed to go from raw BUSI to the tables and figures of a paper. Verified end-to-end on CPU with a
synthetic smoke-test dataset; **not yet run on real BUSI or on a GPU** (see "Not verified" below).

## Files
| file | role |
|---|---|
| `data.py` | BUSI / generic folder loaders, **duplicate-aware stratified-group K-fold**, GPU augmentation, multiplicative speckle, synthetic smoke-test data |
| `models.py` | dual-task U-Net; activations `relu silu gelu mish prelu frelu saga` (+ `_se` suffix for SE attention baseline) |
| `gates.py` | **gate-extraction mechanism** (`GateTap`, `explain`) |
| `interp.py` | localisation, faithfulness, randomisation sanity, speckle stability, per-layer response |
| `metrics.py` | Dice/IoU/HD95, false detections on normal images, accuracy/F1/AUC/sens@90%spec |
| `train.py` | one run (activation, fold, seed) + test-fold evaluation |
| `evaluate.py` | post-training analyses, external dataset, efficiency, figures |
| `aggregate.py` | LaTeX/CSV tables, paired statistics (two-level bootstrap), speckle and layer tests, figures |
| `run_experiments.py` | resumable driver: LR tuning -> train -> analyse -> aggregate |
| `gate_probe.py` | linear probes: do gate statistics carry class information beyond the features? |

## Running on a SLURM cluster
See `SLURM_README.md` (array jobs, node-local scratch for AFS, pre-flight checklist, `slurm/` scripts).

## Version 3 (final protocol)
Read `ANALYSIS_PLAN.md` (pre-specified endpoints, selection rules, allowed claims) and `RUNBOOK.md` (staged Kaggle plan with decision gates). New in v3: validation-based choice of the attribution map (`--select_on_val`, `chosen_variant.json`), gate-intervention analysis (`gate_intervention_*`), gate-statistics probe (`gate_probe.py`), training-code fingerprint in every run (`train_code_hash`) and `code_manifest.json` in the results.

## Version 2
See `CORRECTIONS.md` for what changed after the supervisor's review (and what was deliberately not adopted). Earlier runs are stale: the driver detects config changes and retrains. New options: `--val_score`, `--val_folds`, `--deterministic` (train), `--eval_args`, `--train_args`, `--timeout_h` (driver), `--external name=path` (evaluate). New outputs: `manifest.csv`, `study.log`, `split.json`, `speckle_paired_test.csv`, `layer_specialization.csv`, `grid_balance.csv`.

## Quick start
```bash
pip install -r requirements.txt
# smoke test (minutes on CPU; numbers are meaningless)
python run_experiments.py --dataset synthetic --acts relu saga --folds 0 --seeds 0 --epochs 3 --base 8 --size 64 \
       --n_faith 2 --n_loc 3 --n_sanity 2 --n_synth 90 --out smoke/runs
# real study
python run_experiments.py --data_root /path/to/BUSI --tune --folds 0 1 2 3 4 --seeds 0 1 2 \
       --acts relu silu gelu mish prelu frelu relu_se saga --extra saga:mask saga:image \
       --external udiat=/path/to/UDIAT        # folder with images/ masks/ (labels.csv optional)
```
`--data_root` accepts two BUSI layouts (auto-detected, a path containing spaces needs quotes):
* curated/flat (Kaggle `sijuswamy/busi-dataset`): `images/benign_id_193.png` + `masks/benign_id_193_mask.png`, class = filename prefix;
  the root may be `.../Curated BUSI` or its parent folder.
* original BUSI: `normal/ benign/ malignant/` folders (optionally inside `Dataset_BUSI_with_GT/`).
The loader prints class counts and the number of lesion images with an empty mask; check these once.

## Kaggle notebook
```python
!pip install -q saga-activation scikit-learn          # needs Internet = On in the notebook settings
!unzip -q /kaggle/input/<your-upload>/sagaseg.zip -d /kaggle/working
%cd /kaggle/working/sagaseg          # IMPORTANT: run every command below from inside this folder
# smoke test first
!python run_experiments.py --dataset synthetic --acts relu saga --epochs 2 --base 8 --size 64 --n_synth 90 --n_faith 2 --n_loc 3 --n_sanity 2 --out /kaggle/working/smoke/runs
# one real run
!python train.py --data_root "/kaggle/input/datasets/sijuswamy/busi-dataset/Curated BUSI" --act saga --epochs 100 --out_dir /kaggle/working/runs
!python evaluate.py --run_dir /kaggle/working/runs/busi/saga/fold0_seed0
# full study (long; Kaggle sessions are time-limited, the driver is resumable: rerun the same command)
!python run_experiments.py --data_root "/kaggle/input/datasets/sijuswamy/busi-dataset/Curated BUSI" --tune --folds 0 1 2 3 4 --seeds 0 1 2 --out /kaggle/working/runs
```
Write outputs to `/kaggle/working` (only that folder is kept). Aggregated tables/figures land in `/kaggle/working/runs/results`
when `--out` is not literally `runs`, otherwise in `./results`.

## The gate-extraction mechanism (gates.py)
SAGA: `out = x + g * ReLU(T(x) - x)`. The raw gate `g` is misleading where the boost is zero, so the mechanism uses the
**gate effect** `e = out - x = g * ReLU(T - x)`. Because `out = x + e`, `ds/de = ds/dout`, hence per layer:

`A_l(p) = ReLU( sum_c e_{l,c}(p) * ds/dout_{l,c}(p) )`  (first-order contribution of the gate to task score `s`)

* `s` is the logit sum over the predicted lesion (segmentation) or the predicted-class logit (classification): one map per task.
* Computed **per layer** (scale-resolved), upsampled, Gaussian-smoothed (sigma = 2 px by default, about the speckle grain), per-image
  normalised, then fused. Nothing is trained to produce it (default `--gate_loss none`).
* Ablation variants are computed in the same pass so the choice is evidence-based: `gea` (all layers), `gea_shallow/mid/deep`,
  `effect` (no gradient), `gate` / `gate_max` (the first draft), `gradcam`, `saliency`, `random`.

## What each output is for
| output (in `results/`) | paper element |
|---|---|
| `main_<dataset>.tex/csv` | main comparison, mean +- std over folds x seeds |
| `paired_stats.csv` | per-image paired Wilcoxon (Holm-corrected), bootstrap CI, exact McNemar |
| `speckle_robustness_*.pdf`, `speckle_dice_table_*.csv` | speckle robustness (the core claim) |
| `interp_localization.csv` | gate map vs expert mask: AUROC, pointing game, mass ratio, top-k IoU |
| `interp_faithfulness.csv` | deletion / insertion gains **relative to random order** |
| `sanity_*.pdf` | cascading randomisation (Adebayo et al.) |
| `interp_stability.csv` | map stability under added speckle |
| `layer_response_*.pdf` | which layers react to speckle energy vs edges vs lesion |
| `efficiency.csv` | params, GFLOPs (conv/matmul only), latency, memory |
| `external_generalisation.csv` | cross-dataset test |
| per run: `analysis/qualitative.pdf`, `layerwise_gea.png` | qualitative figures (the 'gate' panels there are the gate-effect x gradient map) |
| per run: `analysis/gatemaps_seg.png`, `gatemaps_cls.png`, `gatemaps_layers.png` | **the learned gate itself** (raw mean/max, gate effect, gate-effect x gradient) next to Grad-CAM, saliency and the Sobel control, and stage by stage (`evaluate.py --do gatemaps --map_variant <chosen>`) |

## Notes on the design (read before writing the paper)
* **In the released package code, FReLU is SAGA with the gate fixed to 1** (`out = x + g*ReLU(T-x)`; at g=1 this equals `max(x,T)`, verified numerically), so FReLU is the "no gate" ablation *of that implementation*. The paper's printed formula `y = x + G*(T-x)` has no ReLU and is a different operator (at G=1 it gives T(x)); make sure the paper and the code describe the same one.
* `--gate_loss image` reproduces the first draft's label-level consistency loss; `mask` supervises the effect map with lesion masks
  (an upper bound that makes the explanation partly a training target). Keep both only as ablations; main model = `none`.
* BUSI has no patient IDs: splits use near-duplicate image hashing as a proxy. State this limitation.
* The classifier head was changed to a light bottleneck head (the full-resolution 512-filter branch was costly), input is 1-channel.
* Default loss weight is 0.5/0.5; the draft's 0.85 had no support. Ablate `--lambda_seg`.

## Not verified (please check on your side)
1. Real BUSI numbers, GPU training, the Triton fused SAGA kernel and `--amp` (the sandbox had CPU only; gate hooks use only
   public module outputs, so the Triton path should behave the same, but test it).
2. Hyper-parameters (epochs, lr grid, base width) are sensible defaults, not tuned.
3. Gradient-based maps explain the model's computation; they are not proof of clinical reasoning. Do not claim more than the
   tests in `interp.py` support.

## SAGA backend
`SAGA_BACKEND=auto|triton|eager` (see `saga_backend.py` and SLURM_README section 7b): Triton if it compiles on the node, otherwise the plain PyTorch implementation. Keep it fixed for a study.
