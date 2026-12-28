# Reproducing the results

## Level 1: tables, numbers and figures from the frozen result files (no GPU)

```bash
pip install -r requirements.txt
cd tables
python make_tables.py       # rewrites the LaTeX tables (tables_generated_*.tex) from the *_results folders
python numbers_check.py     # 180 checks, ends with ALL PASS
cd ..
python figures/make_forest.py
python figures/make_ablation.py
python figures/make_gates.py
python figures/make_speckle.py
```

`make_tables.py` regenerated all ten tables identically to the versions used in the paper when tested from this folder. The SHA-256 hashes of the frozen result files are in `protocols/FREEZE_manifest_2026-12-28.txt`. To check them:

```bash
cd protocols && grep -E '^[0-9a-f]{64}  ' FREEZE_manifest_2026-12-28.txt | sed 's#  #  ../#' | sha256sum -c -
```

Some entries of the manifest refer to files that live only on the cluster (checkpoints and per-run folders), so only the files present here can be checked.

## Level 2: statistics recomputed from per-image results (needs the cluster outputs)

The bootstrap and effect-size files in `MAIN_results/` were produced by the scripts in `analysis_scripts/` from the per-image files of the trained runs (`per_image.csv` in each run folder). They are CPU scripts. Each one writes a CSV that is then copied to `MAIN_results/`.

| Script | Output in `MAIN_results/` |
|---|---|
| `frelu_minus_relu_B20k.py`, `saga_minus_frelu_B20k.py`, `k1_minus_relu_B20k.py` (and `frelu_minus_relu.py`, `saga_minus_frelu.py`, the 2,000-resample first versions) | `frelu_minus_relu_B20k.csv`, `saga_minus_frelu_B20k.csv`, `k1_minus_relu_B20k.csv` |
| `bra_patient_boot_B20k.py` (and `bra_patient_boot.py`, the 2,000-resample first version) | `bra_patient_boot_B20k.csv` |
| `gea_vs_gradcam_main.py`, `gea_full_vs_gradcam_main.py` | `gea_vs_gradcam_main.csv`, `gea_full_vs_gradcam_main.csv` |
| `ablation_precision.py` | `ablation_precision.csv` |
| `effect_size_dz.py` | `effect_size_dz.csv` |
| `abs_dice.py` | `abs_dice.csv` (Table S1) |
| `busi_B20k.py` | `busi_B20k.csv` (BUSI intervals of Tables 1 and 3 with 20,000 resamples) |
| `meanfill_sensitivity.py` | `meanfill_sensitivity.csv` (mean-fill sensitivity of the faithfulness gains, Section 4.4) |

The cell table `MAIN_results/bra_E1_E2_cells_patient_level.csv` (BUS-BRA means and intervals read by `make_tables.py`, `make_forest.py` and `numbers_check.py`) was assembled from `BRA_results/E1_E2_cells.csv` and the bootstrap files above. The assembly step was not saved as a script. Its means match `BRA_results/E1_E2_cells.csv`, and its intervals come from the patient-level bootstrap of the corresponding contrast. The FReLU-minus-ReLU rows of `MAIN_results/frelu_minus_relu.csv` equal the 20,000-resample file `frelu_minus_relu_B20k.csv` (checked on all eight cells). The bootstrap files are the verifiable sources.

## Level 3: retraining and re-evaluation (GPU)

1. Obtain the datasets (see `DATA.md`) and set `PROJ`, `DATA_ROOT` and `ENV_DIR` for your system. Create the environment with `experiments/requirements.txt` (the study ran on Python 3.12 and torch 2.6).
2. The studies map to the protocol files and code folders as follows.

| Study | Protocol | Code | Output folder |
|---|---|---|---|
| Main BUSI U-Net study (ReLU, FReLU, SAGA; clean and mild speckle augmentation, 5 folds x 3 seeds) | `MAIN_results/ANALYSIS_PLAN.md` | `experiments/code` | `MAIN_results/` |
| Gate settings on validation images | `protocols/PROTOCOL_ADDENDUM_A1_*` | `experiments/code_A1` | `MAIN_results/gate_variants_stage1_validation.csv` |
| SAGA-k1 and the spatial-context tests | `protocols/PROTOCOL_ADDENDUM_A3_*` (and A2 for the equivalence margin) | `experiments/code_A3` | `A3_results/` |
| Attention U-Net on BUSI | `protocols/PROTOCOL_ADDENDUM_A4_*` | `experiments/code_A4`, `experiments/jobs/A4` | `A4_results/` |
| BUS-BRA replication | A4.9 in the A4 addendum | `experiments/code_BRA`, `experiments/jobs/BRA` | `BRA_results/` |
| Gradient-free baseline | A4 addendum | `experiments/code_AB`, `experiments/jobs/AB` | `AB_results/` |
| Gate-free control, channel ablation, FReLU networks | A4 addendum | `experiments/code_GF`, `experiments/jobs/GF` | `GF_results/`, `CA_results/`, `FR_results/` |
| Gate-map scoring | A4 addendum | `experiments/code_GM`, `experiments/jobs/GM` | `GM_results/` |

3. Each stage has a `submit_*.sh` script and a `config_*.sh` with the settings used (learning rate 3e-4, 100 epochs, seeds 0 to 2, folds 0 to 4, `SAGA_BACKEND=eager`). The speckle augmentation probabilities are 0.0 (clean) and 0.025 (mild).
4. Score each stage with its `score_*.py` and copy the summary files into the `*_results` folders. Then run Level 1.

Runs are not bit-for-bit reproducible across GPU models. The study ran on A100 and RTX 6000 Ada GPUs, and the split between them is given in the paper.

## What is not included

The datasets and images, trained checkpoints, per-run folders and logs. The per-image result files are on the cluster and can be archived separately.
