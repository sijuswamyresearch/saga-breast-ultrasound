# Spatial activation functions for breast ultrasound segmentation

Code, protocols and result files for the study *An empirical study of spatial activation functions for breast ultrasound segmentation* (ReLU, FReLU, SAGA and SAGA-k1 in a U-Net and an Attention U-Net, on BUSI and BUS-BRA, with gradient-effect attribution).

Everything the paper reports can be regenerated from the files here without a GPU:

| Step | Command (run from the folder shown) | Needs |
|---|---|---|
| Regenerate the tables | `cd tables && python make_tables.py` | the `*_results` folders |
| Re-check every quoted number (180 checks) | `cd tables && python numbers_check.py` | the `*_results` folders |
| Regenerate the figures | `python figures/make_forest.py` (also `make_ablation.py`, `make_gates.py`, `make_speckle.py`) | the `*_results` folders |

Retraining the networks and recomputing the per-image results needs the datasets, a GPU and the scripts in `experiments/`. See [REPRODUCE.md](REPRODUCE.md).

## Contents

| Folder | What it holds |
|---|---|
| `tables/` | `make_tables.py` (builds every table of the paper and its supplement as LaTeX from the result files) and `numbers_check.py` (recomputes every number quoted in the text and prints PASS or FAIL) |
| `figures/` | Figure scripts, the source file of every plotted number (`*_source.csv`), and the figures used in the paper. `make_qualitative.py` and `make_segmentation.py` need the trained checkpoints and the datasets |
| `MAIN_results/` | Result tables of the main BUSI U-Net study, the 20,000-resample intervals, the patient-level BUS-BRA intervals, the FReLU and SAGA-k1 contrasts, effect sizes (`effect_size_dz.csv`), the GEA versus Grad-CAM comparison, the BUS-UCLM external check, the gate-setting validation runs |
| `A3_results/` | SAGA-k1 study on the BUSI U-Net |
| `A4_results/` | Attention U-Net study on BUSI |
| `BRA_results/` | BUS-BRA study (U-Net and Attention U-Net) |
| `AB_results/` | Gradient-free baseline (Ablation-CAM) comparison |
| `CA_results/` | Channel ablation |
| `GF_results/` | Gate-free control |
| `FR_results/` | FReLU networks and the GEA map |
| `GM_results/` | Gate-map scoring |
| `BUSI_results/` | Summary tables of the earlier BUSI study |
| `protocols/` | The dated protocol addenda A1 to A4, the freeze note, and the SHA-256 manifest of the result files (`FREEZE_manifest_2026-12-28.txt`). The analysis plan of the main study is `MAIN_results/ANALYSIS_PLAN.md` |
| `analysis_scripts/` | Post hoc scripts that produced the bootstrap and effect-size files in `MAIN_results/` (they read per-image results on the cluster) |
| `experiments/` | Training, evaluation and scoring code by stage (`code`, `code_A1`, `code_A3`, `code_A4`, `code_BRA`, `code_AB`, `code_GF`, `code_GM`) and the cluster job scripts (`jobs/`) |

## Data

The images are not included. All three datasets are public under CC BY 4.0. Sources, DOIs and licence checks are in [DATA.md](DATA.md).

## Notes

* The scripts under `experiments/` contain the paths of the cluster the study ran on (`/dist_home/siju/AFS`). The job scripts take them from environment variables (`PROJ`, `DATA_ROOT`, `STUDY`), and the Python scripts have them as defaults in their header. Change them before running elsewhere.
* The protocol files are archived as written. Later changes are numbered addenda and were not edited back into earlier files.
* Code licence: MIT (`LICENSE`). It covers the code only. The datasets keep their own licences (see `DATA.md`), and the paper text and figures are not covered by it.
* Result files are the frozen outputs of the study (freeze date 2026-12-28). Their hashes are in the manifest.
