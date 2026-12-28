# Review of the supervisor's per-script suggestions (v2 of the pipeline)

Each suggestion was checked against the code (several by running a test). "Accepted" items are implemented and tested on the
synthetic smoke study; "modified" items were implemented differently from the proposal, for the reason given; "not adopted"
items were left out because the premise was incorrect or the cost outweighs the benefit.

## Accepted (implemented)
| ref | change |
|---|---|
| 1.1 / 3.1 / 5.3 | speckle noise is seeded **per image** from (image id, level, base); same noise whatever the batch size/composition, independent across levels. *Modified:* seeds come from `hashlib.blake2b`, not Python `hash()` (str hashes are salted per process and `PYTHONHASHSEED` cannot be changed inside a running process; tested). |
| 1.2 / 6.1 | `augment(..., rng=)` with an explicit generator, one per training run; batch order uses a seeded NumPy generator. (The stated reason was inaccurate: the global generator is deterministic for a given seed; the real motivation is isolating the augmentation stream.) |
| 1.5 | nested split 5-fold -> 64/16/20 (`--val_folds`), ratio printed and stored. |
| 1.6 / 1.9 / 1.10 / 1.11 | train/val group assertion; fail-fast dataset root error; uint8 transfer; per-class empty-mask diagnostics (flags normal images with non-empty masks). |
| 1.8 | sklearn version logged **and** the actual split written to `split.json` (more robust than the version string). |
| 2.1-2.6 | `_feats` cleared when not requested; randomisation-coverage check at model construction; `keep` is a per-call argument; clear error in `_first`; input shape assertion; one `count_params` definition. |
| 3.2 | per-class specificity and per-class AUC. |
| 4.2 | `explain()` always restores model state (try/finally). |
| 5.1 | randomisation sanity: 3 seeds, RNG isolated (`fork_rng`). |
| 5.5 | faithfulness with several deletion baselines (`blur,mean`). *Modified:* the random-order control is computed once per image and shared by all maps (large speed-up). |
| 6.3 / 6.4 | fold-range check; per-term losses (`loss_seg/cls/gate`) in `history.csv`. |
| 7.2 | per-analysis completion record `analysis/_done.json` (an analysis is recorded only after it finishes; `--force` to redo). |
| 7.3 / 7.5 / 7.6 / 7.7 | class-stratified sampling; per-image speckle CSVs; random fixed-seed qualitative cases; efficiency warm-up under `no_grad`. |
| 8.1 | two-level bootstrap. *Modified:* the data are images x seeds (each image is in exactly one test fold, so "folds x seeds runs per image" was incorrect); implemented vectorised with an images x runs matrix. Intervals with few seeds are lower bounds (documented in the output). Primary endpoint = lesion Dice, Holm across methods; everything else exploratory. |
| 8.2 | Holm via `statsmodels` when available (own implementation was already correct; kept as fallback). |
| 8.3 | paired speckle test. *Modified:* the primary summary is pre-specified as the **mean Dice drop over all sigma>0 levels**; drop@0.3 and drop@0.5 are secondary (choosing 0.3 after seeing the data would be a forking path). |
| 8.4 | layer-specialisation test; required per-image correlations, so `layer_response` now returns one row per image. |
| 8.5-8.7 | std-only `fillna`; bolding footnote; layer figures for both `effect` and `gea`. |
| 9.1 / 9.3 / 9.8 / 9.9 | failed runs are isolated (`FAILED` marker), `manifest.csv`, optional timeout (kills silent hangs), streamed `study.log`. Aggregation warns on unbalanced grids (failures are not random: SAGA needs more memory). |
| 9.2 | config fingerprint. *Modified:* the expected config is obtained by parsing the real `train.py` arguments (all of them, incl. `aug_speckle`, `lr`, `lambda_seg`, split settings), not a hand-picked list. Old runs lacking new keys are detected as stale and retrained. |
| 9.4 / 9.10 | external datasets evaluated in the same call; argument validation. |

## Modified
* **1.3** `seed_everything(seed, deterministic)`; `--deterministic` enables deterministic cuDNN/torch algorithms (warn-only). `PYTHONHASHSEED` is not set (no effect in-process; nothing uses `hash()` any more). Do **not** claim bit-identical results across hardware.
* **1.4** duplicate threshold: added diagnostics at thresholds 8/16/24/32; default **kept at 32**. A *looser* threshold merges more images and therefore lowers leakage risk; the real risk of a tight threshold is leakage. Choose from the diagnostic and report the sensitivity.
* **3.3** `--val_score {primary,legacy}`; `primary` = 0.6 lesion Dice + 0.2 macro-F1 + 0.2 macro-AUC, `legacy` = previous rule. It ignores false detections on normal images (reported separately). Declare it before the final study, apply it to every method, report `legacy` as a sensitivity analysis.
* **7.4** `--n_loc 0` = all test lesion images (a single fold has fewer than the proposed 200); `--n_faith 60`, `--n_sanity 30`.

## Not adopted
| ref | reason |
|---|---|
| 1.7 | `Path.glob` on a missing directory returns empty (tested); made explicit only. |
| 4.1 | `with GateTap(...)` already calls `__exit__` on exceptions. |
| 5.2 | `SAGA._init_weights()` already resets the gate bias to the package's `init_bias`; `zeros_` would change SAGA's designed initial gate (0.88 -> 0.5). |
| 5.4 | maps are normalised per image, so "activation on normal images" is not comparable with lesion images; would need raw (pre-normalisation) energy. Left as future work. |
| 5.6 | random pixel sampling does not inflate Spearman (it is unbiased); per-image all-pixel correlation was implemented because the paired test needs it. |
| 6.2 | gradient accumulation does not change BatchNorm statistics (still computed per micro-batch) and changes the training recipe for every method. Increase `--bs` instead if wanted. |
| 7.1 | disk cache: each (image, task) is explained about once per run; stale-cache risk (code/checkpoint changes) outweighs the saving. |
| 9.5 | aggregation without analysis is still valid (main tables come from `metrics.json`). |
| 9.7 | parallel analysis: single GPU, not worth the complexity. |

## Consequences
* The split ratio, seeding and checkpoint-selection options changed: **all earlier runs are stale and must be re-run** (the driver detects this).
* Because the primary endpoint, map variant and speckle summary are now fixed in advance, the re-run can be analysed confirmatively. Choose the map variant on validation images, then report on test.

## v3 additions (from the review of the supervisor's suggestions and of the DP-SAGA-Fuse proposal)
* **Pre-specified protocol** (`ANALYSIS_PLAN.md`): primary endpoints, selection rules and the claims each outcome permits.
* **Attribution variant chosen on validation images** (`--select_on_val`, `chosen_variant.json`); paired tables use the chosen variant.
* **Gate intervention** (`GateScale`, analysis `intervene`): scales the gate effect of shallow / mid / deep layers and records Dice at several speckle levels.
* **Gate-statistics probe** (`gate_probe.py`): tests, on existing checkpoints, whether gate statistics add class information beyond feature statistics, before any gate-based head is built.
* **Code fingerprint**: `train_code_hash` stored per run; the driver retrains on change; `code_manifest.json` in the results.
* **Deferred (not built): DP-SAGA-Fuse dual-branch network.** The proposal's code failed shape checks (decoder and classification head), assumed single-channel gates
  (SAGA's gate is per channel), could not run without an external tap, is not attributable to the gate without dual-branch ReLU/FReLU controls,
  and does not fit the remaining time. Revisit only if FReLU is clearly beaten by SAGA, the gate-statistics probe is positive, and a gate-guided
  attention beats a feature-based (CBAM-style) attention in the existing single-branch model.

## v3.1: SLURM / AFS support
Array-job scripts in `slurm/` (tune, merge, train, aggregate, probe, smoke, submit), parallel-safe driver flags (`--no_aggregate`, `--log_name`, `--manifest_name`, `--tune_only`, `--merge_lrs`), node-local scratch with safe copy-back,
SIGTERM handling, FAILED markers cleared on clean completion, non-zero driver exit on failed cells, environment recorded in every `config.json`. No change to models, losses, metrics or analyses.

## v3.2: first cluster smoke test and gate visualisation
* Cluster smoke test: GPU, PyTorch-CUDA, data and ReLU analyses worked; SAGA failed because Triton could not compile its helper (`Python.h` missing). Added `saga_backend.py` (automatic fallback to the PyTorch implementation, strict mode available, backend recorded in configs), and made `env.sh` robust to a missing `module` command.
* New analysis `gatemaps`: figures of the learned gate itself (raw gate mean/max, gate effect, gate-effect x gradient) beside Grad-CAM, saliency and Sobel, and a stage-by-stage grid. The older "gate map" panels in `qualitative.png` show the gate-effect x gradient map, not the raw gate (labels corrected).

## v3.3: normal-tissue analysis and report fixes
* New analysis `normal` (raw, un-normalised attribution magnitudes on lesion AND normal images) and report section F (lesion-vs-normal separation, exceedance rate). Per-image normalised maps always contain a hotspot, so claims about silence/false hotspots on normal tissue are only valid from raw magnitudes.
* `report.py`: main SAGA tag only for the interpretability comparisons (ablation tags had been repeated), missing-value handling, GPU-by-method table, flag when the Wilcoxon p and the bootstrap interval disagree.
* `submit_stage.sh post|report`.
