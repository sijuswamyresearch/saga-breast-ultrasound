# Analysis plan (fixed BEFORE the final study is run)

Status: the exploratory pilot (one fold, 3 seeds, ReLU vs SAGA) informed this plan. The final study re-runs everything with the v3
code on freshly generated splits; only the choices below are allowed to guide the analysis. Any deviation must be listed in the
"Deviations" section at the bottom, with the reason, before results are reported.

## 1. Questions
* **Q1 (accuracy)** Does SAGA improve lesion segmentation over standard activations?
* **Q2 (speckle)** Does SAGA lose less performance under added speckle?
* **Q3 (is the gate responsible?)** Is the effect due to the *gate*, or to the spatial `max(x, T(x))` branch that FReLU also has?
  (In the released implementation FReLU equals SAGA with the gate fixed to 1.)
* **Q4 (interpretability)** Is the gate-effect attribution a valid explanation (beats non-learned controls; depends on trained weights)?
* **Q5 (exploratory)** Do gates carry class information beyond the features? Do shallow gates matter for speckle? (probe, intervention)

## 2. Design
* Data: curated BUSI (450 images), 5 outer folds (`StratifiedGroupKFold`, near-duplicate groups, `dup_thr` chosen from the printed
  diagnostic and reported with its sensitivity), nested validation = 1/5 of the training pool (64/16/20).
* Seeds 0, 1, 2 for every method and fold. Methods: relu, silu, gelu, mish, prelu, frelu, relu_se, saga (+ ablations saga:mask, saga:image).
* Training protocol: **primary = with speckle augmentation (`--aug_speckle 0.5`)**; the same study without it is a sensitivity analysis.
  Identical recipe for all methods; learning rate chosen per method on validation images of fold 0 / seed 0 (`--tune`).
* Checkpoint selection: `--val_score primary` for all methods; `legacy` reported as sensitivity.
* All runs are reported. A failed run is re-run once with the same seed; if it still fails the method/fold cell is flagged, not dropped silently.

## 3. Primary endpoints (confirmatory; Holm across methods)
* **E1** per-image Dice on test **lesion** images, SAGA minus each other method (paired, images x seeds, two-level bootstrap CI).
  Smallest effect of interest: 0.01 Dice.
* **E2** speckle robustness: mean Dice drop over sigma in {0.1,...,0.5} on lesion images (lower = more robust), SAGA vs each method.

## 4. Secondary / exploratory (no multiplicity correction; effect sizes and intervals reported)
IoU, HD95, false detections on normal images, accuracy / macro-F1 / macro-AUC / sensitivity at 90% specificity, drop@0.3 and drop@0.5,
efficiency (parameters, GFLOPs, latency, memory), external-dataset results, gate-intervention, gate-statistics probe, layer specialisation.

## 5. Interpretability protocol
* Maps are computed on the **validation** images of every SAGA run and the variant is chosen by the fixed rule in
  `chosen_variant.json` (maximum mean of insertion-AUC minus deletion-AUC over the two tasks, blur baseline, among
  gea, gea_shallow, gea_mid, gea_deep, effect, gate_max). Test images are used only to *report* the chosen variant.
* Validity requirements (all must hold to call the map a valid explanation): (i) beats the Sobel, local-variance and random-map
  controls on localisation (AUROC) and on both faithfulness curves with CIs excluding zero; (ii) cascading randomisation: mean Spearman
  after all layers are randomised below 0.3. (The 0.3 threshold is an a-priori choice, not derived from data.)
* The raw (mean) gate is never presented as an explanation.
* No claim that the map is *better* than Grad-CAM / saliency unless the paired interval excludes zero on the stated metric.

## 6. Claims allowed by outcome
| outcome | allowed claim |
|---|---|
| E1 significant vs ReLU **and** vs FReLU | "SAGA improves segmentation; the gate contributes beyond a spatial-context branch" |
| E1 significant vs ReLU only (SAGA ~ FReLU) | "spatial-context activations help"; no gate-specific claim; reframe the paper |
| E1 not significant | report as a null/exploratory result |
| E2 significant | "SAGA degrades less under speckle (protocol P1)"; state the training protocol |
| Q4 validity requirements fail | no "interpretable" claim; report the negative result |
| probe: gate statistics add nothing over feature statistics | do not build a gate-statistics classification head |

## 7. Reporting rules
Report mean +- SD over runs, paired intervals, and number of images/runs. State that a single fold-set of one dataset limits
generalisation. Ship `code_manifest.json` (hashes of all scripts), `split.json` per run and `manifest.csv`. Do not claim bit-identical
reproducibility across hardware.

## Deviations (fill in during the study)
| date | deviation | reason |
|---|---|---|
