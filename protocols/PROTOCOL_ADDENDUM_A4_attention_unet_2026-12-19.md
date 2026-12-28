# Protocol addendum A4: a second backbone (Attention U-Net) and an intrinsic attention-map competitor for GEA

Written 2026-12-19, before any run. Status: frozen. Changes are made only as numbered, dated sub-addenda at the end. All outcomes are reported, including failures. Everything here is post hoc with respect to the main study and is labelled so in the paper. The test split is evaluated once.

## 1. Why this addendum

The main study uses one backbone, a U-Net. A reviewer can fairly ask whether the findings depend on it. A second backbone also gives a built-in competitor for GEA, because Attention U-Net produces attention-gate coefficients (Oktay et al., 2018). The paper cites the objection that attention or gate values need not be explanations. This addendum tests that objection with data.

## 2. Questions

- Q1 (replication). Do the findings about the activation hold in an Attention U-Net? The findings are the five statements S1 to S5 in Section 6.
- Q2 (attribution). How does GEA compare with the attention-gate map of the same kind of network on localization, faithfulness, normal-tissue behaviour and model dependence?
- Q3 (architecture, descriptive). How does the Attention U-Net with ReLU compare with the U-Net with ReLU on lesion Dice and on the false-detection rate on normal images? No hypothesis.

## 3. Data and roles

Curated BUSI (450 images: 64 normal, 222 benign, 164 malignant), the same five folds, split seed, duplicate-aware groups, validation split, image size and speckle models as the main study. The tuning set is the validation images of fold 0, used in Stage 1 only. The test set is the five test folds, used once in Stage 2. The external set (BUS-UCLM, 683 images) is used zero-shot as an exploratory addition. No patient identifiers exist, so patient-level leakage cannot be excluded.

## 4. Models and arms

Backbone: the same dual-task network as the main study (segmentation and classification heads, same widths and depth), with Attention U-Net gates on the four skip connections. An attention gate computes psi(ReLU(W_x x + W_g g)) with a sigmoid, so each coefficient lies in (0, 1). The ReLU inside the attention gate is kept in every arm. Only the activations of the convolution blocks change.

Arms (all with the same attention gates):
1. AU-ReLU.
2. AU-FReLU.
3. AU-SAGA (the original SAGA, same initialisation).
4. AU-SAGA-k1 (SAGA with a 1x1 depthwise convolution), included only if the Stage 2 test of addendum A3 supports the spatial-context claim. Otherwise omitted.

Reference arms already available: U-Net with ReLU, FReLU and SAGA (the main study runs).

Training settings are those of the main study: 100 epochs maximum, AdamW, weight decay 1e-4, cosine schedule with warm-up, batch size 8, learning rate 3e-4, best checkpoint by validation score, seeds 0 to 2. No per-arm tuning. Parameter counts and latency are reported for every arm.

## 5. Attribution maps (all on the segmentation task, test images)

- GEA-mid and full-layer GEA of the AU-SAGA arm. The variant is fixed in advance as GEA-mid (stride rule of the main study). No new selection is made.
- Attention-gate map (AG map): the four attention-coefficient maps, each upsampled to the input size, averaged over the four gates, and normalised per image in the same way as the other maps. The finest-level map alone is a secondary variant.
- Grad-CAM and saliency on every arm.
- Controls: Sobel, local variance and random maps.
- The same measures as the main study: localization AUROC, pointing game, mass ratio, top-k IoU, insertion AUC and gain, deletion AUC and gain, the normal-tissue rate (raw maximum at least the 10th percentile of lesion images) and the model-dependence check (mean Spearman after randomizing all layers, requirement below 0.3).
- The AG map is computed for all four arms, so it can be compared with GEA on the AU-SAGA arm and with Grad-CAM on every arm.

## 6. Outcomes, decision rules and statistics

Statements from the main study, each judged in the Attention U-Net by a rule fixed here:
- S1. SAGA is not distinguishable from FReLU in lesion Dice (E1) in either regime. Replicated if both 95% intervals of AU-SAGA minus AU-FReLU include zero.
- S2. SAGA is not distinguishable from ReLU after clean training and better than ReLU after mild augmentation. Replicated if the clean interval of AU-SAGA minus AU-ReLU includes zero and the mild interval excludes zero on the positive side. Reported as "partly replicated" if only one half holds.
- S3. The learned gates stay near their initial value. Replicated if the mean gate in the shallow layers lies between 0.80 and 0.95 and its SD below 0.1 (as in the main study, Table gate_values).
- S4. GEA-mid beats the Sobel and random controls on all 12 pre-specified comparisons (localization AUROC, deletion AUC, insertion AUC, for segmentation and classification) in both regimes.
- S5. Full-layer GEA passes the model-dependence requirement (below 0.3) in both regimes.

Attribution comparison (Q2), on the AU-SAGA arm, paired per-image differences with the two-level bootstrap (images and seeds, 2000 resamples, 95% interval):
- GEA-mid is called non-inferior to the AG map on a measure if the lower 95% bound of (GEA-mid minus AG map) exceeds -0.02 AUROC (or -0.02 on the unit of the measure). It is called better only if the lower bound exceeds zero. The AG map is called better if the upper bound is below zero.
- No composite score is formed. Each measure is reported alone, as in the main study.

Endpoints E1 and E2 are defined as in the main study (lesion Dice difference; difference in the mean Dice drop over test-time speckle levels above zero). Holm correction across the comparators, with corrected and uncorrected results shown. Wilcoxon p-values are reported next to the interval and the interval decides. The false-detection rate on normal images is descriptive. Equivalence margin for any "no difference" statement: +-0.02 Dice, accepted only if the 90% interval lies inside it. Sample size is convenience-based (15 runs per arm), and the interval width is the stated precision.

## 7. Assumption gates (run first, stop and report if one fails)

- G1, architecture. Parameter count and output shapes are checked. With the attention coefficients forced to one, the network must give the same output as the plain U-Net of the same weights.
- G2, AG map validity. The AG coefficients must vary across images (SD over images above 0.01 at the end of training). If they collapse to a constant, the AG map is reported as degenerate and Q2 is answered for that reason only.
- G3, GEA in the new network. The gate recording (GateTap) must find every SAGA layer, and the layer count must equal the architecture's. A failure stops the GEA part.
- G4, randomization coverage. The existing coverage check must include the attention-gate parameters, so that "all layers randomized" is true.
- G5, same pipeline. A script test confirms that all arms use the same data, folds, seeds, clipping, normalisation and metric code.
- G6, training parity. Validation Dice of each Attention U-Net arm at Stage 1 must be within 0.10 of its U-Net counterpart. A larger gap points to a training fault, and the fault is fixed before Stage 2. This is a fault check and not a selection rule.

## 8. Stages

- Stage 0: gates G1 to G5.
- Stage 1 (validation images of fold 0 only, test images never used): three arms, seeds 0 to 2, both regimes, 18 runs with the no-test option. Purpose: gates G2 and G6, and the check that training runs. No outcome here selects anything. The settings stay as in Section 4.
- Stage 2 (test, run once): three arms (or four) x five folds x three seeds x two regimes = 90 runs (120 with the k1 arm). Analyses of Section 6 are run once on the saved results.

If a gate fails or a run diverges, the failure is reported and the affected result is not produced.

## 9. Controls, robustness and failure analysis

- Positive and negative controls: Sobel and random maps (the attribution should beat them). A randomized-weight model must change the AG map and the Grad-CAM map (G4 and S5).
- Robustness: the external set (zero-shot) and the test-time speckle levels of the main study. Resolution, compression and device change are not tested and are listed as limits.
- Failure analysis: the ten images with the largest Dice loss of AU-SAGA against AU-FReLU, and the results split by normal, benign and malignant images.

## 10. Reporting

- Per-image results for every arm and run are saved so every table can be regenerated by a script.
- Server folders: code_A4 (code copy), study_A4 (runs, per-image files, logs). This protocol is copied to both.
- Place in the paper: one subsection and one table in Results, details in the supplement. The title and abstract keep the scope "a U-Net and an Attention U-Net". Nothing is said about other backbones.
- Limits to state: two convolutional backbones only (no nnU-Net, no transformer), one dataset plus one external set, synthetic speckle in the robustness test, AG map defined as the mean over four gates (a choice made here), no reader study.
- Backups of the manuscript and of every script are made before any change.

## 11. Order of work

1. Wait for the Stage 2 result of addendum A3 (decides whether the k1 arm is included).
2. Write the code (Attention U-Net, AG-map extraction, GEA hooks) in code_A4. Run gates G1 to G5.
3. Stage 1 on the validation images of fold 0.
4. Write sub-addendum A4.1 with the Stage 1 result before any test image is used.
5. Stage 2 on the test folds, once.
6. Score by Section 6 and write the subsection.

## Sub-addenda
(none yet)

### A4.0 Implementation note (2026-12-19, written before any A4 run)
Nothing in Sections 1 to 11 changes. Choices made while writing the code, so that they are on record:
- Code lives in `code_A4` on the server (copy of `code_A3`, with `models.py`, `gates.py`, `evaluate.py` and `interp.py` changed) and in `code_A4_slurm/` in the manuscript folder. Architecture names are `au_relu`, `au_frelu`, `au_saga` (and `au_saga_k1` if included).
- Each attention gate takes the skip feature and the decoder feature, the latter resized to the skip resolution. The gate has 1x1 convolutions with a mid width of half the skip channels and a batch-normalised sigmoid output. No stride is used in the gate.
- AG map: mean of the four coefficient maps resized to full size, then the same smoothing and 99th-percentile normalisation as the other maps (`ag`). The finest gate alone is `ag_fine`. The raw (un-normalised) mean map is saved for the normal-tissue measure.
- Gates G1, G3 and G4 were checked on CPU with a small network (base 8, 64 px) on 2026-12-19: all pass. With the coefficients forced to one the network equals the plain U-Net. The count of SAGA layers (20) is the same in both architectures. The randomization order covers the attention parameters. A tiny synthetic run confirmed that `ag` reaches localization, faithfulness, randomization and normal-tissue files. These checks used no study data.
- Runs are submitted through SLURM (`code_A4/slurm_A4/submit_A4.sh`: `gates`, `stage1`, `check1`, `stage2`). Stage 2 refuses to start until `study_A4/STAGE1_SIGNED_OFF` exists, which is created only after sub-addendum A4.1 is written. GPU model is fixed to the RTX 6000 Ada. Learning rate 3e-4, 100 epochs, no per-arm tuning.
- Not yet written: the Stage 2 scoring script for Section 6 (E1, E2, S1 to S5 and the GEA versus AG comparison). It will be written and frozen before Stage 2 starts and appended as A4.2.

### A4.2 Stage 2 scoring script (2026-12-19, written before any A4 training run)
The scoring is fixed in `code_A4/slurm_A4/score_A4.py` (copy in `code_A4_slurm/`). It reads saved results only and runs once after all Stage 2 runs finish. It stops if any Attention U-Net arm lacks its 15 runs per regime. Definitions that Section 6 left open:
- E1, E2, bootstrap, Holm and Wilcoxon follow the main study (images x seeds, 2000 resamples, Holm across the two comparators per endpoint and regime, interval decides). Equivalence uses the 90% interval and a margin of 0.02 Dice.
- Faithfulness uses the blur baseline as primary and the mean baseline as sensitivity. Insertion gain is insertion AUC minus the random-map value. Deletion gain is the random-map value minus deletion AUC.
- S4 is the 12 comparisons of GEA-mid against Sobel and against random (localization AUROC, insertion AUC and deletion AUC, for segmentation and classification), counted separately in each regime (24 in all). All must have a lower 95% bound above zero.
- S5 is judged on the segmentation task. The classification value is reported beside it.
- S3 uses SAGA layers with stride 2 or less, and each layer's gate mean and SD averaged over runs. It needs the optional `--gate_values` forward pass.
- Q2 compares GEA-mid with the attention-gate map (`ag`), with the finest gate (`ag_fine`) and with Grad-CAM on every measure of Section 5, with the non-inferiority rule of Section 6 (margin 0.02, in the unit of the measure).
- Dry run on mock data (the U-Net runs of the main study relabelled as Attention U-Net, with attention maps copied from Grad-CAM): it reproduced the published GEA randomization values (0.129 clean, 0.205 mild), the Grad-CAM values (0.347, 0.019) and 24 of 24 control comparisons. The mock was deleted, and no A4 result was produced.

### A4.1 Stage 1 result and decisions before Stage 2 (2026-12-19)
Stage 1 ran on the validation images of fold 0 only (18 runs: AU-ReLU, AU-FReLU, AU-SAGA x 3 seeds x 2 regimes, `--no_test`, SLURM array 17496). No test image was read. Scoring: `study_A4/stage1_validation.csv`, `stage1_gates.json`, `stage1_G2_psi.csv`.

Gates (Section 7):
- G1, G3, G4 (architecture, before training, full size): passed for the ReLU, FReLU and SAGA arms. Forced-to-one attention coefficients reproduce the plain U-Net. The recorder finds 20 SAGA layers in both architectures. The randomization order covers the attention parameters. Parameters: 8,226,736 (ReLU), 8,261,936 (FReLU), 9,170,352 (SAGA).
- G2: passed. The smallest SD over validation images of a gate's mean attention coefficient is 0.026 (limit 0.01). The mean coefficient is about 0.48.
- G5: passed. All 18 runs have the same settings as their U-Net counterparts apart from the architecture and output folder.
- G6: passed. The largest difference in mean validation Dice from the U-Net counterpart is 0.012 (limit 0.10).

Mean validation lesion Dice (fold 0, 3 seeds, 72 images), descriptive only:

| Regime | AU-ReLU | AU-FReLU | AU-SAGA |
|---|---|---|---|
| Clean | 0.718 | 0.746 | 0.734 |
| Mild | 0.724 | 0.745 | 0.746 |

Seed SD is 0.003 to 0.028, which is as large as most differences. No setting was changed on the basis of these values.

Decisions:
1. The fourth arm AU-SAGA-k1 is included in Stage 2. Condition of Section 4 met: A3 Stage 2 (test, 2026-12-19) found SAGA better than the 1x1 variant by +0.018 clean and +0.034 mild, with intervals excluding zero (protocol A3, Stage 2 result). Stage 2 therefore has 120 runs.
2. The k1 arm gets the same gates as the other arms. Architecture gates G1, G3 and G4 were checked on 2026-12-19 on a small CPU network: forced-to-one equals the plain k1 network, 20 SAGA layers recorded, no randomization gaps, attention maps produced. Parameters at full size 9,144,752 (9,013,700 without attention). A Stage 1 for this arm (6 runs: fold 0, 3 seeds, 2 regimes, `--no_test`) is run first for G2, G5 and G6, with the same rules and the same reference (the U-Net counterpart `saga_k1` has no fold 0 run on validation outside A3 Stage 1, which supplies it).
3. The sign-off file `study_A4/STAGE1_SIGNED_OFF` is created only after the k1 Stage 1 has passed G2, G5 and G6. If it fails, the arm is dropped from Stage 2 and the failure is reported.
4. The Stage 2 scoring (A4.2) applies to the arms present. Comparisons of AU-SAGA with AU-SAGA-k1 are added as a descriptive row (SAGA minus k1, E1 method), with no decision rule. They do not change S1 to S5.
5. Stage 2 uses MAX_PARALLEL 4 on the RTX 6000 Ada nodes, as in Stage 1.
6. Code changes made for the k1 arm (2026-12-19, before any k1 run): `stage1_check_A4.py` reads the reference runs of the k1 arm from the A3 Stage 1 folder and writes its outputs with a suffix (`stage1_validation_au_saga_k1.csv`, `stage1_gates_au_saga_k1.json`). `score_A4.py` takes the U-Net counterpart of the k1 arm from `study_A3_stage2`, adds the k1 arm to the default arms, and reports SAGA minus k1 as a descriptive row outside the Holm family. Syntax checked. The k1 Stage 1 is submitted with `ARMS=au_saga_k1 bash submit_A4.sh stage1`, and its check with `ARMS=au_saga_k1 bash submit_A4.sh check1`.
7. k1 Stage 1 result (2026-12-19, validation images of fold 0, 6 runs, SLURM array 17596, check job 17602): G2 passed (smallest SD over images of a gate's mean coefficient 0.028, limit 0.01). G5 passed. G6 passed (largest difference from the U-Net counterpart 0.016, limit 0.10). Mean validation lesion Dice 0.709 (clean) and 0.719 (mild), against 0.721 and 0.702 for the A3 U-Net counterpart. Descriptive only. All conditions of decision 3 are met, so `study_A4/STAGE1_SIGNED_OFF` was created and Stage 2 (120 runs, four arms) was submitted. Stage 2 uses `TIME_TRAIN` 08:00:00 per run because each run also performs the attribution analyses, and 4 arrays tasks at a time on the RTX 6000 Ada nodes.

### A4.3 Stage 2 result (2026-12-20)
Runs: 120 test runs (4 arms x 2 regimes x 5 folds x 3 seeds), RTX 6000 Ada throughout, SLURM array 17604 (runs 1 to 16) and worker jobs 17634 and 17638 (runs 17 to 120). All 120 exited with code 0, none has a FAILED marker, and each has all eight analysis steps. Scoring ran once with `score_A4.py --gate_values` (log `study_A4/score_A4_run2.log`). An earlier attempt (`score_A4_run1.log`) stopped at the inventory check and produced no result. Cause: the inventory required an analysis folder for the U-Net `saga_k1` runs of A3 Stage 2, which hold per-image test results only. The check was relaxed for that one arm (backup `score_A4.py.before_k1_inventory_fix`). No number, run or rule changed. Output: `study_A4/results/` (aggregate files copied to `A4_results/`).

Verdicts (rules of A4 Section 6, applied as written):
- S1 (AU-SAGA and AU-FReLU not different): replicated. E1 differences +0.0016 [-0.0106, +0.0141] clean and -0.0014 [-0.0139, +0.0111] mild. The 90% intervals lie inside +-0.02 in both regimes, so equivalence also holds.
- S2 (clean gain over ReLU with an interval including zero, mild gain excluding zero): not replicated. The pattern is the reverse of the U-Net. AU-SAGA minus AU-ReLU is +0.0244 [+0.0093, +0.0394] clean (Holm p 1.2e-5) and +0.0103 [-0.0058, +0.0258] mild (Holm p 0.055). The sign is positive in both regimes. The rule tests the pattern across regimes, so the verdict stands.
- S3 (shallow-layer gates stay near their start with small spread): not replicated. 14 of 16 shallow layer-regime cells meet the rule. The two that fail are the last decoder activation (`up4.conv.act2`) in both regimes, with mean gate 0.81 (inside the range) and standard deviation 0.21 against a limit of 0.1.
- S4 (GEA-mid beats the Sobel and random controls): replicated, 24 of 24 comparisons, blur baseline.
- S5 (full-layer randomization removes GEA, segmentation task): replicated. Final-step mean Spearman 0.125 clean and 0.136 mild (classification 0.153 and 0.118).

Endpoints inside the Attention U-Net (test split, 386 lesion images, 3 seeds, 95% intervals, positive favours the first arm):
- E1, AU-SAGA minus AU-ReLU: +0.0244 clean, +0.0103 mild (above). Minus AU-FReLU: see S1. Minus AU-SAGA-k1 (1x1 control, outside the Holm family): +0.0306 [+0.0140, +0.0472] clean and +0.0385 [+0.0171, +0.0614] mild.
- E2 (mean Dice drop over speckle levels above zero): every interval includes zero. AU-SAGA minus AU-ReLU -0.0139 [-0.0842, +0.0869] clean and -0.0151 [-0.0538, +0.0154] mild. Minus AU-FReLU -0.0067 and +0.0014. Minus AU-SAGA-k1 -0.0409 and +0.0409. The mild comparison with AU-ReLU has Holm p 0.0084, but the interval includes zero and the interval decides. The clean E2 advantage seen in the U-Net (+0.051) did not appear here. The intervals are wide, so this is not evidence of absence.
- Architecture, descriptive (Attention U-Net minus U-Net, Dice): ReLU +0.0007 clean and +0.0063 mild, FReLU +0.0005 and +0.0020, SAGA +0.0107 and -0.0020, k1 -0.0015 and -0.0067. All intervals include zero.

Q2 (GEA-mid against the attention-gate map, margin 0.02, 24 measure comparisons per baseline):
- Against the mean of the four gates (`ag`), blur baseline: GEA better 22, inconclusive 2 (mild, classification, AUROC and top-k IoU), attention gate better 0. Mean baseline: GEA better 19, non-inferior 2, inconclusive 2, attention gate better 1. Against the finest gate (`ag_fine`): GEA better in 24 of 24 for both baselines.
- Against Grad-CAM (pre-specified comparator), blur baseline: Grad-CAM better 11, GEA better 5, GEA non-inferior 3, inconclusive 5. Mean baseline: Grad-CAM better 15, GEA better 3, non-inferior 3, inconclusive 3. In the Attention U-Net Grad-CAM therefore matches or exceeds GEA on most measures, so GEA has no advantage over Grad-CAM here.

Other results. False detection on normal images (area above 0.1% of the image, mean over runs): AU-ReLU 0.329 clean and 0.303 mild, AU-FReLU 0.279 and 0.317, AU-SAGA 0.321 and 0.364, AU-SAGA-k1 0.255 and 0.337. The attention-gate model does not lower the SAGA rate. Parameters: 8,226,736 (ReLU), 8,261,936 (FReLU), 9,170,352 (SAGA), 9,144,752 (k1). The tables `dice_by_class.csv`, `failure_ten_worst_saga_vs_frelu.csv` and `normal_tissue_rate.csv` are in `A4_results/` and have not yet been read for the manuscript.

Reading, within the limits of this protocol. Replicated: SAGA and FReLU are equivalent, GEA beats the Sobel and random controls, full-layer randomization removes GEA, and the 3x3 spatial operator beats the 1x1 control in both regimes. Not replicated: the regime pattern of the SAGA gain over ReLU (the gain is present but larger after clean training), the near-constant gate in every shallow layer, and the E2 advantage. GEA is clearly better than the attention-gate maps and not better than Grad-CAM. Limits: one dataset, three seeds, patient identifiers unavailable (duplicate-aware grouping only), and one attention-gate design with one gating-signal definition (A4 Section 4). No claim in the manuscript has been changed yet.

### A4.4 Post hoc control: gate-free gate-effect attribution (2026-12-20, written before the control is run)
Reason. The manuscript question is whether the gate of SAGA gives an attribution that explains how the gate influences the network. GEA uses the gate effect E = G * ReLU(T - X). If the gate values are close to constant, the map computed with G replaced by one (E1 = ReLU(T - X)) may be the same map, and then the attribution would come from the operator effect and not from the gate. This control was not part of the main protocol or of A4, so it is post hoc and will be labelled so wherever it is reported.

Definition. On every trained SAGA network (U-Net `saga` and Attention U-Net `au_saga`, clean and mild regimes, 5 folds x 3 seeds, 60 checkpoints) and the same test images, the forward pass and the gradients dscore/dout are unchanged. Only the effect term differs: gate-free GEA is A1_l = ReLU(sum_c E1_{l,c} * dscore/dout_{l,c}) with E1 = (out - x) / G = ReLU(T - X). The layer averaging, upsampling, smoothing and normalisation are those of GEA. Variants: full-layer (`gea_g1`) and mid-layer (`gea_g1_mid`, the primary variant of the main study, stride 4) next to `gea` and `gea_mid`. The control does not touch the network, so it does not test an alternative network (FReLU networks cannot be read by the gate tap and are not part of this control).

Measures and subsets: those of A4 Section 5 for localization (AUROC, pointing game, mass ratio, top-k IoU, all test lesion images, segmentation and classification tasks) and faithfulness (insertion and deletion gain, blur baseline only, 30 randomly chosen test images per run, K = 10). In addition, per image, the Spearman rank correlation between the GEA map and the gate-free map.

Decision rules (set now). For each measure the paired difference GEA minus gate-free GEA is computed per image and seed and summarised with the two-level bootstrap (images x seeds, 2000 resamples) of the main study. Verdicts per measure: "gate adds" if the 95% interval lies above zero, "gate-free better" if it lies below zero, "equivalent" if the 90% interval lies inside +-0.02 (for mass ratio, inside +-2% of the mean GEA value), otherwise "inconclusive". Overall reading: if the large majority of measures are equivalent and the mean rank correlation is at least 0.95, the attribution does not depend on the gate and the paper says so. If most measures show "gate adds", the gate carries the attribution. Mixed outcomes are reported as mixed. No result changes the primary analysis of A4.
Code: `code_GF` on the server (copy of `code_A4` with `gates.py` extended by the gate-free variants and a new script `gate_free_control.py`). Results: `study_GF/`.

### A4.5 Post hoc test: channel ablation in the order of attribution (2026-12-20, written before the test is run)
Question. Does the channel-level gate-effect attribution identify the channels of the SAGA layers on which the segmentation decision depends? This is a causal check of the layer-level reading of GEA. It does not test whether the gate directs the network, and it cannot show that the network takes a correct path. The test is post hoc and is labelled so wherever it is reported.

Models and images. The 60 SAGA checkpoints of A4.4 (U-Net `saga` and Attention U-Net `au_saga`, clean and mild, 5 folds x 3 seeds). Per checkpoint, 40 test lesion images chosen by the stratified random rule of the main study (seed 1).

Channel scores, from one forward and one backward pass of the segmentation score s (the sum of the foreground logits, as in GEA). For every SAGA layer l that influences s and every channel c: GEA channel score = sum over positions of E_{l,c} * ds/dout_{l,c} (signed, E = out - x). Gate-free score: the same with E replaced by E/G. Effect-magnitude score: mean of |E|. Grad-CAM-style score: mean over positions of ds/dout times the mean of out. All channels of all such layers form one pool, and each score ranks the pool in descending order (largest positive first, per image).

Ablation. For a chosen set of (layer, channel) pairs, the SAGA effect of that channel is removed (output set to the layer input, out_c = x_c), so the activation acts as the identity on that channel. The rest of the network is unchanged. The set is the top k percent of the ranked pool, with k in {1, 2, 5, 10, 20}. Primary k: 5 percent. Orders: GEA, gate-free GEA, Grad-CAM-style, effect magnitude, the reverse of the GEA order (the lowest-ranked channels, a negative control), and random sets (mean of 5 draws per image and k). Outcome: lesion Dice against the ground-truth mask after ablation, and the Dice drop from the unablated model. Sanity checks inside the run: an empty set reproduces the unablated logits exactly.

Decision rules (set now). Paired per image and seed, two-level bootstrap (images x seeds, 2000 resamples). For each order, excess drop = (drop of the order) - (drop of random sets).
- "GEA ranking is informative" if the 95% interval of the GEA excess drop is above zero at k = 5 percent and at four of the five k values, in the set under consideration.
- GEA against another order at k = 5 percent: "GEA better" if the 95% interval of (drop of GEA - drop of the other) is above zero, "other better" if below zero, "equivalent" if the 90% interval lies inside +-0.02 Dice, otherwise "inconclusive".
- The reverse order is expected to give an excess drop of zero or below. If it is above zero, the ranking is not informative about channel importance in either direction, and this is reported.
All four sets (two architectures, two regimes) are reported separately, with no pooled claim.
Interpretation limits: ablating a channel's effect is not the same as switching off a neuron, and the identity replacement may itself change the output. Channel scores are first-order and per image. Results are not applied to the gate itself.
Code: `channel_ablation.py` and `score_CA.py` in `code_GF`. Results: `study_GF/ablation/` and `study_GF/results_CA/`.

### A4.5.1 Changes to A4.5 made after a two-image trial, before the test run (2026-12-20)
A trial of the code on one checkpoint (Attention U-Net, mild regime, fold 0, seed 0) with two test lesion images, run only to check the code, showed two design problems. No conclusion was drawn from it and the trial output was deleted.
1. Ceiling. Ablating the top 2 percent of the GEA order already removed the lesion prediction on both images (Dice drop 0.67 at 2, 5, 10 and 20 percent). The k grid is replaced by k in {0.1, 0.25, 0.5, 1, 2, 5} percent of the pool (the pool has 2,944 channels in the Attention U-Net trial, so 3, 7, 15, 29, 59 and 147 channels). The primary k is 1 percent. "Four of the five k values" in the rule for "GEA ranking is informative" becomes "four of the six k values".
2. Negative control. The reverse of the signed GEA order selects the most negative scores, which are also strongly involved in the output (the trial showed a Dice drop of 0.46 at 5 percent). It is not a "least important" control. The negative control is now the order of smallest absolute GEA channel score (`gea_small`), expected to give an excess drop of about zero. Equivalence to random within +-0.02 Dice at k = 1 percent is the expected outcome and is reported. The reverse order stays in the output as a descriptive column and is not used in any rule.
All other parts of A4.5 are unchanged. The trial used test images of the checkpoint, so these two design changes are the only use made of them.

### A4.4 Result: gate-free GEA control (2026-12-20, post hoc, scored once with `score_GF.py`)
All 60 checkpoints ran (4 sets x 15 runs, SLURM job 17639, exit code 0). Output: `study_GF/results/` (copies in `GF_results/`). Per set, 386 lesion images x 3 seeds (localization) and 30 images per run (faithfulness).

Rank correlation between GEA and gate-free GEA per image (mean over images, per set, minimum in brackets): segmentation, full-layer 0.9998 in all four sets (0.991 to 0.994), segmentation, mid-layer 0.9994 to 0.9995 (0.980 to 0.983), classification, mid-layer 0.9993 to 0.9994 (0.991 to 0.996), classification, full-layer 0.972 to 0.975 (0.842 to 0.869). The share of images with a correlation of at least 0.95 is 1.00 everywhere except classification full-layer (0.86 to 0.91).

Paired differences (GEA minus gate-free GEA) over 6 measures x 2 tasks x 2 variants x 4 sets = 96 comparisons, verdicts by the rule of A4.4: equivalent 50, gate adds 19, gate-free better 15, inconclusive 12. By the pre-set reading the outcome is mixed. "Equivalent" is 52 percent, which is not a large majority, and "gate adds" is not the majority. Effect sizes: the 34 non-equivalent comparisons have mean differences between -0.029 and +0.026 on AUROC, IoU and gain scales (mostly below 0.01). The largest are on mass ratio, +0.09 to +0.12 in the full-layer classification map (against a mass ratio of about 2 to 3) and +0.07 in two segmentation mid-layer sets, and one of -0.029. The pointing game is mostly inconclusive (11 of 16 comparisons), as expected for a binary measure.

Reading, within the limits of the test. The gate changes the map very little: the rank correlation exceeds 0.99 for segmentation and for mid-layer maps, and the localization and faithfulness differences are mostly equivalent or small in both directions. The one place with a visible difference is the full-layer classification map (correlation 0.97). A possible reason is that the gate varies more in the last decoder layer (S3, standard deviation 0.21), but this was not tested. GEA is therefore best described as a gradient-times-effect map of the operator (ReLU(T - X)) with a small gate weighting, and not as an attribution that depends on the gate. Limits: SAGA networks only (the control does not use a network trained without the gate), the gradients come from the SAGA network, and the margin 0.02 is not calibrated to a clinical or perceptual threshold. This does not change the primary analyses of A4.

### A4.5 Result: channel ablation (2026-12-20, post hoc, scored once with `score_CA.py`)
All 60 checkpoints ran (4 sets x 15 runs, 40 test lesion images each, SLURM job 17642, exit code 0). Output: `study_GF/results_CA/` (copies in `CA_results/`). Pool: 2,944 channels per Attention U-Net model. Primary k: 1 percent (29 channels).

Mean Dice drop at k = 1 percent (before ablation Dice minus after), by ranking order and set:
- GEA: 0.592 (Attention U-Net, clean), 0.587 (Attention U-Net, mild), 0.609 (U-Net, clean), 0.602 (U-Net, mild).
- Gate-free GEA: 0.578, 0.562, 0.605, 0.603.
- Grad-CAM-style score: 0.111, 0.116, 0.107, 0.094. Effect magnitude: 0.069, 0.056, 0.086, 0.082.
- Smallest absolute GEA score (negative control): 0.000, 0.000, -0.000, -0.000. Reverse order (most negative scores, descriptive only): 0.082, 0.075, 0.088, 0.092.

Rule outcomes (A4.5 and A4.5.1):
- "GEA ranking is informative": met in all four sets. The excess drop over random sets has a 95% interval above zero at all six k values in every set.
- Negative control: the excess drop of the smallest-score order is -0.002 to -0.005, and its 90% interval lies inside +-0.02 Dice in all four sets (equivalent to random, as expected).
- GEA against the other orders at k = 1 percent (drop of GEA minus drop of the other, 95% interval): against the Grad-CAM-style score +0.47 to +0.51 (GEA better in all four sets), against effect magnitude +0.52 to +0.53 (GEA better in all four sets). Against gate-free GEA: equivalent in U-Net clean (+0.004) and U-Net mild (-0.001), inconclusive in Attention U-Net clean (+0.014, -0.001 to +0.028), GEA better in Attention U-Net mild (+0.025, +0.009 to +0.047).

Reading, within the limits of the test. Removing the activation effect of the few channels ranked highest by GEA removes the lesion prediction, while removing the same number of random or lowest-ranked channels changes almost nothing. So the channel scores identify channels on which the decision depends in a causal sense, much better than rankings that use only the gradient and activation (Grad-CAM-style) or only the effect size. The gate-free ranking does as well, so this is not evidence for the gate. Limits. (1) The channel score is a first-order estimate of the score change from removing the effect, and the ablation removes exactly that effect, so the test is close to a check of the first-order approximation and not independent evidence of how the network reasons. (2) The Grad-CAM-style score is the author's per-channel construction on the SAGA layers and is not Grad-CAM as published, so the comparison does not show that GEA beats Grad-CAM. (3) A large Dice drop shows dependence, not that the network follows a correct path. (4) Ablation by identity replacement may itself change the output. The primary analyses of A4 are not changed.

## A4.6 Protocol: effect attribution on FReLU networks (written 2026-12-20, before any code change or run; post hoc study)

Status. This study is post hoc. The FReLU networks were trained before the question was asked, and the question follows from A4.4 and A4.5. Nothing in A4.6 changes S1 to S5, E1, E2 or any earlier verdict. Training is not repeated.

### A4.6.1 Question and claim to be tested
In a FReLU network the gate is fixed to one, so GEA reduces to the gradient-times-effect map with effect E = out - x = ReLU(T - x). A4.4 showed that on SAGA networks removing the gate from the map leaves it almost unchanged. The question is whether the same effect attribution is valid on networks that were trained without any gate. If it is, the attribution is a property of the FReLU-type operator, and the gate is not needed to obtain it.

Name used in this addendum: "effect attribution" (EA) for the map computed on FReLU networks, and GEA for the map on SAGA networks. The formula is the same (A_l = ReLU(sum over channels of E_l times d s / d out_l), s = sum of foreground logits for segmentation or the class logit for classification, variants full-layer `gea` and mid-layer `gea_mid`, stride 4).

### A4.6.2 Material
- Models: the 60 FReLU checkpoints (U-Net `frelu` in `study/runs/busi/frelu` and `study_0.025/runs/busi/frelu`, Attention U-Net `au_frelu` in `study_A4/reg0.0/runs/busi/au_frelu` and `study_A4/reg0.025/runs/busi/au_frelu`), 5 folds x 3 seeds each. Four sets: `unet_clean`, `unet_mild`, `au_clean`, `au_mild`.
- Reference models: the 60 SAGA checkpoints already used in A4.4 and A4.5 (same four sets), so that every comparison between the two activations uses the same folds, seeds and test images.
- Images and subsets: the same as A4.4 (all test lesion images for localization, 30 random images per run for faithfulness with the blur baseline and K = 10, selected by the same function and seed) and A4.5 (40 stratified random test lesion images per checkpoint, seed 1).
- One code path: all maps for both activations (EA or GEA mid and full, Grad-CAM, saliency, Sobel, local variance, random) are recomputed in the new script with the same functions. Saved maps from the main study are not used, so every arm goes through the same clipping and data-type handling. Saved results of A4.4 and A4.5 are used only for the reproducibility check G1.
- Code: `code_GF` copy with a tap extension. GateTap is extended to FReLU modules, recording x and out, and setting the gate to a tensor of ones. The SAGA path is not changed. No new training.

### A4.6.3 Assumption gates (run first, stop on failure, report the failure)
- G1, SAGA reproduction. On one SAGA checkpoint per set and 3 images, the new script must reproduce the saved GEA localization values of A4.4 (same variant, same image) with an absolute difference below 1e-4, and the channel-ablation drops of A4.5 (GEA order, k = 1 percent) exactly. If not, the new code path differs from the old one and no FReLU result is produced.
- G2, FReLU tap. On each FReLU set (one checkpoint, 3 images): the tapped logits equal the untapped logits exactly, E = out - x has minimum above -1e-6, and out equals max(x, T) to within 1e-5. If not, stop.
- G3, empty ablation. On each FReLU set, an empty channel set reproduces the logits exactly (as in A4.5).
- G4, non-degenerate map. The EA map must not be constant on the first 20 images of the first run (SD over pixels above 1e-8 on at least 90 percent of images). If degenerate, EA is reported as degenerate and the study stops there.
Gate failures are reported with the numbers, and no test results are produced after a failure.

### A4.6.4 Outcomes and decision rules
Estimation follows A4.4 and A4.5: two-level bootstrap (images x seeds, 2000 resamples), 95 percent interval for "better" and "worse", 90 percent interval with margin 0.02 (the unit of the measure) for "equivalent". Every set is reported separately. No pooled claim, no Holm across these outcomes (the study is exploratory, and uncorrected intervals are labelled as such).

F1, validity of EA on FReLU networks. For each architecture and regime, EA-mid against the Sobel and random controls on the 12 comparisons of S4 (localization AUROC, deletion AUC, insertion AUC, segmentation and classification, blur baseline), 24 per architecture. "Valid" if the lower 95 percent bound is above zero in all 24. Otherwise the number better, inconclusive and worse is reported, and the statement is "partly valid".

F2, model dependence of EA. Full-layer EA after cascading weight randomization, segmentation task, final-step mean Spearman correlation with the trained-model map. "Passes" if below 0.3 in both regimes (as S5). The randomization procedure is the one of the A4 code (`rerun_sanity.py` or the equivalent function in `evaluate.py`), imported and not rewritten. If that function cannot be called for FReLU layers without changes to its logic, the change is written as an addendum before the run.

F3, comparison with Grad-CAM on the same network. As Q2: EA-mid against Grad-CAM on the 24 measure comparisons per architecture, blur baseline, non-inferiority margin 0.02, with the categories better, non-inferior, inconclusive and worse. This is a description and is not tied to a verdict. The result is expected to resemble Q2 for SAGA, and a difference of the counts is reported without a rule.

F4, EA on FReLU against GEA on SAGA. For each measure of F1 and F3 (EA-mid minus GEA-mid, same images, per-image differences, images x seeds bootstrap) the verdict is equivalent, EA better, GEA better or inconclusive. Different networks are compared, so this is a comparison of the two attribution methods in their own networks, not of a map on one network. "The attribution does not need the gate" is supported if at least 80 percent of comparisons are equivalent or EA better in each architecture, and not supported otherwise (the counts are reported).

F5, channel ablation on FReLU networks. As A4.5 with the same orders (EA, Grad-CAM-style, effect magnitude, smallest absolute score as negative control, random) and the same k grid (0.1, 0.25, 0.5, 1, 2, 5 percent of the pool, primary 1 percent). The gate-free order is identical to EA for FReLU and is not repeated. Rules: "EA ranking informative" if the 95 percent interval of the excess drop over random lies above zero at 1 percent and at four of the six k values. EA against the other orders at 1 percent: better, worse, equivalent (90 percent interval inside +-0.02 Dice) or inconclusive. EA drop against GEA drop (SAGA, A4.5) at 1 percent, per set: "equivalent" if the 90 percent interval of the difference lies inside +-0.05 Dice drop (margin set here, before the run, as less than a tenth of the mean drop of about 0.6 and not calibrated to a clinical threshold), otherwise EA higher, GEA higher or inconclusive.

Summary rule for the paper. "The effect attribution is obtained without a gate" is stated if F1 is valid, F2 passes and F5 is informative in all four sets, with F4 supported. If any one of these fails, the paper states which one and reports the extension as partial. Any outcome is reported.

### A4.6.5 Output and archiving
Per-run CSVs go to `study_GF/frelu/<set>/fold*_seed*/` (localization, faithfulness, rank correlation with the sanity step, channel ablation) with `done.json`. Scoring by a script written and frozen before the run, executed once, with results in `study_GF/results_FR/` and copies in `FR_results/`. The scoring script is added as A4.7 before the runs start, with the dry-run on the A4.4 and A4.5 outputs.

### A4.6.6 Limits stated in advance
(1) The FReLU and SAGA networks are different networks, so F4 compares methods across training runs and includes training-run variation. (2) The Grad-CAM-style channel score is the author's per-channel construction. (3) The channel ablation removes the quantity that EA estimates, so F5 is partly circular, as in A4.5. (4) Two architectures, one dataset, three seeds. (5) The margin 0.05 in F5 and the 80 percent rule in F4 are chosen here without calibration.

### A4.6.7 Cost and order of work
Estimated 3 to 4 GPU-hours on the RTX 6000 Ada (not measured): 60 FReLU and 60 SAGA checkpoints for maps and controls, and 60 FReLU checkpoints for the ablation. Order: (1) tap extension and gates G1 to G4 on three checkpoints, (2) scoring script as A4.7, (3) submit the array, (4) score once, (5) result addendum. Gate results are written before the full run.

### A4.6.8 Gate results G1 to G4 (2026-12-20, SLURM job 17647, RTX 6000 Ada, exit code 0, code in `code_GF`: `gates_FR.py`, `check_FR.py`, `channel_ablation_fr.py`)
One checkpoint per set (fold 0, seed 0), results in `study_GF/frelu_gates/`.
- G1a passed in all four sets. SAGA localization values (gea and gea_mid, segmentation and classification, 3 images, 48 values per set) differ from the saved A4.4 values by at most 1.0e-5 to 5.1e-5 (limit 1e-4).
- G1b: the SAGA channel ablation with the new script matches A4.5 exactly for every order except the negative control. In all four sets the mean drops at k = 1 percent are identical to four decimals for GEA, gate-free GEA, Grad-CAM-style, effect magnitude, reverse and random. Only the smallest-absolute-score order (`gea_small`) differs, in 19 of 10,560 rows (4, 5, 6 and 4 per set), with the largest difference 0.012 Dice in one image. The cause is not verified. A likely cause is that scores near zero have an unstable order under GPU floating-point differences. The rule of A4.6.3 required an exact match of the GEA order at k = 1 percent, which holds. The rule is amended here: for `gea_small` an exact match is not required, and its mean drop must agree with A4.5 to within 0.001 (it does, difference at most 0.0001). The negative control keeps its A4.5 role.
- G2 passed in all four sets. 20 FReLU layers were tapped. The tapped logits equal the untapped logits exactly, out equals max(x, T) exactly, and the minimum of out - x is 0.0.
- G3 passed. An empty ablation set reproduces the logits exactly for FReLU checkpoints in all four sets (difference 0.0).
- G4 passed. The mid-layer effect map is not constant on 20 of 20 images in every set.
No full-run result has been produced. The main script `frelu_study.py` (localization, faithfulness, weight randomization) was not part of the gate job and is smoke-tested separately before the scoring script (A4.7) is written.

## A4.7 Frozen scoring and run plan for the FReLU study (2026-12-20, written before any run of the study)

### A4.7.1 Files frozen
`score_FR.py` (SHA-256 begins 4fcfc011005d138e), `frelu_study.py` (ed7ce365fa01c91494d4aca1cb9972cbd09afbfaa007fc17aa25123925ef6270), `channel_ablation_fr.py` (9f957d70...), `gates_FR.py` (7fa80a0a...), all in `code_GF` on the server and in `code_GF_slurm` locally. Any change after this point is a numbered addendum.

### A4.7.2 Run plan
1. Maps and controls: `frelu_study.py` for act = frelu and act = saga, four sets each, 15 runs per set (120 checkpoints), default settings (all test lesion images for localization, 30 images for faithfulness with the blur baseline, 30 images and 3 draws for the randomization check, variants gea, gea_mid, gradcam, saliency, sobel, localvar, random).
2. Channel ablation: `channel_ablation_fr.py --act frelu`, four sets, 15 runs each (60 checkpoints), 40 images per checkpoint, same k grid as A4.5. The SAGA reference is the saved A4.5 output (`study_GF/ablation`), not rerun.
3. Scoring: `score_FR.py`, once, after all 120 and 60 runs have finished. It stops with an error if a set has fewer than 15 runs, unless `--allow_partial` is used, which is for dry runs only.

### A4.7.3 What the script computes (as in A4.6.4)
- F1: EA-mid against Sobel and random, 12 comparisons per set (localization AUROC, insertion AUC and deletion AUC, segmentation and classification), blur baseline, "valid" if the lower 95% bound is above zero in every comparison of all sets.
- F2: final-step mean Spearman of full-layer EA, segmentation, per set. Pass if below 0.3. The classification value and the SAGA values are reported beside it.
- F3: EA-mid against Grad-CAM, six measures (AUROC, pointing, mass ratio, top-k IoU, insertion gain, deletion gain) times two tasks per set, with the A4 Q2 categories (EA better, EA non-inferior within 0.02, other better, inconclusive). No verdict rule.
- F4: EA-mid (FReLU networks) minus GEA-mid (SAGA networks), same image ids and seeds, 16 measures per set (the six of F3 plus insertion AUC and deletion AUC, segmentation and classification, 32 per architecture). Verdicts: EA better (lower 95% bound above 0), other better, equivalent (90% interval inside +-0.02, in the unit of the measure), inconclusive. Supported if at least 80 percent are equivalent or EA better in each architecture. Note stated in advance: the mass ratio has a scale of about 2 to 3, so +-0.02 is a strict margin for it, which makes "equivalent" less likely for that measure.
- F5: excess drop of the EA order over random at six k values (informative if the 95% lower bound exceeds zero at k = 1 percent and at four of six values), EA order against effect magnitude and Grad-CAM-style order at k = 1 percent, negative control and reverse order as in A4.5, and EA drop minus GEA drop of SAGA (A4.5) at k = 1 percent with the margin 0.05 (equivalent if the 90% interval lies inside it, otherwise EA higher, GEA higher or inconclusive by the 95% interval).
- Summary: "claim supported" only if F1 is valid and F2 passes and F5 is informative in all four sets and F4 is supported in both architectures. Otherwise the paper states which part failed.
Outputs: `study_GF/results_FR/` (F1, F2, F3, F4, F5 tables, inventory, `verdicts_FR.json`).

### A4.7.4 Dry run
The script was run on mock data made from the A4 SAGA outputs of the Attention U-Net (both regimes standing in for FReLU and SAGA, and the A4.5 ablation standing in for the FReLU ablation). It reproduced the published values: F1 12 of 12 per set (24 of 24 as in S4), F2 0.125 and 0.136 (as S5), F3 11 other better, 5 EA better, 3 non-inferior, 5 inconclusive (as the Grad-CAM row of Q2, blur baseline), F4 all 32 equivalent and the F5 difference to SAGA equivalent (identical inputs, as expected), F5 informative in both regimes. The dry run used no FReLU output. The mock data were deleted, and the dry run changed no rule.

### A4.7.5 Known limits of the script
(1) The F4 pairing is by image id and seed across different networks, so it includes training-run variation. (2) The U-Net sets were not dry-run, only the Attention U-Net sets. The code path is the same for both architectures. (3) The summary rule looks across the four sets given on the command line, and a dry run on two sets is not a result.


## A4.8 Result of the FReLU extension (2026-12-20)

Status: scored once with the frozen `score_FR.py` (SHA-256 begins 4fcfc011005d138e, unchanged from A4.7). Job 17650 finished all 12 tasks with exit code 0 and no tracebacks. Each of the 12 sets (four map sets for FReLU, four for SAGA, four ablation sets for FReLU) holds 15 runs. Aggregate tables are copied to `FR_results/`. No rule was changed after scoring.

### Outcomes

- F1 (EA-mid against Sobel and random, 12 comparisons per set): 12 of 12 in U-Net clean, U-Net mild and AU clean. 11 of 12 in AU mild, so F1 is not valid there. The failed comparison is insertion AUC against Sobel in segmentation (difference +0.019, 95% interval -0.0003 to +0.036).
- F2 (final-step Spearman after cascading weight randomization, segmentation): U-Net -0.159 (clean) and -0.155 (mild). Attention U-Net -0.115 (clean) and -0.112 (mild). The rule (below 0.3) passes in both architectures.
- F3 (EA-mid against Grad-CAM, 24 comparisons per architecture): U-Net, 8 EA better, 8 other better, 4 non-inferior, 4 inconclusive. Attention U-Net, 9 EA better, 8 other better, 1 non-inferior, 6 inconclusive. No consistent advantage in either direction.
- F4 (EA-mid on FReLU against GEA-mid on SAGA, 32 comparisons per architecture): U-Net, 4 equivalent, 3 EA better, 1 other better, 24 inconclusive (22% equivalent or EA better). Attention U-Net, 3 equivalent, 1 EA better, 1 other better, 27 inconclusive (13%). The 80% rule is not met in either architecture. The EA-better entries are mass ratio (three sets, +0.55 to +0.78), top-k IoU (U-Net mild, +0.042). The other-better entries are classification AUROC (U-Net mild -0.020, AU mild -0.008).
- F5 (channel ablation on FReLU): informative at 6 of 6 k values in all four sets. EA-order drop at k = 1% is 0.656 (U-Net clean), 0.617 (U-Net mild), 0.654 (AU clean) and 0.643 (AU mild). The SAGA GEA drops are 0.609, 0.602, 0.592 and 0.587. The difference (EA minus GEA) is +0.047, +0.015, +0.062 and +0.056, and all four verdicts are inconclusive at the margin of 0.05.

### Summary rule (A4.6.4)

claim_supported = false. F1 fails in one set (AU mild), and F4 fails in both architectures. F2 and F5 pass.

### Reading

- The effect map computed on FReLU networks passes the controls on 47 of 48 comparisons, fails the weight-randomization check in no case, and is informative in the channel ablation. Attribution therefore works without a gate, in the sense of those checks.
- The pre-specified claim that the map on FReLU matches the map on SAGA was not established. Most of the 32 comparisons per architecture are inconclusive, so the data neither show equivalence nor a difference. The two activations are different trained networks, so the intervals include network-to-network variation.
- The mass ratio is higher with EA in three of four sets, and the channel-ablation drop is nominally higher with FReLU in all four sets. No measure shows SAGA better in a consistent direction. These are descriptive observations and do not replace the rule.
- The paper may say that gate-free networks also give an informative effect map. It may not say that the map is equivalent to the SAGA map.

### Limits

- The F4 intervals combine seed and fold variation of two separately trained networks, with a margin of ±0.02. Equivalence at this margin needs more precision than 15 runs per set gave.
- The ablation comparator and the circularity limit stated in A4.5 apply here too.
- Nothing here is a clinical claim.


## A4.9 Protocol: confirmation of the activation findings on a second dataset, BUS-UCLM (written 2026-12-20, before any training on BUS-UCLM)

Status: frozen when written. Changes are made only as numbered, dated sub-addenda. All outcomes are reported, including failures. The test folds are scored once.

### A4.9.1 Question and status

The findings so far come from one dataset, Curated BUSI. A4.9 asks whether the activation findings hold when the same networks are trained and tested on a second breast-ultrasound dataset. The questions are three.

- Does the learned gate add Dice over FReLU, which is SAGA with the gate fixed to one?
- Does a spatial activation (FReLU or SAGA) raise lesion Dice over ReLU?
- Does the 3x3 depthwise operator matter, compared with a 1x1 operator?

Status of the study. The rules below are fixed before any training on BUS-UCLM. The study is confirmatory with respect to the BUSI findings, but it is not blind to them. The same dataset was used earlier as a zero-shot external set for BUSI-trained models (exploratory, in the current manuscript). The question here is a different one, because the networks are trained and tested inside BUS-UCLM. No in-dataset BUS-UCLM result has been looked at.

### A4.9.2 Data

- Source: `/dist_home/siju/AFS/BUS-UCLM` (images, masks, `labels.csv`). Expected counts: 683 images (419 normal, 174 benign, 90 malignant), all 856 x 606 pixels, binary masks. The counts and the size are checked in gate G1.
- Lesion images (benign and malignant) number 264. Endpoints on lesion Dice use these images only, as in the BUSI study. The 419 normal images are used in training and in the normal-tissue analysis.
- Loader: the existing `load_busi` layout (images folder, `_mask` files, class from the file-name prefix). No code change to the loader is planned. Gate G1 confirms that the prefix classes agree with `labels.csv`.
- Preprocessing, image size (256), augmentation, speckle regimes and loss are those of the BUSI study. So are the optimiser, schedule, batch size (8), learning rate (3e-4), epochs (100), checkpoint rule and seeds (0, 1, 2). No setting is tuned on BUS-UCLM.
- Folds: five-fold StratifiedGroupKFold, split seed 0, duplicate-aware groups from the 256-bit difference hash at Hamming distance 32, and the same validation split rule as the BUSI study. The dataset has no patient identifiers in the stored files, so this grouping is the only leakage control. Serial frames of one patient can look different, so patient-level leakage cannot be excluded. The effective number of independent cases is therefore smaller than 683. The original publication reports 38 patients, to be verified against the source before the data statement is written.
- UDIAT and the other folders under `/dist_home/siju/test/Databases` hold no mask files and cannot serve for segmentation.

### A4.9.3 Arms and regimes

- U-Net: ReLU, FReLU, SAGA, SAGA-k1 (1x1 depthwise).
- Attention U-Net: AU-ReLU, AU-FReLU, AU-SAGA, AU-SAGA-k1.
- Regimes: clean (`aug_speckle` 0.0) and mild (0.025).
- Runs: 8 arms x 2 regimes x 5 folds x 3 seeds = 240.
- GPU: RTX 6000 Ada, as in all segmentation studies. At most two runs at a time on the two RTX 6000 GPUs of the master node. No other user's GPU is taken.

### A4.9.4 Assumption gates (run first, stop and report on failure)

- G1, data. Counts and image size match A4.9.2. Every benign or malignant image has a non-empty mask, and every normal image has an empty mask (exceptions are listed and counted). Prefix classes equal `labels.csv`.
- G2, split. With the hash threshold 32, the largest group holds at most 20 percent of the images (136), and every test fold holds at least 40 lesion images. If this fails, the failure is reported, and a different threshold needs a numbered addendum before any run.
- G3, overlap with BUSI. No BUS-UCLM image lies within Hamming distance 8 of a Curated BUSI image. The two datasets use the same stem pattern (for example `benign_id_N`), so identity of images is checked and not assumed.
- G4, pipeline. A script test confirms that all arms use the same data, folds, seeds, clipping, normalisation and metric code. It also confirms that `code_A4` and the `code_GF` additions are unchanged from the versions used for A4.3 and A4.8, with hashes recorded.
- G5, training fault check. One AU-ReLU run and one SAGA run (fold 0, seed 0, clean, validation images only) must reach a validation lesion Dice of at least 0.30. This is a fault check and not a selection rule. The same two runs give the run time, which is recorded in a sub-addendum.

### A4.9.5 Endpoints, decision rules and statistics

E1 is lesion Dice on the test lesion images of the five test folds, per run, as in the BUSI study. Differences are paired per image and seed, with the two-level bootstrap (images and seeds, 2000 resamples). Intervals are 95 percent, and 90 percent intervals are used for equivalence. The interval decides, and Wilcoxon p-values are shown next to it. The equivalence margin is plus or minus 0.02 Dice. Verdict labels: better (lower 95% bound above zero), worse (upper bound below zero), equivalent (90% interval inside the margin), inconclusive (none of these).

The unit of judgement is the cell, that is, one architecture in one regime. There are four cells. Holm correction is applied across the comparators SAGA minus ReLU and SAGA minus FReLU within each cell, and corrected and uncorrected results are both shown. SAGA minus SAGA-k1 lies outside the Holm family, as in A4.3.

Statements, each judged by the rule given:

- C1, the gate adds nothing over FReLU. Replicated if SAGA minus FReLU is equivalent in at least 3 of the 4 cells and is better in none. Contradicted if it is better in any cell. Otherwise undecided.
- C2, a spatial activation raises Dice over ReLU. Supported for SAGA if SAGA minus ReLU is better in at least 2 of the 4 cells and worse in none. Not supported if its point estimate is zero or negative in at least 2 cells. Otherwise partly supported. The same rule is applied to FReLU minus ReLU.
- C3, the 3x3 operator matters. Supported if SAGA minus SAGA-k1 is better in at least 3 of the 4 cells.
- C4, gate values (descriptive). The rule of S3 in A4.3 is applied to the shallow layers of the SAGA and AU-SAGA arms, and every cell is reported.
- C5, attribution controls. The rules of S4 and S5 in A4 Section 6 are applied to the SAGA and AU-SAGA arms. GEA-mid must beat the Sobel and random controls on all 12 comparisons per regime. The final-step full-layer correlation after randomization must be below 0.3.

Secondary outcomes, reported with intervals and no Holm correction:

- E2, the mean Dice drop over test-time speckle levels, as defined in the BUSI study.
- The false-detection rate on normal images (lesion area above 0.1 percent of the image), per arm, and the differences SAGA minus ReLU and SAGA minus FReLU. A lower rate for SAGA is supported only if the upper 95% bound of the difference is below zero. This dataset holds 419 normal images, so the question is better powered than in BUSI.
- Dice by class (benign and malignant) and the ten worst images of SAGA against FReLU, as descriptive failure analysis.

No pooled estimate across datasets is formed, because none was specified for two datasets. The BUSI and BUS-UCLM results are shown side by side, cell by cell.

### A4.9.6 What each result would mean for the paper

- C1 replicated and C3 supported: the statement that the gain follows the spatial operator and the gate adds nothing is made for two datasets.
- C1 contradicted in some cell: the statement is limited to BUSI, and the cell is reported as a dataset-dependent gate benefit.
- C2 not supported: the statement that a spatial activation helps is limited to BUSI, and the paper says so.
- C1 undecided: the paper reports the intervals and does not claim equivalence.

### A4.9.7 Analyses run per arm (to limit cost)

- All arms: training, test evaluation, test-time speckle (E2) and the normal-tissue rate.
- SAGA and AU-SAGA arms only: GEA maps and controls (C5), randomization, gate values (C4).
- The FReLU effect-attribution study of A4.6 is not repeated on BUS-UCLM.

### A4.9.8 Precision and limits stated in advance

- Sample size is convenience-based. The test set holds 264 lesion images against 386 in BUSI, so intervals are expected to be about 20 percent wider if the variance is the same. Equivalence within plus or minus 0.02 may therefore be out of reach, and the verdict would then be inconclusive. This is stated in advance and is not a reason to change the margin.
- Patient-level leakage cannot be excluded (A4.9.2). In-dataset Dice may be inflated. Differences between arms share the same splits, so they remain paired comparisons, but their generalisation to new patients is not shown.
- Normal images form 61 percent of the data (419 of 683), against 14 percent in Curated BUSI (64 of 450). The training mix differs, and the paper says so.
- Two datasets, two convolutional backbones, synthetic speckle in the robustness test, no reader study, no clinical claim.
- A third architecture is not part of this addendum. It needs a separate addendum.

### A4.9.9 Output, archiving and order of work

- Server folders: `study_UCLM` (runs, per-image files, logs) and `code_UCLM` (code copy and this protocol). Per-image results are saved so every table can be regenerated by a script. Aggregate CSVs are copied to `UCLM_results/` on the local machine. Image data stay on the server.
- Order: (1) write `score_UCLM.py` (adapted from `score_A4.py`) and the run scripts, dry-run the scorer on mock data, and freeze both with their hashes in sub-addendum A4.9.10 before any training. (2) Gates G1 to G4. (3) Fault and timing runs (G5), with the run time recorded. (4) Stage 2 on the test folds, once. (5) Score once, report every outcome, and write the result as a sub-addendum. (6) Update the outline.
- Backups of this protocol and of every script are made before any change.


### A4.9.10 Amendment 1: BUS-BRA becomes the primary second dataset (2026-12-20, before any training on BUS-UCLM or BUS-BRA)

Reason. A reviewer can fairly object that BUS-UCLM is little used and has no patient identifiers in the stored files. BUS-BRA is larger, has patient identifiers and official patient-level folds, and was released under an open licence. No training has been run on either dataset, so this amendment is made before any result exists. A4.9 stands except for the parts replaced below.

Replaced by this amendment: A4.9.2 (Data), gates G1 to G3 of A4.9.4, the normal-image secondary outcome of A4.9.5, and the folder names of A4.9.9. BUS-UCLM becomes an optional exploratory dataset, described in A4.9.10.8.

#### A4.9.10.1 Source and provenance

- Dataset: BUS-BRA, version 1.0, Zenodo record 7730709, published 2023-03-13, open access.
- Licence: CC BY 4.0 on the record. The `LICENSE.txt` inside the archive permits use and requires citation of the dataset article (Gomez-Flores, Gregorio-Calas and Pereira, Medical Physics, 2023, listed as "in revision" on the record). The final reference is verified before the manuscript is written.
- Download: 2026-12-20, `BUSBRA.zip`, 133,904,343 bytes, MD5 `94395b21049c12fd8973554ac93f1977` (equal to the value on the record). The archive is kept unchanged in `/dist_home/siju/AFS/BUS-BRA_raw`. The extracted copy is in the subfolder `x`. Image data stay on the server.

#### A4.9.10.2 Data as inspected on the day of download (before any training)

- 1,875 images from 1,064 patients (`Case` column). 811 patients have two images (left and right) and 253 have one.
- Pathology: 1,268 benign and 607 malignant. There are no normal images. Every image has a non-empty mask. Masks are boolean arrays of the same size as the image.
- Images are 8-bit grayscale PNG files of varying size (for example 275 x 370).
- Four devices: GE Logiq 7 (902 images), GE Logiq 5 (809), Toshiba Aplio 300 (139) and U-Systems (25).
- Official folds. The columns `K5B` (stratified by BI-RADS) and `K5P` (stratified by pathology) give five folds. In both, no patient appears in more than one fold. The `K5P` fold sizes are 376, 385, 366, 365 and 383 images, with 120 to 125 malignant images per fold.

#### A4.9.10.3 Folds and split

- Test folds: the official `K5P` folds. Fold k is the test set of fold k. This replaces the hash-based grouping of A4.9.2 for this dataset.
- Validation split: from the four other folds, StratifiedGroupKFold with five splits, seed 1, class labels from pathology and groups from `Case`. This follows the rule of the BUSI study, with the patient identifier in place of the hash group.
- This needs a small code change (groups and test folds read from a file). The change is written, tested and hashed before any training, and it is listed in sub-addendum A4.9.11. A regression test confirms that the BUSI splits are unchanged.

#### A4.9.10.4 Conversion

- A conversion script writes a new folder `/dist_home/siju/AFS/BUS-BRA` with `images/`, `masks/` and `folds.csv`. File stems are `benign_bus_0001-l` and `malignant_bus_0001-l`, and masks are `<stem>_mask.png`, so the existing loader reads the class from the prefix. The original archive is not changed.
- Class ids are those of the BUSI study (benign 1, malignant 2). Class 0 never occurs, so the classification head keeps three outputs and the classification task is benign against malignant.
- The loader resizes every image to 256 x 256 without keeping the aspect ratio, as for BUSI. The aspect ratios of the two datasets differ, and the paper says so.

#### A4.9.10.5 Design, endpoints and rules

- These are unchanged from A4.9: arms, regimes, seeds, training settings, endpoints E1 and E2, and the four cells. So are the margin of plus or minus 0.02, the verdict labels, the Holm family and statements C1 to C5.
- E1 is computed on all test images, because every image holds a lesion. The test folds together hold 1,875 lesion images against 386 in Curated BUSI. If the variance is the same, intervals should be about half as wide. Equivalence within the margin is therefore realistic, but it is not assumed.
- The normal-tissue rate and the false-detection rate on normal images cannot be computed on BUS-BRA and are dropped for this dataset. They remain in the BUS-UCLM design.
- Descriptive, without decision rules: Dice by pathology (benign and malignant) and by device. Devices with fewer than 100 images (U-Systems, 25 images) are listed and not interpreted. The ten worst images of SAGA against FReLU are listed as in A4.3.
- Test-time speckle (E2), the GEA analysis and the gate values follow A4.9.7 for the SAGA arms.

#### A4.9.10.6 Gates (G1 to G3 replace those of A4.9.4, and G4 and G5 are adapted)

- G1, data. The counts, the patient count, the md5 of the archive, the absence of empty masks and the equality of image and mask sizes agree with A4.9.10.1 and A4.9.10.2. The inspection on the day of download is a pre-check, and the gate script repeats it.
- G2, split. For every fold, no patient is in two of train, validation and test, and the test fold holds at least 300 images.
- G3, overlap with BUSI. No BUS-BRA image lies within Hamming distance 8 (256-bit difference hash) of a Curated BUSI image.
- G4, pipeline. As in A4.9.4, with the new split code hashed, and with the regression test on the BUSI splits.
- G5, fault check. As in A4.9.4: one AU-ReLU run and one SAGA run reach a validation lesion Dice of at least 0.30. The same runs give the run time.

#### A4.9.10.7 Cost and design ladder

- The dataset is about 4 times the size of Curated BUSI, so each run takes longer. The run time is unmeasured and is taken from the two G5 runs. The full design is 240 runs.
- If the total GPU time from G5 is above what the user accepts, the design is reduced before Stage 2 by a numbered addendum. The reduction is chosen by cost only, since no result exists at that time. The order of removal is fixed here: first the SAGA-k1 arms of the Attention U-Net, then the mild regime of the Attention U-Net, then nothing else without a new addendum.
- GPUs, concurrency and the rule on other users' GPUs are as in A4.9.3.

#### A4.9.10.8 BUS-UCLM

BUS-UCLM stays as an optional exploratory dataset with its A4.9 design, including the normal-tissue analysis. It is run only after the BUS-BRA result is scored, and only if the user asks. Its gates G1 to G3 of A4.9.4 are unchanged.

#### A4.9.10.9 Folder names and order of work

- Server folders: `study_BRA` (runs and logs) and `code_BRA` (code copy and this protocol). Local aggregate tables go to `BRA_results/`.
- Order: (1) write the conversion script, the split change, `score_BRA.py` and the run scripts. Dry-run the scorer on mock data. Freeze the files with their hashes in A4.9.11 before any training. (2) Gates G1 to G4. (3) G5 fault and timing runs. (4) Decide the design from the cost, by addendum if it changes. (5) Stage 2, once. (6) Score once, report every outcome, and write the result as a sub-addendum. (7) Update the outline.


### A4.9.11 Code, gates G1 to G4, crash test and frozen files for the BUS-BRA study (2026-12-20, before any BUS-BRA training that counts)

#### A4.9.11.1 What was built

- `code_BRA` on the server is a copy of `code_A4` with three small changes made by `slurm_BRA/patch_BRA.py` (originals kept as `*.orig_A4`). The first is a function that reads the official test folds and patient groups (`make_splits_file`, option `--fold_file`). The second is the matching training argument. The third makes the macro F1 and macro AUC use the classes present, because BUS-BRA has no normal images. With all three classes present, the original calls are used unchanged.
- `slurm_BRA/convert_BRA.py` wrote `/dist_home/siju/AFS/BUS-BRA` (1,875 images, masks as 0 and 255, `folds.csv` with fold, patient group, pathology and device). The archive in `BUS-BRA_raw` is unchanged.
- Run scripts: `config_BRA.sh`, `env_BRA.sh`, `train_BRA.sbatch`, `check_BRA.sbatch`, `submit_BRA.sh`. Checks: `gates_BRA.py` (G1 to G4) and `g5_BRA.py` (G5). Scorer: `score_BRA.py`. Local copies are in `code_BRA_slurm/`.
- The analyses per arm follow A4.9.7. All arms run the speckle analysis. The SAGA and AU-SAGA arms also run the attribution maps and the randomization check. Gate values (C4) are computed by the scorer.

#### A4.9.11.2 Gate results (run 2026-12-20 on the login node, output `study_BRA/gates_BRA_result.json`)

- G1 passed. The archive MD5 equals the value on the record. The data hold 1,875 images (1,268 benign and 607 malignant), 1,064 patients, no empty mask and no normal image. The loader ids equal the rows of `folds.csv`.
- G2 passed in all five folds. The test folds hold 376, 385, 366, 365 and 383 images and equal the official folds. Train and validation sizes are 1,199 and 300 (fold 0), 1,192 and 298, 1,207 and 302, 1,208 and 302, and 1,193 and 299. No patient is in two of train, validation and test.
- G3 passed. The smallest Hamming distance between a BUS-BRA image and a Curated BUSI image is 63, and no pair lies within 8.
- G4 passed on the second run. The settings (learning rate, epochs, seeds, regimes, backend) equal those of A4. The files `models.py`, `evaluate.py`, `gates.py`, `interp.py` and `saga_backend.py` are identical to `code_A4`. The BUSI splits from the new `data.py` equal the old ones in all five folds. The metrics on random three-class data are identical. On two-class data the macro AUC is finite and equals the mean of the two class AUCs. All eight arms build.
- The first G4 run did not pass, for two faults in the check script and not in the study code. A module path was missing, and the settings parser read only the first `export` on each line. Both were fixed in `gates_BRA.py` and the gates were rerun in full. No rule changed.
- The G4 comparison with the `code_GF` additions is not needed, because the BUS-BRA study uses `code_A4` code only.

#### A4.9.11.3 Crash test (job 17667, RTX 6000 Ada, 2026-12-20)

- A 2-epoch run of SAGA and AU-SAGA (fold 0, seed 0, clean) covered training and gate recording. It also covered test evaluation with the speckle, localization, faithfulness and randomization analyses at tiny sizes. It passed. All output files hold finite numbers, and the gate recorder found 20 SAGA layers, 8 of them with stride 2 or less, in both architectures.
- The test went through the standard evaluation path, which reads the fold 0 test images. No metric value was inspected, and the output was deleted. The only numbers noted are timings, about 10 to 12 seconds per training epoch, for planning. The full test took 50 minutes for two arms, and the evaluation step took most of it, so the evaluation time is not yet known.
- After the test, `train_BRA.sbatch` was changed so that the G5 runs also evaluate on validation images (`--split val`) with the analyses of their arm. This times the evaluation before Stage 2 and does not touch test images.

#### A4.9.11.4 Scorer and dry run

- `score_BRA.py` implements A4.9.5 (docstring in the file). Added details follow. A comparison is better if the lower 95% bound is above zero and worse if the upper bound is below zero. It is equivalent if the 90% interval lies inside plus or minus 0.02. The flags are independent, so a small precise difference can be both better and equivalent. For C1, any better cell contradicts the statement. For C2, the first matching rule applies (supported, then not supported, then partly supported).
- Dry run on mock data (the Attention U-Net outputs of A4 stood in for all eight arms, with random device labels). C1 gave 4 of 4 cells equivalent. C2 gave supported for both SAGA and FReLU, and C3 gave supported. The control and randomization rules reproduced the A4.3 values (12 of 12 comparisons, Spearman 0.125 and 0.136). The mock was deleted.
- Not tested on real BUS-BRA files: the device and pathology tables, the U-Net-specific attribution files, and the gate-value step of the scorer. The gate recorder was tested in the crash test. The scorer stops if any arm and regime has fewer than 15 runs.

#### A4.9.11.5 Frozen files (first 16 characters of SHA-256)

- `data.py` 22d5286b13556032, `train.py` e7fd63abe2179706, `metrics.py` cc94b78af7cb73dc, `models.py` cc0105ca3ed1739b, `evaluate.py` 72b9350a94fe4434, `gates.py` ee256b6dc49b6079, `interp.py` 241e8361786e7301, `saga_backend.py` 7f05511f352b2e69.
- `slurm_BRA/`: `patch_BRA.py` 9fe98cd0bb3491c8, `convert_BRA.py` f2728d59de57ec6d, `config_BRA.sh` dfc026b87fe6db7b, `env_BRA.sh` 7c59d51c00a2bc4e, `train_BRA.sbatch` 105f8d2f851deba2, `check_BRA.sbatch` b51c8d82bcdcb519, `submit_BRA.sh` 911e453113376e77, `gates_BRA.py` a3895765eb8ad983, `g5_BRA.py` a2bef90b16760af5, `score_BRA.py` 3f5289f88b4a1396, `smoke_BRA.sbatch` 4ad88179efc59fc6.
- Any change to these files needs a numbered addendum.

#### A4.9.11.6 Next steps and open settings

- G5: `bash submit_BRA.sh g5` runs AU-ReLU and SAGA (fold 0, seed 0, clean) on the two RTX 6000 GPUs, training and validation-only evaluation. Then `bash submit_BRA.sh g5check` gives the validation lesion Dice (limit 0.30) and the training time.
- `TIME_TRAIN` in `config_BRA.sh` is a placeholder (12 hours). It is set from the G5 timing, by an addendum if the file changes. The training time per run is not yet measured. At the 10 to 12 seconds per epoch seen in the crash test, 100 epochs take about 17 to 20 minutes per run. The 240 runs would then need about 70 to 80 GPU-hours for training alone. This is a rough planning figure that excludes evaluation and early stopping.
- Stage 2 starts only after the G5 result is recorded, the design is confirmed against the cost (A4.9.10.7), and the file `study_BRA/GATES_SIGNED_OFF` is created.


### A4.9.12 Line-ending fix and submission of the G5 runs (2026-12-21)

- The first submission of the G5 runs was refused by SLURM, because `train_BRA.sbatch` had Windows line breaks. The cause was the edit of A4.9.11.3, made on Windows, which wrote CRLF line ends. No job started.
- Only the line ends were converted. The commands in the file are unchanged. The new hash (first 16 characters of SHA-256) of `slurm_BRA/train_BRA.sbatch` is e2a0960aa316a7ae, and it replaces 105f8d2f851deba2 in A4.9.11.5. The copy with CRLF is kept as `Backups/train_BRA.sbatch.crlf_2026-12-21`.
- `gates_BRA.py` and `score_BRA.py` also contain CRLF line ends. They run correctly under Python, so they were left as they are and their hashes in A4.9.11.5 stand.
- The G5 runs were submitted on 2026-12-21 as SLURM array 17668 (two tasks, AU-ReLU and SAGA, fold 0, seed 0, clean regime, validation images only), on the two RTX 6000 Ada GPUs of the master node.


### A4.9.13 G5 result and measured run times (2026-12-21)

Runs: SLURM array 17668 (AU-ReLU and SAGA, fold 0, seed 0, clean regime, validation images only, RTX 6000 Ada, exit code 0 for both). The fault check ran as job 17670 (`study_BRA/g5_BRA_result.json`).

#### Fault check (limit 0.30 validation lesion Dice, a fault check and not a selection rule)

- AU-ReLU: 0.871 on 300 validation images. Training stopped after 74 epochs with the best epoch at 49.
- SAGA: 0.880 on 300 validation images. Training stopped after 81 epochs with the best epoch at 56.
- G5 passed for both runs. The two values come from one fold and one seed and say nothing about the difference between the arms.

#### Measured times (one run each, from the job logs)

- AU-ReLU: training 1,324 s (22 min), validation-image analysis with the speckle step only 493 s.
- SAGA: training 1,773 s (30 min), validation-image analysis with the speckle, attribution and randomization steps 912 s.
- The test folds hold 365 to 385 images against 300 validation images, so the test analyses are expected to take about 25 percent longer.

#### Cost of the design (rough, from single measurements)

- Per-run estimates: about 32 to 35 minutes for the arms with the speckle step only, and about 49 minutes for SAGA and AU-SAGA. The arms FReLU and SAGA-k1 were not timed and are taken at the upper figure.
- Full design (240 runs): about 154 GPU-hours, which is about 3.2 days on the two RTX 6000 GPUs.
- Ladder step 1 (remove the Attention U-Net SAGA-k1 arms): about 137 GPU-hours, about 2.8 days.
- Ladder steps 1 and 2 (also remove the mild regime of the Attention U-Net): about 107 GPU-hours, about 2.2 days.
- These figures assume that nothing else uses the two GPUs and that run times match the single measurements. Other users' jobs on the master node can make them longer.

#### Settings proposed (not yet applied)

- `TIME_TRAIN` of 03:00:00 per run, which is about four times the longest estimate. It is set in `config_BRA.sh` by a numbered addendum when the design is approved.
- The design (full or one of the ladder steps) is chosen by cost only, before Stage 2, as A4.9.10.7 requires.
- Stage 2 starts only when the file `study_BRA/GATES_SIGNED_OFF` has been created.


### A4.9.14 Design decision and sign-off for Stage 2 on BUS-BRA (2026-12-21, before Stage 2)

- Design chosen by the user, on cost only and before any Stage 2 result exists: the full design of A4.9.3 with no ladder step. It has 8 arms, 2 regimes, 5 folds and 3 seeds, which makes 240 runs. The cost estimate is in A4.9.13 (about 154 GPU-hours, about 3.2 days on two GPUs).
- `TIME_TRAIN` in `config_BRA.sh` is set from 12:00:00 to 03:00:00. The new hash of the file (first 16 characters of SHA-256) is f51dce8368f713d8 and replaces dfc026b87fe6db7b in A4.9.11.5. Nothing else in the file changed. The previous file is kept as `config_BRA.sh.before_A4.9.14` in the same folder.
- Gates G1 to G5 are passed and recorded (A4.9.11.2 and A4.9.13). The file `study_BRA/GATES_SIGNED_OFF` is created at this point.
- Stage 2 is submitted with `bash submit_BRA.sh stage2` as a SLURM array with two tasks at a time on the RTX 6000 GPUs of the master node. A task that is cut off by the time limit or by a failure is listed again by a later `stage2` call, because finished runs are skipped.
- Scoring follows A4.9.9. `score_BRA.py` is run once, after all 240 runs have a test result and all analyses, and all outcomes are reported.


### A4.9.15 Change of the run mechanism for Stage 2: worker jobs that hold the GPUs (2026-12-21)

- Reason. A SLURM array requests a GPU for every task and gives it back at the end of the task, so another user's job can take a GPU between two tasks. Worker jobs hold one GPU each for the whole study. The design (240 runs), the settings, the commands and the rules of A4.9 are unchanged.
- New file: `slurm_BRA/worker_BRA.sbatch` (hash d870baca91c24e17, first 16 characters of SHA-256). It runs the same `train.py` and `evaluate.py` commands as `train_BRA.sbatch` for each task, one task after another. It claims a task with an atomic lock folder in `study_BRA/locks_stage2`, so two workers never run the same task. A lock whose owner job has gone is removed when a worker starts. Tasks with a complete result are skipped. A worker stops claiming new tasks 90 minutes before a 3-day limit. Each training or evaluation command is limited to 3 hours, as `TIME_TRAIN` did.
- Test before use. A dry run on a scratch folder showed that finished runs are skipped. The first worker claimed all four listed tasks. A second worker claimed none while the first worker's job was alive.
- Correction to an earlier estimate. Each of the two workers must do about 77 hours of work (154 GPU-hours over two GPUs), which is more than the 3-day limit of the partition. Two generations of workers are therefore submitted. The second pair waits behind the first (SLURM dependency `afterany`) and takes the remaining tasks, so no GPU is held while a worker is idle.
- Submission, 2026-12-21. First generation: jobs 17674 and 17675 (3 days each). Second generation: jobs 17676 and 17677 (2 days each, started after 17674 and 17675 end). All use the RTX 6000 GPU of the master node, with the task list `study_BRA/tasks_stage2_20261221_065142.txt`.
- Array 17671 was submitted first. Its tasks 1 and 2 (U-Net ReLU, mild regime, fold 0, seeds 0 and 1) were already running. They were left to finish. The 238 queued tasks of the array were cancelled. Locks for tasks 1 and 2 were created with the array tasks as owners, so the workers do not repeat them. If either task fails, its lock is released and a worker runs it again.
- Scoring is unchanged (A4.9.9 and A4.9.14). The job ids are also in `study_BRA/workers_jobs.txt`.

## A4.9.16 BUS-BRA result (scored once, 2026-12-26)

Date of scoring: 2026-12-26. All 240 runs were complete, with no failed run, before scoring. The scorer `score_BRA.py --gate_values` was started once on the server and ran for 7 h 48 min on the shared login node. No rule, margin, code or table was changed after the results were seen. The aggregate tables are in `BRA_results/` and the files stay on the server in `study_BRA/results/`. Image data stay on the server.

- Run inventory. Every arm and regime has 15 runs (five official folds by three seeds). Each cell compares the arms on the same 1,875 test images, which are pooled over the five patient-disjoint test folds.
- A scikit-learn warning (ROC AUC undefined with one class) appears in the training logs. It comes from the validation classification metric, because BUS-BRA has no normal class. It does not enter lesion Dice or any claim here.

E1, lesion Dice difference. The first value is the mean difference and the bracket is the 95% interval over images and seeds.
- SAGA minus ReLU. U-Net clean +0.0044 [-0.0005, +0.0095]. U-Net mild +0.0049 [+0.0003, +0.0096]. Attention U-Net clean +0.0072 [+0.0036, +0.0107]. Attention U-Net mild +0.0056 [+0.0019, +0.0094].
- SAGA minus FReLU. U-Net clean +0.0027 [-0.0001, +0.0055]. U-Net mild -0.0023 [-0.0058, +0.0012]. Attention U-Net clean +0.0002 [-0.0030, +0.0037]. Attention U-Net mild -0.0007 [-0.0039, +0.0026].
- FReLU minus ReLU. U-Net clean +0.0017 [-0.0031, +0.0067]. U-Net mild +0.0072 [+0.0022, +0.0120]. Attention U-Net clean +0.0070 [+0.0029, +0.0107]. Attention U-Net mild +0.0063 [+0.0026, +0.0102].
- SAGA minus SAGA-k1. U-Net clean +0.0123 [+0.0081, +0.0167]. U-Net mild +0.0050 [+0.0012, +0.0086]. Attention U-Net clean +0.0113 [+0.0065, +0.0159]. Attention U-Net mild +0.0074 [+0.0026, +0.0120].
- Every E1 difference lies inside the margin of 0.02 at the 90% level. The interval decides each flag, as in the protocol. The Holm-corrected Wilcoxon p for Attention U-Net mild SAGA minus ReLU is 0.052, which is shown for completeness.

Pre-specified verdicts from the scorer (`verdicts_BRA.json`).
- C1, the gate adds nothing beyond FReLU: replicated. SAGA minus FReLU is equivalent in 4 of 4 cells and better in none.
- C2 for SAGA minus ReLU: supported. SAGA is better in 3 of 4 cells and worse in none. The cell that is not better is U-Net clean.
- C2 for FReLU minus ReLU: supported. FReLU is better in 3 of 4 cells and worse in none. The cell that is not better is again U-Net clean.
- C3, the 3x3 spatial operator matters: supported. SAGA is better than SAGA-k1 in 4 of 4 cells.
- The effect sizes are small. The largest E1 difference is 0.012 Dice.

E2, change in the mean Dice drop over speckle levels above zero. The scorer defines E2 as comparator minus SAGA, so a negative value means SAGA loses more Dice under added speckle. E2 is secondary and has no verdict rule.
- Clean regime. SAGA loses more than ReLU in both architectures (U-Net -0.054 [-0.072, -0.031], Attention U-Net -0.110 [-0.168, -0.077]). SAGA also loses more than SAGA-k1 (-0.071 and -0.081). SAGA minus FReLU is near zero (+0.003 and -0.004), with intervals that include zero.
- Mild regime. Most intervals include zero. The exceptions are Attention U-Net SAGA against FReLU (+0.060 [+0.005, +0.094], SAGA loses less) and Attention U-Net SAGA against SAGA-k1 (-0.007 [-0.013, -0.001]).
- The result does not support a claim that SAGA is more robust to speckle than ReLU when it is trained on clean images. The data point the other way in the clean regime.

C4, gate values. The S3 rule of A4.3 gave "not replicated" in all four cells. Seven of the eight shallow layers meet the rule. The last decoder activation `up4.conv.act2` fails in all four cells, with mean gate 0.75 to 0.78 and SD 0.28 to 0.30 against a limit of 0.1. The same layer failed in the BUSI study (A4.3, SD 0.21). The mean gate over layers is 0.85 and the lowest layer mean is 0.71 to 0.75.

C5, attribution controls.
- S4, GEA-mid beats the Sobel and random controls on 12 comparisons per cell. Mild regime: replicated in both architectures (12 of 12). Clean regime: not replicated in both (11 of 12). The failed comparison is classification insertion AUC against Sobel (U-Net difference -0.033, 95% interval [-0.063, -0.000]).
- S5, weight randomization of the full-layer map. The final-step Spearman correlation of the GEA map for segmentation is 0.070 and 0.092 (U-Net clean and mild) and 0.158 and 0.189 (Attention U-Net). All are below 0.3, so S5 is replicated.
- Other map variants in the Attention U-Net arms are close to or above 0.3 on this check and are reported descriptively. The effect map has 0.28 to 0.31 and the gate-maximum map has 0.36 to 0.41. These variants are not part of the S5 verdict, which uses the GEA map.

Descriptive tables (not tested, no pooled estimate across datasets).
- By pathology and device, SAGA minus FReLU is within about ±0.005 Dice in nearly all groups. The exception is the Toshiba Aplio 300 device (139 images) in the U-Net mild regime: +0.025 [+0.004, +0.048]. This is one of 20 group comparisons and is not interpreted as an effect.
- The U-Systems device has 25 images and is not interpreted.
- The ten worst images for SAGA against FReLU are listed in `failure_ten_worst_saga_vs_frelu.csv` for each cell. In U-Net clean the largest single loss is 0.494 Dice, on a benign image. The images have not been inspected visually.
- Parameter counts: U-Net 8.10 M (ReLU), 8.13 M (FReLU), 9.04 M (SAGA), 9.01 M (SAGA-k1). Attention U-Net 8.23 M, 8.26 M, 9.17 M and 9.14 M.

Reading, within the limits of the data. On a second dataset and two architectures, SAGA and FReLU improve lesion Dice over ReLU by a few thousandths to about 0.007. SAGA is equivalent to FReLU. The 3x3 spatial operator matters. The gate does not add Dice beyond FReLU. The gate values are not all near their start value, because the last decoder layer spreads widely. SAGA is not more robust to test-time speckle than ReLU in the clean regime. GEA-mid beats the Sobel and random controls in the mild regime, and in the clean regime on 11 of 12 comparisons. Limits: one second dataset, three seeds, test folds pooled over five folds, 8-bit images of varying size, and a margin of 0.02 that is not calibrated to a clinical threshold.

The BUS-BRA reference (Gomez-Flores, Gregorio-Calas, Pereira, Medical Physics 2023) is listed as in revision on the record. The final reference must be checked before the manuscript.

## A4.10 Protocol: a gradient-free baseline for the attribution comparison (written 2026-12-27, before any code, gate or run of this study, post hoc study)

Status. This study is post hoc. The SAGA networks were trained before the question was asked. The question follows from the review of related work after A4.9.16. Nothing in A4.10 changes any earlier verdict, endpoint or rule. Training is not repeated.

Name used from here on. GEA means gradient-effect attribution, A_l = ReLU( sum over channels of e times ds/dout ), with the activation effect e = out - x. The no-gradient map is called effect magnitude. Earlier addenda keep their wording ("gate-effect attribution", "EA", "effect size"), and they are not rewritten.

### A4.10.1 Question and claim to be tested
Every comparator of GEA in A4 and A4.6 is gradient-based or non-learned. A reviewer can ask whether a gradient-free perturbation map, computed at the same layers, localizes and explains the network as well as GEA. The gradient in GEA is a first-order stand-in for removing the activation effect of a channel. Ablation-CAM measures that removal directly. The question has two parts.
- Q-A. Is GEA-mid at least non-inferior to an Ablation-CAM map taken at the same layers, on the measures of Q2?
- Q-B. How well does the first-order channel score of GEA agree with the measured effect of removing the channel? This part is descriptive.

### A4.10.2 Material
- Models: the 60 SAGA checkpoints used in A4.4 and A4.5 (U-Net `saga` and Attention U-Net `au_saga`, clean and mild regimes, five folds by three seeds). Four sets: `unet_clean`, `unet_mild`, `au_clean`, `au_mild`. Only SAGA networks are used, because GEA was proposed for them and the A4.5 ablation is defined on them.
- Images: the same as A4.4. All test lesion images are used for localization. For faithfulness, 30 random images per run are used, selected with the function and seed of A4.4, with the blur baseline and K = 10. The mean baseline is reported as in Q2.
- One code path: GEA-mid, Grad-CAM, the Ablation-CAM maps and the controls are all computed in the new script with the same functions and the same clipping and data-type handling. Saved A4.4 values are used only for the check G1.
- Code: a copy of `code_GF` in `code_AB` with a new module and a new scoring script. The SAGA path and the A4.5 ablation function are imported and not rewritten.
- Hardware: RTX 6000 Ada, as in the other studies.

### A4.10.3 The Ablation-CAM maps (fixed here)
- Layers. The SAGA layers of stride 4, which are the layers of GEA-mid. The number of channels is recorded in the gates.
- Score. The same score s as GEA. For segmentation it is the weighted sum of the segmentation logits (`seg_score_weights` in `gates.py`). For classification it is the class logit of the predicted class.
- Channel weight. For every layer l and channel c, w(l,c) = s - s(l,c), where s(l,c) is the score after one channel is ablated and the rest of the network is unchanged. No division by s is made, because the map is normalised per image.
- Primary map, AbC. The published form. The channel output is set to zero (out_c := 0). The map of a layer is ReLU( sum over channels of w(l,c) times out_c ), with out_c the activation map of the channel.
- Secondary map, AbC-effect. Matched to GEA. The activation effect of the channel is removed (out_c := x_c, as in A4.5), and the map of a layer is ReLU( sum over channels of w(l,c) times e_c ).
- Both maps. Each layer map is upsampled, smoothed (sigma = 2), normalised per image with the function used for GEA, and averaged over the stride-4 layers. No other setting exists. No value is tuned.
- Adaptation. Ablation-CAM was published for classification. Its use with a segmentation score and with SAGA layers is an adaptation made here. The paper says so.

### A4.10.4 Assumption gates (run first, stop and report on failure)
- G1, reproduction. On one SAGA checkpoint per set and 3 images, the new script must reproduce the saved A4.4 localization values of GEA-mid and Grad-CAM with an absolute difference below 1e-4. If not, the code path differs from the old one and no result is produced.
- G2, ablation check. A single-channel ablation done with the new module must equal the same ablation done with the A4.5 function (logits within 1e-5). An empty ablation must reproduce the logits exactly.
- G3, batching and determinism. The channel scores computed with chunk size 1 and chunk size 64 agree within 1e-4, and two runs on the same image give identical maps.
- G4, non-degenerate map. The AbC and AbC-effect maps must not be constant (SD over pixels above 1e-8) on at least 90 percent of 20 images.
- G5, cost. The run time per image is measured on one checkpoint. If the projected total over all 60 checkpoints exceeds 30 GPU hours, localization uses only the first 100 test lesion images of each run. The order is that of the A4.4 selection. This rule depends on cost only, and the result is not looked at before it is applied.
A failed gate is reported with the numbers, and no test results are produced after it.

### A4.10.5 Outcomes and decision rules
Estimation follows Q2. It uses paired per-image differences, a two-level bootstrap over images and seeds (2000 resamples) and 95 percent intervals. The measures are localization AUROC, pointing game, mass ratio, top-k IoU, insertion gain and deletion gain. With two tasks and two regimes this gives 24 comparisons per architecture and baseline type. The primary baseline type is blur. Each set is reported separately. No pooling and no Holm correction (the study is exploratory, and the intervals are labelled uncorrected).
- Categories as in Q2. GEA-mid is better if the lower 95 percent bound of (GEA-mid minus the other map) exceeds zero. It is non-inferior if the lower bound exceeds -0.02 in the unit of the measure. The other map is better if the upper bound is below zero. Otherwise the result is inconclusive.
- Q-A statement. The statement "GEA-mid is at least non-inferior to the gradient-free baseline" is supported if two conditions hold. For AbC and in each architecture, at least 80 percent of the 24 comparisons must be GEA better or non-inferior. Otherwise it is not supported, and the counts are reported. The same rule is applied to AbC-effect and reported as a secondary result.
- Descriptive comparisons, with no verdict. Grad-CAM against AbC on the same 24 measures. AbC against AbC-effect. The counts of every category are reported.
- Q-B, channel agreement. The images are the 40 stratified test lesion images per checkpoint of A4.5 (seed 1). For each image the Spearman correlation is computed over the channels of the stride-4 layers. It compares the GEA channel score (the sum over pixels of e times ds/dout) with the measured score drop of the same channel. The mean and the interquartile range are reported per set. No threshold is set, and no verdict is given.
- Map agreement. The per-image Spearman correlation between the GEA-mid map and the AbC-effect map, mean per set. Descriptive.
- Not run. The weight-randomization check, the normal-tissue rate and the channel ablation for the Ablation-CAM maps. The channel ablation would be circular, because the ranking of AbC is the ablation itself.

### A4.10.6 Limits stated in advance
- One dataset (BUSI), SAGA networks only, three seeds, and an adapted form of Ablation-CAM.
- Deletion and insertion curves are built on the same idea as perturbation maps and can favour them. Any advantage of AbC on those two measures is reported next to this limit.
- Ablating one channel at a time ignores interactions between channels. GEA has the same limit at first order.
- RISE and other gradient-free methods are not run. The paper says that only one gradient-free baseline was compared.

### A4.10.7 What each result would mean for the paper
- Q-A supported: GEA-mid matches a gradient-free baseline on the same layers, and the gradient estimate is not a weaker explanation.
- Q-A not supported, with the other map better: the paper says that a gradient-free map at the same layers explains the network better. The contribution of GEA then lies in the validation protocol and the gate-free finding.
- Inconclusive: the paper reports the counts and does not claim either direction.
- A high channel agreement supports the first-order reading of GEA. A low agreement is reported as a limit of GEA.

### A4.10.8 Output, archiving and order of work
- Output: aggregate tables in `study_AB/results/`, copies in `AB_results/`. Per-image tables stay on the server with the images.
- Order of work. First write the code and make a dry run on mock data. Then record the code, the file hashes and the dry-run result in a sub-addendum. Then run G1 to G5, run the 60 checkpoints and score once. Last, record the result in a numbered addendum with every outcome reported.
- Backup: the protocol was backed up as `Backups/PROTOCOL_A4_before_A4.10.md` before this text was added.

### A4.10.9 Code, dry runs and frozen files (2026-12-27, before any gate or run on real checkpoints)

Code is in `code_AB` on the server (a copy of `code_GF` without `slurm_A4`) and in `slurm_AB` inside it. Local mirror: `code_AB_slurm/`. No job has been submitted and no real checkpoint, test image or result has been read.

Files and what they do.
- `abcam.py`. The Ablation-CAM maps AbC and AbC-effect of A4.10.3, the channel scores, and the GEA channel score of A4.10.5. Channel ablation is done by a forward hook on the SAGA layer, with one channel ablated per sample in a batch of 64.
- `run_AB.py`. One checkpoint per call. It computes GEA-mid, Grad-CAM, AbC, AbC-effect, Sobel and random maps in one code path. From them it scores localization, faithfulness (blur and mean baselines, K = 10), channel agreement and map agreement. The image lists are those of A4.4 and A4.5.
- `gates_AB.py`. Gates G1 to G5 of A4.10.4, with a `--mock` mode for a random small network on CPU. In the real mode it also runs a write-path smoke check on two images of one checkpoint. The smoke output is deleted and its values are not printed. It tests the code and is not a protocol gate.
- `score_AB.py`. The frozen scorer of A4.10.5. It stops if any set has fewer than 15 runs.
- `config_AB.sh`, `env_AB.sh`, `check_AB.sbatch`, `run_AB.sbatch`, `submit_AB.sh`. The run mechanism. `submit_AB.sh run` refuses to start unless `study_AB/GATES_SIGNED_OFF` exists. The array has 60 tasks, set = task divided by 15 and run index = task modulo 15.

Choices made while writing the code, all before any real data were read.
- The A4.5 class `Ablate` is taken from the source of `channel_ablation.py` by parsing the file, because that script runs on import and cannot be imported. The class text is used as it is.
- For the classification score, a layer whose ablation changes the score by exactly zero is skipped in the AbC maps, as GEA skips layers without a gradient.
- Channel agreement uses the segmentation score only, for the A4.5 images (40, seed 1, lesion only). Both the effect-removal and the zero-removal drops are compared with the GEA channel score.
- The scorer uses the Q2 categories with margin 0.02 in the unit of the measure, as in the FReLU scorer. The mean baseline is scored for both comparisons and reported with counts only.
- When `--max_images` is given, the first images of each list are used, so that every output file is written. This is used only for the smoke check and the timing in G5.

Dry runs.
- A random-initialised small network on CPU (base 8, 64 by 64 pixels, 20 random images): G2, G3 and G4 passed. The A4.5 ablation and the new ablation gave identical logits, the empty ablation was exact, and no map was constant.
- A first run on the login node used a visible GPU for about 12 seconds. G3 then failed with the absolute tolerance 1e-4, because the chunk-1 and chunk-64 scores differed by 7.7e-4 on a score of about 6. The scores are sums over pixels, and the GPU convolutions use TF32 by default, so the difference is rounding noise. The tolerance is now relative to the score size and equals 1e-3. This changes the reading of "within 1e-4" in A4.10.4. It was made before any real gate and it only allows for rounding. The CPU run differed by 2.4e-6.
- The scorer was run on mock data. These were made from the A4.4 localization and faithfulness files with the variant names mapped to the new names, and with random agreement values. It wrote every table and the verdict file, with 24 comparisons per architecture. The mock data were deleted. The scorer has not been run on real AbC output.
- Not tested on real data: G1, G5, the smoke check, `run_AB.py` and `abcam.py` on a real checkpoint. They are tested by the gate job.

Frozen files (first 16 hexadecimal characters of the SHA-256 hash).
- `abcam.py` b00a503e3b648025
- `run_AB.py` 2fbf10ac46710068
- `gates_AB.py` ea6432b9d2114724
- `score_AB.py` 001b12b5edceefef
- `config_AB.sh` 816ffa8d8301c5c8
- `env_AB.sh` 4b0bc9284d190f69
- `check_AB.sbatch` 14e50371f9677fcc
- `run_AB.sbatch` 262a6a8febe91518
- `submit_AB.sh` 99ef2906c2d982e4

Next. Submit the gate job (`submit_AB.sh gates`) on one RTX 6000 Ada and record its result in a numbered sub-addendum. Set `TIME_RUN` from the G5 timing. Create `GATES_SIGNED_OFF` only if every gate passed.

### A4.10.10 Result of the first gate run (2026-12-27, SLURM job 17892, RTX 6000 Ada, exit code 1)

The gate job ran the frozen files of A4.10.9 (hashes checked before submission). The job took 10 min 48 s. Gate G1 and the write-path check failed, so the gates are not passed. No map result of A4.10 was produced and `GATES_SIGNED_OFF` was not created. The result file is `study_AB/gates_AB_result.json`.

Gate results.
- G1, reproduction. Largest absolute difference between the new script and the saved values, for 48 values per set. U-Net clean 0.0140, U-Net mild 0.0016, Attention U-Net clean 0.00031, Attention U-Net mild 0.000011. The limit is 1e-4, so G1 failed in three of four sets.
- G2, ablation check. Passed in all four sets. The new ablation equals the A4.5 `Ablate` class exactly (difference 0.0), the zero ablation equals the manual one, and the empty ablation is exact.
- G3, batching and determinism. Passed in all four sets. The relative difference between chunk size 1 and 64 is 1.1e-4, 1.4e-4, 1.4e-4 and 5.5e-5, against the limit of 1e-3. Repeated runs are identical (difference 0.0). The absolute differences were 4 to 15 on scores of 5e4 to 1e5, so the original absolute limit would have failed on real data.
- G4, non-degenerate maps. Passed. The AbC and AbC-effect maps are not constant on 20 of 20 images in every set.
- G5, cost. Passed. Time per image is 4.06 s (U-Net) and 4.39 s (Attention U-Net), with 81 images per run, so 5.7 GPU hours for the 60 runs against the limit of 30. The reduction rule does not apply, and `AB_config.json` holds loc_limit 0. The G5 timing used the images of the smoke list and omitted the channel-agreement pass, so it slightly underestimates.
- Write-path check (not a protocol gate). It failed with a file-not-found error. The cause is a code fault in `run_AB.py`. With `--max_images`, the channel-agreement images (seed 1 order) are not always among the localization images (seed 0 order), so `channel_agree.csv` is not written. The full run uses all lesion images and is not affected, but the check and the G5 timing are.

Diagnosis of G1, from saved files only. No new computation was needed.
- G1 compared the new script with the `analysis/localization.csv` files that the original runs wrote. The A4.4 files (`study_GF`, written 2026-12-20) hold the same images for GEA, GEA-mid and the random map. In U-Net clean the two saved sources differ by up to 0.12 in mass ratio, 0.031 in top-k IoU and 0.006 in AUROC. The pointing game differs in 2 of 462 values. In U-Net mild the differences are up to 0.060, 0.0049 and 0.0019, with 1 of 462 pointing values.
- In the Attention U-Net sets the two saved sources agree to 5e-4 or better in every measure.
- The U-Net analysis files date from 2026-10-17 and 2026-11-07, before the A4 code. So the old files, not the new script, carry the difference. The new script calls the same `explain` and `localization_scores` functions as A4.4.
- The protocol text of A4.10.4 names the saved A4.4 values as the reference. The A4.4 files contain GEA-mid but not Grad-CAM. My gate used the older analysis files for both variants, which is a departure from the protocol text.
- No amendment has been made yet. The proposal is in A4.10.11, if the user agrees.

Consequence. The gates must be rerun after any change of the code or of G1. No A4.10 run starts before every gate passes.

### A4.10.11 Amendment of gate G1 and a code fix, then rerun of the gates (2026-12-27, before the rerun)

Reason. Gate G1 and the write-path check failed in the first gate run (A4.10.10). The diagnosis rests on saved files only. No result of the new study was seen.

Amendment of G1 in A4.10.4. G1 keeps its limit of 1e-4 on every localization measure (AUROC, pointing, mass ratio, top-k IoU), for 3 images, both tasks, and one checkpoint per set. Its reference changes as follows.
- GEA-mid is compared with the saved A4.4 values (`study_GF/<set>/fold0_seed0/localization.csv`). This must pass in all four sets, as the protocol text of A4.10.4 says.
- Grad-CAM has no A4.4 values. It is compared with `analysis/localization.csv` of the run. This must pass in the two Attention U-Net sets, where the two saved sources agree. In the two U-Net sets the difference is reported with no verdict. The original U-Net analysis files differ from A4.4 by up to 0.12 for the same GEA variants (A4.10.10).
- The amendment is a change of the reference, and the limit is not loosened. It is made before the rerun and after a failure, and this paragraph records both facts.

Code fix. In `run_AB.py`, with `--max_images`, the channel-agreement images are added to the localization images, so that `channel_agree.csv` is written. Full runs use all lesion images and are not changed. The G5 timing now includes the channel-agreement pass.

Files changed. `run_AB.py` 08ea6842fa7b1d47 (before 2fbf10ac46710068) and `gates_AB.py` 593b3f22f2e63669 (before ea6432b9d2114724). The other seven files are unchanged. The mock dry run of G2, G3 and G4 on CPU passed again with the new files. The first gate result is kept as `study_AB/gates_AB_result_run1.json`.

Rerun. The full gate job is submitted again with the new files. All of G1 to G5 and the write-path check must pass. If any fails, the result is recorded in a further numbered sub-addendum and no run starts.

### A4.10.12 Result of the second gate run (2026-12-27, SLURM job 17893, RTX 6000 Ada, exit code 1)

The job ran the files of A4.10.11 (`run_AB.py` 08ea6842fa7b1d47, `gates_AB.py` 593b3f22f2e63669) and took 11 min 0 s. One gate failed, so the gates are not passed. No A4.10 map result was produced and `GATES_SIGNED_OFF` was not created. The result file is `study_AB/gates_AB_result.json`, and the first result is `gates_AB_result_run1.json`.

Gate results.
- G1, GEA-mid against the saved A4.4 values (limit 1e-4). U-Net clean 9.2e-6 (pass), U-Net mild 6.5e-5 (pass), Attention U-Net mild 2.3e-6 (pass), Attention U-Net clean 3.1e-4 (fail).
- G1, Grad-CAM against the original analysis files. Attention U-Net clean and mild 8.9e-16 and 2.2e-16 (pass, required). U-Net clean 7.8e-5 and U-Net mild 5.2e-4 (reported, no verdict).
- G2, ablation check. Passed in all four sets with differences of exactly 0.0.
- G3, batching and repeatability. Passed. The relative differences are the same as in the first run (5.5e-5 to 1.4e-4), and repeated runs are identical.
- G4, non-degenerate maps. Passed in all four sets.
- G5, cost. Passed. The time per image is 4.15 s (U-Net) and 4.48 s (Attention U-Net), so the projected total is 5.8 GPU hours. The channel-agreement pass is now included. The reduction rule does not apply, and loc_limit is 0.
- Write-path check. Passed. All four output files were written with finite numbers, and the smoke output was deleted.

The one failure. The difference of 3.1e-4 in the Attention U-Net clean set equals the largest difference between the original analysis file and the A4.4 file for top-k IoU in that set (A4.10.10). Both equal 0.00030872536 in the files. It is therefore a difference in one top-k IoU value of one image between the two saved sources. The new script reproduces the original analysis file for Grad-CAM to 1e-15 in both Attention U-Net sets. The top-k IoU and the pointing game are discrete, so a rounding difference of 1e-6 in a map can move one pixel across the threshold. This is an inference from the equal numbers, and the image and the measure were not listed by the script.

Status. The gates are not passed under the rule as written. The scientific comparisons of A4.10 use maps from one script, so they do not depend on G1. No amendment has been made yet. The decision on the next step belongs to the user.

### A4.10.13 Second amendment of gate G1 and rerun of the gates (2026-12-27, before the rerun)

Reason. In the second gate run (A4.10.12) G1 failed for one value: top-k IoU of GEA-mid in the Attention U-Net clean set, 3.1e-4 against the limit of 1e-4. The user chose to amend the limit for the discrete measures and to rerun.

Amendment of G1. The limit for AUROC and mass ratio stays at 1e-4. The limit for top-k IoU and for the pointing game becomes 1e-3. These two measures depend on a threshold or an argmax, so a rounding difference of 1e-6 in a map can move one pixel. The pointing game takes the values 0 and 1, so the limit of 1e-3 still demands an identical value. The references stay as in A4.10.11. The reason for the change is the disagreement between the two saved sources, which already differ by 3.1e-4 in that value (A4.10.10 and A4.10.12). Nothing else in G1 changes.

Disclosure. This is the second amendment of G1 after a failure. Both amendments were made after seeing gate results and before any result of the study. The paper reports both.

File changed. `gates_AB.py` 017fefcbbf393089 (before 593b3f22f2e63669). The other eight files are unchanged. The mock dry run passed on CPU. The mock mode does not run G1, so the changed G1 code is tested only by the syntax check and by the rerun. The second gate result is kept as `study_AB/gates_AB_result_run2.json`.

Rerun. The full gate job is submitted again with the new file. All gates and the write-path check must pass. If any fails, the result is recorded in a further numbered sub-addendum, and no run starts.

### A4.10.14 Result of the third gate run and sign-off (2026-12-27, SLURM job 17895, RTX 6000 Ada, exit code 0)

The job ran the frozen files of A4.10.13 (`gates_AB.py` 017fefcbbf393089, `run_AB.py` 08ea6842fa7b1d47, `abcam.py` b00a503e3b648025) and took 10 min 57 s. All gates and the write-path check passed. The result file is `study_AB/gates_AB_result.json`. Copies of the three gate results are in `AB_results/`.

Gate results.
- G1, GEA-mid against the saved A4.4 values. Passed in all four sets. The largest differences by measure are AUROC 4.4e-6, mass ratio 9.9e-6, and 0.0 for top-k IoU and the pointing game.
- G1, Grad-CAM against the original analysis files. Passed in the two Attention U-Net sets with differences of exactly 0.0. In the U-Net sets the differences are reported without a verdict. U-Net clean has largest differences 1.5e-5 (AUROC), 7.9e-5 (mass ratio) and 5.9e-5 (top-k IoU). U-Net mild has 2.3e-4 (AUROC), 5.2e-4 (mass ratio) and 2.4e-4 (top-k IoU).
- G2, ablation check. Passed in all four sets, with differences of exactly 0.0.
- G3, batching and repeatability. Passed. The relative differences are 1.1e-4, 1.4e-4, 1.4e-4 and 5.5e-5 against the limit of 1e-3, and repeated runs are identical.
- G4, non-degenerate maps. Passed in all four sets.
- G5, cost. Passed. The time per image is 4.15 s (U-Net) and 4.48 s (Attention U-Net), with 81 images per run. The projected total is 5.8 GPU hours against the limit of 30. The reduction rule does not apply, and loc_limit is 0.
- Write-path check. Passed with finite numbers in all four output files. The output was deleted and its values were not printed.

Observation. The top-k IoU difference of 3.1e-4 that failed in the second gate run (A4.10.12) is 0.0 in this run, for the same code, checkpoint and images. The value therefore changes from one GPU job to another. This is the run-to-run rounding variation of the discrete measures that A4.10.13 describes. The final runs and the scoring are single jobs per checkpoint, and the paper states that discrete measures vary at the 1e-3 level between jobs.

Sign-off. Every gate passed under the amended rules of A4.10.11 and A4.10.13. `study_AB/GATES_SIGNED_OFF` is created. The run time limit is set at 01:00:00 per task, from about 6 min measured per run (81 images at about 4.5 s, plus loading). It is passed to `submit_AB.sh run` as `TIME_RUN=01:00:00`, and the files and hashes do not change. The array has 60 tasks with at most 2 in parallel.

The 60 runs are not yet submitted. The scoring script `score_AB.py` (001b12b5edceefef) runs once after all 60 runs have finished.

### A4.10.15 Result of the gradient-free baseline study (2026-12-27, scorer run once, `score_AB.py` 001b12b5edceefef)

All 60 runs finished (SLURM array 17896, 15 per set, no failed task, no traceback). The scorer ran once and stopped normally. Aggregate tables are in `AB_results/` (comparisons, verdicts, channel agreement, map agreement, inventory, scorer log).

Primary outcome QA_primary (GEA-mid against Ablation-CAM with zeroed channels, blur baseline, 24 comparisons per architecture). The verdict is not supported. The rule needed at least 80 percent first better or non-inferior in each architecture.
- U-Net: 12 first better, 1 first non-inferior, 10 inconclusive, 1 second better. Share 0.54.
- Attention U-Net: 12 first better, 8 inconclusive, 4 second better. Share 0.50.

By measure, GEA-mid is better on AUROC (8 of 8) and mass ratio (8 of 8), with mean differences about 0.04 and 3.5. It is better on insertion gain in 7 of 8 comparisons. It is not better on deletion gain, the pointing game and top-k IoU. Zero-channel Ablation-CAM is better in 1 of 8 deletion comparisons, in 3 of 8 pointing comparisons and in 1 of 8 top-k IoU comparisons. The remaining comparisons in these three measures are inconclusive, except one top-k IoU non-inferior. The mean pointing difference is -0.05 in both architectures.

Secondary outcomes (reported with counts, no verdict beyond the rule).
- QA_secondary (GEA-mid against Ablation-CAM with effect removal, blur baseline). Share 0.79 in both architectures, just under 0.80. Verdict not supported. First better in 18 (U-Net) and 16 (Attention U-Net) of 24. Second better in 0 and 1.
- Mean-baseline versions of QA_primary and QA_secondary. Shares 0.46 and 0.50 for QA_primary, and 0.71 and 0.67 for QA_secondary. Counts only.
- Descriptive. Grad-CAM is first better than Ablation-CAM (zeroed) in 14 and 16 of 24 comparisons (blur). Ablation-CAM with zeroed channels is first better than the effect-removal version in 15 and 11 of 24 (blur), with 5 comparisons going to the effect-removal version in the Attention U-Net.

Channel agreement (Spearman over 40 images per run, 600 per set). GEA channel scores against effect-removal drops have a mean of 0.976 to 0.978 and an interquartile range of 0.97 to 0.98 in all four sets. Against zero-removal drops the mean is 0.51 to 0.53. This supports the first-order reading for the effect, because the gradient estimate reproduces the measured drops when the channel effect is removed.

Map agreement (Spearman between GEA-mid and Ablation-CAM maps, 1158 values per cell). Means are 0.17 to 0.20 for classification and 0.29 to 0.39 for segmentation against the zeroed version. They are 0.27 to 0.29 and 0.27 to 0.34 against the effect-removal version. The minimum values are negative, down to -0.64. The maps therefore agree only weakly.

Reading. The pre-specified claim that GEA-mid is at least as good as a gradient-free baseline on 80 percent of the comparisons is not supported. GEA-mid is clearly better on AUROC, mass ratio and insertion gain. It is not better on deletion gain, pointing and top-k IoU. The comparison with the effect-removal variant comes close to the rule (0.79) but does not meet it. All analyses are post hoc to the original study and use BUSI SAGA checkpoints only. The paper reports the verdict as not supported and describes the pattern by measure.

Limits. The Ablation-CAM maps use stride-4 layers only, as GEA-mid. Only BUSI checkpoints were used. Discrete measures vary at the 1e-3 level between jobs (A4.10.14).

## A4.11 Protocol: scoring the gate map (gate_max) from stored files (written 2026-12-27, before any scoring of these comparisons)

Status. This analysis is post hoc. It uses stored files only, with no training and no new maps. It was not part of A4 or A4.9. It does not replace any pre-specified outcome. All results are reported whatever they show.

What was seen before writing this addendum. The following values were read from stored files and are therefore not blind. First, the U-Net BUSI clean localization means and the paired comparison of `gate_max` with GEA-mid in `study/results/` (A4 main study). Second, the weight-randomization values of `gate_max` in A4 and A4.9. The rules below were fixed after seeing these values. The other comparisons in this addendum have not been scored or read.

### A4.11.1 Question

Does the gate map of SAGA localize lesions beyond non-learned controls? The map is the maximum gate value over channels, averaged over layers (`gate_max`). It is also compared with GEA-mid and Grad-CAM and checked by weight randomization. The map needs only a forward pass and exists only for SAGA, because the gate of FReLU is fixed at one.

### A4.11.2 Maps

- `gate_max`: the maximum over channels of the gate, averaged over layers (code variant `gate_max` in `gates.py`). Primary map.
- `gate`: the channel mean of the gate, averaged over layers (code variant `gate`). Descriptive only. Its direction is known to be inverted in BUSI U-Net clean (AUROC about 0.22), so it is expected to fall below random.
- Comparison maps: Sobel, random, GEA-mid, Grad-CAM. The attention-gate maps (`ag`, `ag_fine`) are not used.

### A4.11.3 Data

- Stored files `analysis/localization.csv` and `analysis/faithfulness.csv` of the SAGA and AU-SAGA arms. Eight cells of 15 runs each, so 120 runs.
- BUSI U-Net: `study/runs/busi/saga` (clean) and `study_0.025/runs/busi/saga` (mild). BUSI Attention U-Net: `study_A4/reg0.0/runs/busi/au_saga` and `study_A4/reg0.025/runs/busi/au_saga`. BUS-BRA: `study_BRA/reg0.0` and `study_BRA/reg0.025`, folders `runs/*/saga` and `runs/*/au_saga`.
- The images are those already stored in each run (all test lesion images for localization, 30 per run for faithfulness). The blur baseline is primary. The mean baseline is reported as counts only.
- The BUS-BRA SAGA-1×1 and FReLU runs have no analysis files and are not used.

### A4.11.4 Estimation

The same as in A4.7 and A4.10.5. The method uses paired per-image differences and a two-level bootstrap over images and seeds (2000 resamples, seed 0). The 95 percent interval gives the four categories, with margin 0.02 in the unit of the measure. Faithfulness measures are insertion gain (ins_auc minus ins_rand) and deletion gain (del_rand minus del_auc). Higher is better for all six measures.

### A4.11.5 Comparisons and decision rules

- G1, validity. `gate_max` against Sobel and against random, on localization AUROC, insertion AUC and deletion AUC (deletion with the sign reversed), for segmentation and classification, blur baseline. This is 12 comparisons per cell, as in S4. The map is valid in a cell if the lower 95 percent bound is above zero in all 12. G1 is judged for each cell and each group of two regimes (dataset and architecture, 24 comparisons). Verdict "supported" for a group if all 24 pass.
- G2, comparison with GEA-mid. `gate_max` as first and GEA-mid as second, on the six measures of A4.10 for segmentation and classification, blur baseline. This is 24 comparisons per group (dataset and architecture). Verdict "comparable" for a group if `gate_max` is first better or first non-inferior in at least 80 percent. Counts of all four categories are reported.
- G3, comparison with Grad-CAM. The same 24 comparisons per group with `gate_max` first and Grad-CAM second. Counts only.
- G4, weight randomization. The final-step mean Spearman correlation after randomization of all layers, as in S5. Passes if below 0.3. Reported for the eight cells and both tasks from the stored `sanity_randomization.csv` files.
- D1, descriptive. `gate` against random on the same 12 comparisons as G1. Counts only.

Multiplicity. No correction is applied, as in A4 and A4.10. The verdicts use counts and fixed rules. The 95 percent interval decides each comparison. Every comparison is listed in the output tables.

### A4.11.6 Interpretation rules

- If G1 is supported but G4 fails in a group, the paper says the map beats the controls but is not validated by the sanity check. It does not call the map a valid explanation in that group.
- If G1 fails in a group, the paper reports the map as not shown to exceed the controls there.
- A positive G2 does not say that `gate_max` is better than GEA. It says that it is not worse by more than 0.02 on at least 80 percent of the comparisons.
- Localization by `gate_max` may partly follow image structure, because a maximum over many channels can track edges. G1 against Sobel addresses this only in part, and the limit is stated with the result.

### A4.11.7 Procedure

1. A scoring script `score_GM.py` is written after this addendum. It reads the stored files read-only and runs on the login node without a GPU.
2. A dry run on three runs of one set checks that the script runs and gives the expected number of rows. The values are not read.
3. The hashes are recorded in an addendum before the scoring.
4. The script runs once. The aggregate tables go to `GM_results/`. The result is recorded in a numbered addendum with every outcome, including unfavourable ones.
5. The outline is then updated.

### A4.11.8 What this analysis cannot show

- It does not test the temperature of the gate or other settings than the default, because no such checkpoints exist for BUS-BRA. The A1 variants (initial bias and gate learning rate) have fold 0 checkpoints on BUSI only, and they are outside this addendum.
- It does not show that the gate map explains the decision of the network. It shows only overlap with the lesion mask and the behaviour under the controls.
- It does not cover the FReLU networks, which have no gate map.

### A4.11.9 Scoring script and dry run (2026-12-27, before the scoring)

The script `score_GM.py` is stored in `code_GM/` on the server and in `code_GM_slurm/` locally. Its hash is e25773ad6eca878a (first 16 hex digits of SHA-256). It implements A4.11.4 and A4.11.5. It reads the stored files read-only, needs no GPU and stops if a cell has fewer than 15 runs.

Dry run. The script ran on three runs of two cells (BUSI U-Net clean and BUS-BRA Attention U-Net mild), with the output in a temporary folder that was deleted unread. The row counts were as expected. G1 had 24 rows (12 per cell), the comparisons had 96 rows (48 per cell), D1 had 12 rows (6 per cell), and G4 had 4 rows. The stored randomization files hold the variant `gate_max` only, so G4 is reported for `gate_max` and not for `gate`. No result values were read.

The scoring runs once on all eight cells. The aggregate tables go to `GM_results/`. The result is recorded in a numbered addendum with every outcome.

### A4.11.10 Result of the gate map scoring (2026-12-27, post hoc, `score_GM.py` e25773ad6eca878a, run once)

The script ran once on all eight cells (15 runs each, 120 runs) and stopped normally. The tables are in `GM_results/` (validity, comparisons, randomization, descriptive, inventory, verdicts, scorer log). The primary map is `gate_max`. The analysis is post hoc and replaces no pre-specified outcome.

G1, validity against Sobel and random (blur baseline, 12 comparisons per cell).
- BUS-BRA U-Net and Attention U-Net: 24 of 24 comparisons passed in each architecture. Verdict supported.
- BUSI U-Net and Attention U-Net: 22 of 24 in each. Verdict not supported. The failed comparison is the same in all four BUSI cells, classification insertion AUC against Sobel. The mean differences are 0.000, -0.006, +0.003 and -0.010, and every interval includes zero.
- Against random, `gate_max` was better in every comparison of every cell.

G2, comparison with GEA-mid (24 comparisons per dataset and architecture, blur baseline). The verdict is not comparable in all four groups.
- BUS-BRA: share better or non-inferior 0.08 (U-Net) and 0.08 (Attention U-Net). GEA-mid was better in 19 and 20 of 24. `gate_max` was better only on insertion gain in one comparison per architecture, with no difference in the other.
- BUSI: shares 0.42 (U-Net) and 0.50 (Attention U-Net). GEA-mid was better in 12 and 10 of 24. `gate_max` was better on the pointing game in 7 of 8 comparisons and on top-k IoU in 5 of 8. GEA-mid was better on mass ratio in 8 of 8 and on insertion gain in 7 of 8.
- With the mean baseline, GEA-mid was better in 16 and 17 of 24 comparisons on BUS-BRA. On BUSI `gate_max` was first better in 12 and 15 of 24.

G3, comparison with Grad-CAM (counts only). Grad-CAM was better in 21 of 24 comparisons for both BUS-BRA architectures and in 15 and 14 of 24 for BUSI U-Net and Attention U-Net. `gate_max` was better in 2 to 4 of 24 in each group.

G4, weight randomization (final-step mean Spearman, limit 0.3).
- U-Net: passed in all four BUSI values (0.265, 0.127, 0.297, 0.180) and all four BUS-BRA values (0.274, 0.295, 0.273, 0.290). Two BUSI values and all BUS-BRA values are close to the limit.
- Attention U-Net: failed in all eight values (BUSI 0.315 to 0.399, BUS-BRA 0.359 to 0.412).

D1, descriptive. The channel-mean gate map (`gate`) beat random in 0 of 12 comparisons in each of the four groups, as expected from its inverted direction.

Reading by group under the rules of A4.11.6.
- BUS-BRA U-Net: beats the controls and passes the sanity check, so the map is validated there by these rules.
- BUS-BRA Attention U-Net: beats the controls but fails the sanity check, so it is not validated.
- BUSI U-Net: passes the sanity check and fails one comparison against Sobel per cell, so it is not shown to exceed the controls on classification insertion.
- BUSI Attention U-Net: fails both.

Overall. The gate map is a free explanation that localizes lesions better than random everywhere. It is comparable to GEA-mid in no group and is behind Grad-CAM in most comparisons. It is validated by the pre-set rules only in BUS-BRA U-Net. Its dependence on the trained weights is low in Attention U-Net, which supports the concern that it partly follows image structure there. The measure mass ratio has a scale of several units, so the margin of 0.02 is tight for it, as in the earlier studies.
