# Protocol addendum A3: is the gain of SAGA over ReLU due to spatial context or to the gate? (written 2026-12-18, before the runs)

Claim under test (paper, conclusion): "The gain of SAGA over ReLU is better explained by its spatial-context operator than by the gate, although this was not tested directly." Status: post hoc, exploratory.

## Why the existing data do not settle it
FReLU (gate fixed to one) keeps the spatial context and removes the gate. SAGA is not distinguishable from FReLU, so the gate adds nothing measurable. That does not show that the spatial context is what helps. A control is needed that keeps the gate and removes the spatial context.

## Variants (new, code copy code_A3 on the server)
- saga_k1: SAGA with the depthwise 3x3 convolution replaced by a depthwise 1x1 convolution. The gate and the residual amplification term stay. No spatial neighbourhood is used.
- frelu_k1: FReLU with the depthwise 3x3 replaced by a depthwise 1x1 convolution (no gate, no spatial context).
Existing runs used as references, same code path and settings: relu, frelu, saga.

## Stage 1 (validation images only, test images never used)
Fold 0, seeds 0 to 2, both regimes (aug_speckle 0.0 and 0.025), learning rate 3e-4, all other settings as in the main study. 12 new runs. Outcome: lesion Dice on the validation images of fold 0, mean over the three seeds.
Predictions (the 0.01 threshold is the one used in addendum A1):
- P1 spatial context helps: (saga minus saga_k1) >= 0.01 and (frelu minus frelu_k1) >= 0.01.
- P2 the gate without spatial context does not reproduce the gain: (saga_k1 minus relu) < 0.01.
- P3 the gate adds nothing given the context: |saga minus frelu| < 0.01.
Decision rule: the claim is "supported on validation images" only if P1, P2 and P3 all hold in the mild regime and the signs of P1 agree in the clean regime. "Partly supported" if P1 holds for one pair only. Otherwise "not supported". The mild regime is primary because the gain over ReLU appeared there.

## Stage 2 (conditional)
Run only if Stage 1 gives "supported". Train saga_k1 on all five folds and three seeds in both regimes with the test split evaluated once (30 runs). Compare saga minus saga_k1 on test lesion Dice (E1 method: two-level bootstrap, 95% interval). The wording in the paper follows this result. If Stage 2 is not run, the paper states the claim only as a validation-set finding or drops it.

## Limits stated now
One fold and three seeds on about 60 validation images give a noisy estimate. A difference below 0.01 cannot be told from noise. Stage 1 cannot confirm the claim for the test data.

## Stage 1 result (appended 2026-12-19, after scoring; 12 new runs, 72 validation images, fold 0, 3 seeds, test images not used)
Mean validation lesion Dice (SD over seeds):

| Variant | Mild (0.025) | Clean (0.0) |
|---|---|---|
| relu | 0.7208 (0.0078) | 0.7260 (0.0126) |
| frelu | 0.7334 (0.0066) | 0.7474 (0.0149) |
| frelu_k1 | 0.7136 (0.0059) | 0.7223 (0.0113) |
| saga | 0.7426 (0.0129) | 0.7411 (0.0194) |
| saga_k1 | 0.7023 (0.0156) | 0.7214 (0.0109) |

Predictions:
- P1 (spatial context helps, both pairs >= 0.01): mild saga minus saga_k1 = +0.040, frelu minus frelu_k1 = +0.020. Clean +0.020 and +0.025. Holds in both regimes, same sign.
- P2 (saga_k1 minus relu < 0.01): mild -0.019, clean -0.005. Holds.
- P3 (|saga minus frelu| < 0.01): mild 0.009, clean 0.006. Holds.
Decision rule outcome: SUPPORTED on validation images.
Per-seed signs: mild saga minus saga_k1 +0.042, +0.029, +0.050 and frelu minus frelu_k1 +0.023, +0.020, +0.017 (all positive). Clean saga minus saga_k1 +0.008, +0.054, -0.003 and frelu minus frelu_k1 +0.020, +0.050, +0.005 (less consistent).
Caveats: seed SD (0.006 to 0.019) is as large as several of the differences. The k1 variants also have fewer parameters and a smaller receptive field, so the control removes more than "spatial context" alone. Both k1 variants fall below ReLU in the mild regime, so P2 is met partly because the 1x1 operators hurt. This is validation evidence only.
Stage 2 (test, saga_k1, 5 folds x 3 seeds x 2 regimes = 30 runs) was NOT run. The paper's wording must stay at "validation-set finding" until it is run.
Server files: study_A3/stage1_validation.csv, study_A3/eval_A3.py, code_A3/ (models.py patched, run_A3.sh).

## Stage 2 result (test split, run once, 2026-12-19)
Thirty runs finished (saga_k1, 5 folds x 3 seeds x 2 regimes, no failures). Files: `study_A3_stage2/` on the server (`stage2_results.csv`, `score_A3.py`). Test lesion Dice, 386 images, two-level bootstrap (images x seeds, 2000 resamples).
- SAGA minus saga_k1: clean +0.0184 [+0.0010, +0.0359], mild +0.0338 [+0.0191, +0.0492]. Both intervals exclude zero.
- saga_k1 minus ReLU: clean -0.0040 [-0.0176, +0.0087], mild -0.0153 [-0.0275, -0.0032].
- saga_k1 minus FReLU: clean -0.0270 [-0.0429, -0.0118], mild -0.0312 [-0.0474, -0.0154].
- Mean Dice: saga_k1 0.707 (clean), 0.701 (mild). SAGA 0.726 and 0.735. Parameters 9,013,700 against 9,039,300.
Outcome by the pre-set comparison: replacing the 3x3 depthwise convolution by 1x1 lowered Dice in both regimes, and saga_k1 did not exceed ReLU. The statement "the gain over ReLU is better explained by the spatial operator than by the gate" is supported for SAGA. Limits: the 1x1 variant also changes the receptive field, the FReLU 1x1 control was run on validation images only (Stage 1), and the clean-regime lower bound is close to zero (+0.001). The clean regime SAGA gain over ReLU was itself not significant, so the supported statement is about the mild-regime gain and the regime-pooled direction. The Stage 2 wording is in the manuscript Methods, Results (Post hoc checks), Discussion, Conclusion, abstract and Limitations.
