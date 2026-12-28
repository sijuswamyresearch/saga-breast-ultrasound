# Protocol addendum A1 (DRAFT, not started). 2026-12-18
Status: written before any run. Original protocol (ANALYSIS_PLAN.md) and all results so far stay unchanged and are reported in full.

## Why
Post hoc finding (gate_distribution/gate_dist.csv): learned gates stay near their initial 0.88 outside the deepest layers (mean 0.864), so SAGA behaves like FReLU. No code bug was found in the SAGA operator, FReLU, the optimizer or the evaluation path (checked 2026-12-18). The one real bug found (external mask loader) is fixed and re-run. The near-constant gate is a design property: zero-initialized gate weights, bias +2 (sigmoid slope 0.105 at the start), no loss term that rewards gate variation.

## Question
Does a gate that starts less open, or that learns faster, give SAGA a Dice or speckle-robustness benefit over FReLU on Curated BUSI?

## Variants (SAGA only, one change each; FReLU and default SAGA as references)
- V1: init_bias = 0 (gate starts at 0.50).
- V2: init_bias = -1 (gate starts at 0.27).
- V3: default init, learning rate x10 on the gate convolution only.
Code change needed: pass init_bias and a gate learning-rate multiplier from train.py to the SAGA layers. No other change.

## Stage 1 (selection, validation images only)
Fold 0, seeds 0-2, both regimes (aug_speckle 0.0 and 0.025), 100 epochs, learning rate as in the main study. Test images are not touched.
Outcome: validation Dice and, in the shallow layers, the SD of the gate.
Advance rule: a variant advances only if its mean validation Dice exceeds both default SAGA and FReLU by at least 0.01 (the smallest effect set in ANALYSIS_PLAN.md) in both regimes AND its shallow-layer gate SD is above 0.10. If none advances, stop and report that no variant helped.

## Stage 2 (confirmation, run once)
Advancing variant(s) only: 5 folds x 3 seeds in both regimes. Endpoints E1 (Dice) and E2 (speckle Dice drop) against ReLU and FReLU, with the same bootstrap, Wilcoxon and Holm rules. The Holm family is enlarged by the number of variants tested, and the corrected and uncorrected results are both shown.

## Reporting
Labelled "post hoc" in the paper. It never replaces the pre-specified SAGA results or the title audit. Every variant is reported, including failures. The gate-distribution analysis is repeated for the variants.

## Decision on claims
Only if a variant passes Stage 2 may the paper say the gate can help. Otherwise the current wording stays.

## Stage 1 result (run 2026-12-18, validation images only, fold 0, seeds 0-2)
Server: study_A1/stage1_validation.csv (code copy code_A1/, nothing else changed). Mean validation lesion Dice (shallow-layer gate SD):

| Variant | Clean (aug 0.0) | Mild (aug 0.025) |
|---|---|---|
| FReLU (reference) | 0.747 | 0.733 |
| SAGA default (reference) | 0.741 (0.026) | 0.743 (0.028) |
| V1 init_bias 0 | 0.728 (0.073) | 0.739 (0.076) |
| V2 init_bias -1 | 0.731 (0.080) | 0.733 (0.085) |
| V3 gate lr x10 | 0.748 (0.196) | 0.729 (0.206) |

Decision (rule fixed above): no variant beats both FReLU and default SAGA by 0.01 Dice in either regime. Only V3 reaches a shallow-layer gate SD above 0.10, and it has no Dice gain. No variant advances, Stage 2 is not run, and the test images were not used.
Reading: a gate that varies more (V3, SD about 0.2) does not improve Dice, so the lack of benefit is not explained by an under-trained gate. Limits: one fold, three seeds, validation images only, three variants.
