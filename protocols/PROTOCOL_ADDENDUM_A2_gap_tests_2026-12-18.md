# Protocol addendum A2: tests that fill the stated gaps (written 2026-12-18, before the runs)

All tests below are post hoc and exploratory. They use trained checkpoints and saved per-image results only. No model is retrained, no test image is used to choose anything, and each test is run once. Every outcome will be reported, whatever it shows.

## T1. Regime difference (Limitations: "No test of the difference between the clean and the augmented regime")
Data: per-image Dice from the 15 runs of ReLU, FReLU and SAGA in each regime (the same folds, seeds and test images in both regimes). Quantity: (SAGA minus comparator, mild) minus (SAGA minus comparator, clean), for the comparators ReLU and FReLU, on lesion Dice (E1), and the same for the E2 mean Dice drop. Method: the two-level bootstrap of the main analysis (images, then seeds), 95% interval, 2000 resamples. Decision rule: a regime difference is claimed only if the interval excludes zero.

## T2. Equivalence (Limitations: "Non-significant differences are not evidence of equality")
Quantity: E1 (SAGA minus ReLU and SAGA minus FReLU) in each regime. Margin: plus or minus 0.02 Dice, set now (about one run-level SD of lesion Dice, 0.02 to 0.03 in Table 1). Method: two one-sided tests at the 5% level, that is the 90% bootstrap interval from the same bootstrap. Decision rule: equivalence is claimed only if the 90% interval lies inside the margin. Otherwise the result is "not shown equivalent".

## T3. Dataset counts (open item: 386 lesion and 64 normal images)
Count images by label in the per-image files of one run per fold, check against the label field and the image identifiers, and compare with the numbers in the paper.

## T4. Attribution runtime (Limitations: "Attribution runtime was not measured")
Median wall time per image for GEA-mid, full GEA, Grad-CAM and saliency on the segmentation task, batch size 1, idle RTX 6000 Ada, 10 rounds of 50 images each, one trained SAGA checkpoint (fold 0, seed 0, clean regime).

## T5. Classical baseline (Limitations: "No classical, non-learned segmentation baseline")
Otsu threshold on the Gaussian-smoothed image (sigma 2 px, dark-lesion polarity), largest connected component, no parameter tuned on any image. Applied to the test images of all five folds. Reported: lesion Dice, HD95 and the false-detection rate on normal images, to sit beside Table 1.

## Not testable here
Check of the saga2026 operator definition against the original paper (the paper text is not on the server). Patient-level leakage (the dataset has no patient identifiers). Stage 2 of addendum A1 (it was not triggered).

## Results (appended after the runs, 2026-12-18)
Server folder gap_tests/ (gap_tests.py, gap_T4T5.py, T1_regime_difference.csv, T2_equivalence.csv, T3_counts.json, T4_attribution_runtime.json, T5_classical_summary.json, T5_classical_per_image.csv, logs). The E1 and E2 means and intervals of the main analysis were reproduced exactly by the new script before the tests were read.
- T1 regime difference (mild minus clean): E1 vs ReLU +0.0041 [-0.0137, +0.0218]; E1 vs FReLU +0.0112 [-0.0059, +0.0287]; E2 vs ReLU -0.0592 [-0.0892, -0.0281] (interval excludes zero); E2 vs FReLU +0.0094 [-0.0848, +0.0791].
- T2 equivalence, margin 0.02, 90% intervals: clean vs ReLU [+0.0010, +0.0279] not shown; clean vs FReLU [-0.0226, +0.0033] not shown; mild vs ReLU [+0.0078, +0.0295] not shown; mild vs FReLU [-0.0098, +0.0139] equivalent.
- T3 counts: 450 images = 64 normal, 222 benign, 164 malignant (386 with a lesion). Confirms the paper.
- T4 attribution runtime (RTX 6000 Ada, ms per image, median of 10 rounds): forward 3.39, one input-gradient pass 14.26, full attribution call (all maps) 39.72. Round ranges under 7%.
- T5 classical baseline (Otsu): lesion Dice 0.189 (SD over folds 0.013), HD95 162.6, false-detection rate on normal images 1.00 (all 64).
Deviation: T4 timed the whole explain() call, which computes all maps at once, so GEA and the post hoc maps could not be timed separately.
