# E15 — extended low-false-alarm security evaluation (PROTOCOL v1.6, §0.2)

**Status: implemented and tested; run on the real scores; results below** (`analysis/e15_security.py` on the real saved scores). No
number is filled in before the outputs exist.

## Question

Does QMeL itself improve detection under strict false-positive constraints, or does the benefit come from the
similarity-based readout? The answer rests on two controls: the classical prototype counterpart (RBF-mean) and the
strong classical models (RF, RF-all), compared on identical rows.

## Method (fixed in protocol v1.6 before any result)

- **Data.**
  - Saved scores only: no retraining. The pooled tasks come from E14 (corrected); the original pooled scores are kept
    as a sensitivity analysis.
  - Checked first: the macro-F1 rebuilt from the saved scores (attack if score ≥ 0) must equal `metrics.csv` for
    every model and seed. This verifies row alignment, labels and score orientation.
- **Task groups, reported separately:** CIC ceiling; CIC non-ceiling families; ToN individual types; CIC pooled; ToN
  pooled. No multiclass task.
- **Benign calibration vs evaluation:** the 50,000-row large benign set is split by position into 25,000 calibration
  and 25,000 evaluation rows. The same rows are used for every model, seed and task of a dataset.
- **Operational threshold** (`qmelnids/oppoints.py`):
  - It is set from calibration scores only. The threshold t is the smallest calibration value with at most
    ⌊f · n_cal⌋ calibration scores strictly above it, and an alarm means score > t; ties at t are not alarms.
  - Tested: equal to brute force, with ties and bootstrap weights, and independent of the attack scores.
  - With discrete scores (RF has few distinct values), the achieved FPR can lie far below the target. This is why
    the achieved FPR, the false-positive count, the number of distinct scores and the ties at t are reported next to
    every recall. Two models are never described as operating at the same FPR when only their targets agree.
- **Retrospective matched-FPR recall** (kept separate): the same rule applied to the evaluation half itself, i.e. the
  highest recall at FPR ≤ f on the empirical ROC step function, without interpolation.
- **Threshold-free measures:** the standardised partial AUC for FPR ≤ 1% (McClish; equal to scikit-learn to 1e-12,
  tested) and the full AUC.
- **Uncertainty:**
  - 2,000 bootstrap replicates (500 for the partial AUC).
  - Each replicate resamples the test attacks, the calibration half and the evaluation half with identical indices
    for every model and seed, and shares the benign indices across the tasks of a dataset (same records).
  - Every threshold is recalibrated inside each replicate, and seeds are averaged inside each replicate.
  - Paired differences are computed inside the replicates. Intervals are percentile 95%.
- **Primary comparisons:**

  | Id | Comparison |
  |---|---|
  | L1 | A7 − A1 |
  | L2 | A7 − A4 |
  | L3 | A7 − RBF-mean |
  | L4 | A7 − RF |
  | L5 | A7 − RF-all |
  | L6 | A8 − A2 |
  | L7 | A12 − A3 |
  | L8 | A11 − A12 |

  - **Endpoints:** partial AUC is the primary endpoint; recall at 0.1%, 0.5% and 1% FPR are secondary.
  - **Inference:** a bootstrap p-value, with Holm over L1–L8 within each task group for the primary endpoint.
  - **Directional consistency:** tasks and task × seed pairs with a positive difference.
  - Everything else is exploratory; all 22 models are in the machine-readable outputs.
- **Pooled detectors:**
  - one common threshold per model, seed and target; recall per family, and missed rows;
  - macro-average and minimum family recall;
  - the share of detections coming from volumetric families (CIC DDoS/DoS/Mirai; ToN DDoS/DoS/scanning);
  - paired differences: A7 against A1, A4, RBF-mean, RF and RF-all, and A8 − A2.
- **Previously unmatched input representations:** recall separately for unmatched, matched same-class and
  matched-contradictory attack rows. The group sizes are verified to sum to the evaluated attack rows. Rare groups are
  reported with their sizes.
- **Prevalence sensitivity** (a calculation, not a measurement): precision at 0.1%, 1% and 5% attack prevalence from
  the recall and the achieved FPR.

## Outputs (`results/E15_<dataset>/`)

| File | Content |
|---|---|
| `e15_operating_points_per_seed.csv` | every model, task, seed and target |
| `e15_operating_points_summary.csv` | means, intervals, achieved FPR, counts, ties, distinct scores, partial AUC, AUC, precision at each prevalence |
| `e15_paired_comparisons.csv` | L1–L8 per group and endpoint |
| `e15_family_recall_*.csv`, `e15_family_paired.csv` | pooled detectors |
| `e15_input_groups_*.csv` | unmatched vs matched input representations |

## Results (outputs inspected 2026-12-28)

Files: `posthoc_outputs/23_e15_cic.txt`, `24_e15_ton.txt`. **Checks passed:** macro-F1 rebuilt from the saved scores
equals `metrics.csv` (difference 0.0); the input groups sum to the attack rows in every case; 2,000 replicates (500
for the partial AUC).

**Primary endpoint, partial AUC (FPR ≤ 1%): mean difference (tasks positive; task × seed pairs positive)**

| Comparison | CIC floods (3) | CIC families (4) | CIC pooled | ToN types (8) | ToN pooled |
|---|---|---|---|---|---|
| L1 A7 − A1 | +0.089 (3/3; 26/30) | +0.008 (2/4; 23/40) | +0.164 (10/10) | +0.033 (7/8; 67/80) | +0.132 (10/10) |
| L2 A7 − A4 | +0.064 (2/3; 21/30) | +0.004 (1/4; 20/40) | +0.150 (10/10) | +0.059 (6/8; 64/80) | +0.022 (7/10) |
| L3 A7 − RBF-mean | +0.015 (2/3; 20/30) | +0.017 (4/4; 35/40) | +0.073 (8/10) | +0.009 (3/8; 41/80) | +0.035 (10/10) |
| L4 A7 − RF | −0.057 (1/3; 9/30) | −0.112 (0/4; 0/40) | −0.019 (3/10) | −0.182 (1/8; 7/80) | −0.083 (1/10) |
| L5 A7 − RF-all | −0.100 (0/3; 3/30) | −0.098 (0/4; 1/40) | −0.053 (0/10) | −0.229 (0/8; 1/80) | −0.163 (0/10) |
| L6 A8 − A2 | −0.006 (1/3; 16/30) | −0.014 (1/4; 8/40) | −0.028 (4/10) | +0.048 (7/8; 49/80) | −0.022 (2/10) |
| L7 A12 − A3 | +0.153 (2/3; 23/30) | +0.038 (3/4; 29/40) | +0.031 (6/10) | +0.016 (6/8; 52/80) | +0.076 (9/10) |
| L8 A11 − A12 | +0.030 (2/3; 22/30) | −0.014 (1/4; 13/40) | +0.035 (7/10) | +0.027 (5/8; 56/80) | +0.018 (4/10) |

Every comparison has Holm p ≤ 0.044. **These p-values must be read with care:** the bootstrap resamples test rows and
keeps the ten trained models fixed, so it says that a difference would persist on other rows from the same capture, not
that it would persist after retraining. Where the pair counts are near one half (L6 on the CIC floods, L3 on ToN types,
L8 on ToN pooled) the direction is not stable and no claim is made.

**Reading**
- Normalised QMeL helps the fidelity rule at low false-alarm rates, clearly for the pooled tasks and the ToN types.
- The random forest is ahead of the best similarity-based quantum model in every group.
- The QSVM is weak here on ToN (partial AUC 0.590 fixed, 0.630 with normalised QMeL), although it has the best F1.
- Pooled detectors catch mostly volumetric attacks on CIC: at a 1% target, 84% of QMeL-FT detections and 85% of A7
  detections are DDoS, DoS or Mirai; web and brute force stay below 8% for both.
- Matched rows are caught far more often than unmatched rows on the CIC pooled task (A11 90% vs 35%; RF 95% vs 36%).
  Repeated feature vectors therefore raise the recall of every model, quantum and classical.
- The corrected and the original pooled sampling agree in direction for the CIC pooled task (L1–L8). On ToN, L3 changes
  sign (−0.003 original, +0.035 corrected) and L6 is near zero in the original.
