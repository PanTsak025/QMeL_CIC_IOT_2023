# E15 — extended low-false-alarm security evaluation (PROTOCOL v1.6, §0.2)

**Status: implemented and tested; results PENDING** (`analysis/e15_security.py` on the real saved scores). No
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

## Results — PENDING
