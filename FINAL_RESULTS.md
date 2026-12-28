# Final results and supported claims (2026-12-28)

The evaluation is closed. Sources: `posthoc_outputs/14, 17` (corrected benchmark), `23, 24` (E15), `26, 27` (E17 and
the 900-step control). Unless stated: test macro-F1, 4 qubits, 4 features, 200 training rows per class, 10 seeds,
pooled task from E14. Differences are in points (0.01 = 1 point). "9/9" = tasks with a positive mean difference.

**Status.** E1–E7, E12 (both datasets), E14, E15 and E17 are complete. **E16 (temporal robustness), E8, E11 (KTA
training) and E13 were not run.** E12, E14, E15 and E17 are post-hoc and must be labelled so in the paper.

## 1. Mean macro-F1 per encoding and readout (%)

| Encoding | CIC fidelity | CIC QSVM | CIC VQC | ToN fidelity | ToN QSVM | ToN VQC |
|---|---|---|---|---|---|---|
| Fixed | 74.1 | **81.1** | 74.0 | 72.0 | 87.3 | 77.6 |
| HS-QMeL (frozen) | 75.6 | 78.4 | 76.0 | 78.8 | 85.8 | 79.9 |
| Normalised QMeL (frozen) | **78.4** | 80.2 | 72.0 | **83.3** | **91.5** | 80.4 |
| End-to-end, 600 steps | 76.2 | 81.0 | 77.8 | 77.4 | 88.5 | 82.9 |
| End-to-end, 900 steps | – | – | **78.1** | – | – | 83.6 |
| HS-QMeL-FT | 76.9 | 80.8 | 78.0 | 79.6 | 90.0 | 84.0 |
| Normalised QMeL-FT | 77.5 | 80.3 | 78.0 | 81.5 | 91.2 | **85.1** |

Classical, same 4 features: RBF-SVM 81.3 / 88.3; random forest **83.7 / 95.1** (CIC / ToN).
Means mix binary and multiclass tasks and are descriptive only; every test below keeps them apart.

## 2. QMeL-FT (binary tasks; Holm-corrected p-values at seed level / task level)

| Comparison | CIC (8 tasks) | ToN (9 tasks) |
|---|---|---|
| VQC: normalised FT − frozen | **+5.8**, 8/8, <0.001 / 0.055 | **+4.2**, 9/9, <0.001 / 0.027 |
| VQC: HS FT − frozen | **+1.7**, 8/8, <0.001 / 0.055 | **+3.5**, 9/9, <0.001 / 0.027 |
| VQC: normalised FT − end-to-end 900 | −0.2, 3/8, 1.0 / 1.0 | **+1.2**, 9/9, <0.001 / 0.027 |
| VQC: HS FT − end-to-end 900 | −0.1, 3/8, 1.0 / 1.0 | 0.0, 6/9, 0.58 / 0.73 |
| QSVM: normalised FT − frozen | +0.1, 5/8, 0.78 / 0.64 | −0.2, 3/9, 0.008 / 0.30 |
| QSVM: HS FT − frozen | **+2.6**, 8/8, <0.001 / 0.039 | **+4.4**, 9/9, <0.001 / 0.020 |
| QSVM: normalised FT − fixed | **−0.8**, 0/8, <0.001 / 0.039 | **+2.5**, 9/9, <0.001 / 0.020 |
| Fidelity: normalised FT − frozen | −0.4, 2/8, 0.006 / 0.12 | **−1.5**, 1/9, <0.001 / 0.023 |
| Fidelity: HS FT − frozen | +0.8, 7/8, <0.001 / 0.12 | +0.8, 5/9, 0.024 / 0.16 |

Multiclass (one task per dataset, 10 seed pairs): VQC FT − frozen +7.8 (CIC) and +9.2 (ToN), 10/10 each; normalised
FT − end-to-end 900 +0.5 (not reliable) and **+4.4** (10/10); QSVM normalised FT − frozen +0.3 (not reliable) and
−1.3 (0/10); fidelity normalised FT − frozen −4.7 and −5.1 (0/10 each).

The 0.055 is the smallest corrected value possible with 8 tasks and 7 comparisons (7 × 2/2⁸).
A17–A20 use encodings with 300 + 600 updates, A13/A14 with 600: those contrasts are not equal-budget.

## 3. Low false-alarm rates (E15; mean over binary tasks, corrected pooled task)

| Model | Note | CIC recall @1% FPR | ToN recall @1% FPR | CIC pAUC | ToN pAUC |
|---|---|---|---|---|---|
| A2 fixed + QSVM | best quantum F1 on CIC | 47.1 | 28.7 | **0.701** | 0.590 |
| A8 normalised QMeL + QSVM | best quantum F1 on ToN | 44.1 | 37.8 | 0.689 | 0.630 |
| A7 normalised QMeL + fidelity | | 44.7 | 47.4 | 0.684 | **0.709** |
| A12 end-to-end VQC | | 47.9 | 39.7 | 0.684 | 0.671 |
| A11 normalised QMeL-FT VQC | | **48.4** | **47.7** | 0.693 | 0.698 |
| Random forest, same features | | 60.0 | 83.9 | 0.764 | 0.880 |
| Random forest, all features | | 61.1 | 92.1 | 0.777 | 0.931 |

(Bold = best quantum model shown. pAUC: standardised partial AUC up to 1% FPR; 0.5 = chance. No claim is made that the
small gaps between the leading quantum models are reliable.)

- **F1 and low-FPR rankings differ.** On ToN the QSVM on normalised QMeL has the best quantum F1 (91.5) but catches
  37.8% of attacks at 1% FPR, less than the fidelity rule on the same encoding (47.4%).
- **QMeL-FT vs end-to-end (L8, partial AUC):** better on ToN types (+0.027, 5/8 tasks, 56/80 pairs), the CIC floods
  (+0.030, 2/3) and both pooled tasks (+0.035, 7/10 seeds; ToN +0.018, only 4/10 seeds); **worse on the four hard CIC families** (−0.014, 1/4 tasks, 13/40 pairs).
  600-step end-to-end is used here, so it is not equal-budget.
- **Normalised vs HS QMeL, fidelity rule (L2):** better in all five groups (partial AUC +0.004 to +0.150), but in the
  CIC families only 1 of 4 tasks is positive.
- **Random forest is ahead** of A7 in every group (partial AUC −0.019 to −0.182). At a 0.1% target on the CIC
  pooled task A7 catches more (25.5% vs 12.9%), but this is **not** evidence that A7 is better: the forest ran at a
  stricter threshold, probably because of tied scores (achieved FPR 0.017% vs 0.060%), and its partial AUC is higher (0.700 vs 0.680).
- **Hard families stay hard.** With 1% false alarms, brute force, web, recon and spoofing are caught in under 31% of
  cases by every quantum model on their own tasks. In the CIC pooled detector, about 84% of QMeL-FT's detections are
  DDoS, DoS or Mirai.
- **Intervals.** The bootstrap resamples test rows and keeps the ten trained models fixed; it does not cover training
  variability. Read each interval together with the count of positive task × seed pairs.

## 4. Claims

| # | Claim | Verdict |
|---|---|---|
| 1 | Fine-tuning a QMeL encoding with the VQC beats freezing it | **Supported**: 19/19 tasks, both losses |
| 2 | QMeL pre-training beats end-to-end training of the VQC at equal steps | **ToN only**, normalised loss on every task, HS only on 9 classes; no effect on CIC |
| 3 | HS-QMeL-FT beats frozen HS-QMeL | **Supported** for VQC and QSVM (19/19 each; CIC 8-class QSVM not reliable); mixed for fidelity |
| 4 | Normalised QMeL-FT beats frozen normalised QMeL | **VQC only** (19/19). No gain with the QSVM; a loss with the fidelity rule |
| 5 | The best way to train the encoding depends on the readout | **Supported** on both datasets (main message) |
| 6 | Normalised overlap is a better QMeL loss than HS when the encoding is frozen | **Supported** for fidelity and QSVM (19/19 each). **Not** for the frozen VQC (CIC 0/9, ToN 6/10) |
| 7 | QMeL improves the QSVM over a fixed encoding | **ToN only**, normalised loss (10/10); on CIC the fixed encoding is at least as good |
| 8 | QMeL-FT is the best quantum model | **Not supported** for F1: QSVMs lead |
| 9 | Any quantum model beats strong classical models | **Not supported**: random forest leads on average on both datasets |
| 10 | Quantum advantage, real-time use, hardware feasibility, robustness over time, transfer between networks | **Not tested; do not claim** |
| 11 | Joint training of encoding and ansatz is new | **Do not claim**: it is ordinary end-to-end training. The possible novelty is the controlled comparison and the readout-dependent finding; literature check pending |

## 5. Interpretation (hypothesis, not a result)

The normalised loss optimises similarities between states, which is what a kernel or a fidelity rule reads. Fine-tuning
optimises one measured output of one circuit, so it can give up part of that similarity structure. This fits the
pattern in Section 2 but was not tested directly.
