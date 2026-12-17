# E1 — main benchmark on CIC-IoT-2023 (2026-12-15)

**Setup.** Feature set F2, 4 qubits (4 mRMR features), 200 training rows per class, 10 seeds, 16 quantum arms and
6 classical models, 9 tasks (90 jobs). The statistics use the 6 comparison tasks: Recon, Spoofing, BruteForce, Web,
all-attacks and 8-class; the flood tasks are the ceiling group. Each comparison has 60 pairs (6 tasks × 10 seeds), with
Holm correction over all 16 comparisons and a 95% bootstrap interval over tasks.

**Timing note.** 8 jobs (Web seed 9, all-attacks seeds 0–6) ran about 12× slower at the same time because of a
machine-level slowdown. Their results are unaffected; their timings are excluded from cost estimates.

## Main results (test macro-F1, comparison tasks)

| | Comparison | Median diff. | Wins | 95% CI (mean) | Holm p | Reading |
|---|---|---|---|---|---|---|
| P1 | trained vs fixed encoding, VQC (A12 − A3) | **+0.041** | 58/60 | [+0.032, +0.057] | < 0.001 | training the encoding helps the VQC |
| P2 | HS-QMeL then frozen vs end-to-end (A6 − A12) | **−0.023** | 8/60 | [−0.037, −0.005] | < 0.001 | QMeL as a separate step is worse for a VQC |
| P2 | normalised QMeL then frozen vs end-to-end (A9 − A12) | **−0.040** | 5/60 | [−0.069, −0.026] | < 0.001 | even more so with the normalised cost |
| P3 | HS-QMeL vs fixed, fidelity (A4 − A1) | −0.002 | 26/60 | [−0.012, +0.031] | 1.0 | no effect |
| P3 | **normalised QMeL vs fixed, fidelity (A7 − A1)** | **+0.013** (mean +0.036) | 48/60 | [+0.004, +0.076] | < 0.001 | **QMeL helps the readout it was designed for** |
| P3 | end-to-end encoding vs fixed, fidelity (A13 − A1) | +0.004 | 36/60 | [−0.001, +0.025] | 0.026 | small |
| P3 | HS-QMeL vs fixed, QSVM (A5 − A2) | **−0.027** | 5/60 | [−0.039, −0.018] | < 0.001 | QMeL harms the QSVM |
| P3 | normalised QMeL vs fixed, QSVM (A8 − A2) | **−0.011** | 7/60 | [−0.021, −0.009] | < 0.001 | QMeL harms the QSVM |
| P3 | end-to-end encoding vs fixed, QSVM (A14 − A2) | +0.001 | 36/60 | [−0.004, +0.007] | 1.0 | no effect |
| P4 | HS pre-training + fine-tuning vs end-to-end (A10 − A12) | +0.001 | 32/60 | [−0.004, +0.009] | 1.0 | no effect |
| P4 | normalised pre-training + fine-tuning vs end-to-end (A11 − A12) | 0.000 | 30/60 | [−0.004, +0.009] | 1.0 | no effect |
| P5 | QMeL as regulariser vs end-to-end (A15 − A12) | −0.001 | 27/60 | [−0.006, +0.007] | 1.0 | no effect |
| P6 | scales only vs full trainable encoding (A16 − A12) | **−0.022** | 8/60 | [−0.049, −0.015] | < 0.001 | the trainable gates matter, not only rescaling |
| P7 | best quantum vs matched MLP (both chosen on validation) | +0.020 | 48/60 | [−0.006, +0.086] | < 0.001 | ahead per pair, but the interval over tasks includes 0: task-dependent |
| P7 | best quantum vs best classical | **−0.023** | 8/60 | [−0.071, −0.010] | < 0.001 | classical (mostly RF) is better |

**Central table (pooled over the comparison tasks, test macro-F1):**

| Representation | Fidelity | QSVM | VQC |
|---|---|---|---|
| Fixed | 0.648 | **0.720** | 0.634 |
| HS-QMeL | 0.653 | 0.691 | 0.656 |
| Normalised QMeL | **0.683** | 0.706 | 0.630 |
| End-to-end | 0.658 | **0.721** | 0.677 |

- **The readout matters more than how the encoding is trained.** The QSVM column is best in every row. The best quantum
  arm chosen on validation is a QSVM arm in 55 of 60 cases (A2 22, A14 18, A8 11, A5 4).
- **Each readout prefers a different representation:** fidelity → normalised QMeL; VQC → end-to-end; QSVM → fixed or end-to-end.

## Geometry (validation rows)

- **Normalised QMeL separates the classes most:** the lowest normalised overlap in every task (e.g. all-attacks
  0.094 vs 0.249 fixed; Spoofing 0.673 vs 0.946).
- **HS-QMeL mainly tightens the classes:** the highest purities, and its overlap often rises (e.g. Spoofing 0.461 vs
  0.389 fixed). This confirms the pilot.
- Across tasks, lower overlap goes with higher F1 for the fixed encoding (Spearman −0.84 for fidelity and VQC). This
  mostly reflects how hard each task is; a within-task analysis is needed before any causal reading.

## Security (binary tasks; thresholds calibrated on benign calibration rows)

- The achieved false-alarm rates match the targets (0.8–1.0% for the 1% target; ≈ 0.1% for 0.1%): the calibration works.
- **At 1% false alarms, detection on the non-flood tasks is low for every model:** Recon ≤ 0.26 (best: LogReg; A12 0.23),
  Web ≤ 0.15, BruteForce ≤ 0.33 (A12 0.31), Spoofing RF 0.67 vs best quantum arm 0.18 (A14).
- **All-attacks:** RF-all 0.51, RF 0.46, normalised QMeL + fidelity (A7) 0.41 and A11 0.41 (the best quantum arms).
  At 0.1% false alarms A7 detects 0.28 vs RF 0.23 (descriptive, one task).
- At 1% attack prevalence, precision is 0.05–0.36 on these tasks: most alarms would be false (base-rate effect).

## Ceiling group

DDoS, DoS and Mirai reach 0.98–0.996 with most models. Exceptions: normalised QMeL + frozen VQC (A9) 0.85–0.96, and the
fixed VQC (A3) 0.92–0.94.

## What E1 did not settle, and where it was answered

- **Dependence on lab artefacts:** E2 (Appendix E).
- **Other qubit counts and training sizes:** E4 and E5 (Appendices F, G).
- **Another dataset:** ToN-IoT, E3, E6 and E7 (Appendices H, I).
- **The 20-fresh-seed confirmation (E13):** deferred in protocol v1.1. The ToN replication serves as the independent
  check instead.
