# E3 — ToN-IoT replication (2026-12-16)

**Setup.** F2 (33 inputs, one-hot), 4 qubits (4 mRMR features), 200 training rows per class, 10 seeds, 16 quantum
arms and 6 classical models, 10 tasks (100 jobs; all present in the analysis: 90 binary and 10 multiclass pairs). Analysis by the frozen rules (PROTOCOL v1.4):

- **Groups:** no ceiling group; binary (9 tasks, 90 pairs) and multiclass (Types9, 10 pairs) analysed separately, Holm
  within each table.
- **Sensitivity:** the binary analysis repeated without the near-threshold DDoS task (8 tasks, 80 pairs).

## Ceiling check with balanced stumps (decided before E3 was analysed)

- **CIC:** Mirai 0.993, DoS 0.966, DDoS 0.950, the same ceiling group. Balancing changed only BruteForce (0.619 →
  0.679; 4,501 vs 20,000 candidates), which stays far below 0.90.
- **ToN:** no ceiling task. DDoS 0.897764 is near threshold. MITM 0.333 → 0.775 with balanced weights, confirming that
  the unweighted value was an imbalance artefact.

## Replication of the CIC conclusions (binary ToN tasks vs CIC E1)

Median paired difference in test macro-F1 (wins / pairs). CIC E1 pooled its 5 binary tasks and the 8-class task; ToN
binary has 9 tasks.

| | Comparison | CIC E1 | ToN binary | ToN binary without DDoS | Replicates? |
|---|---|---|---|---|---|
| P1 | trained vs fixed encoding, VQC (A12 − A3) | +0.041 (58/60) | **+0.054 (88/90)** | +0.051 (78/80) | yes |
| P2 | HS-QMeL frozen vs end-to-end (A6 − A12) | −0.023 (8/60) | **−0.021 (19/90)** | −0.021 (19/80) | yes |
| P2 | normalised QMeL frozen vs end-to-end (A9 − A12) | −0.040 (5/60) | **−0.013 (29/90)** | −0.008 (28/80) | yes, smaller |
| P3 | HS-QMeL vs fixed, fidelity (A4 − A1) | −0.002 (26/60), n.s. | +0.018 (63/90) | +0.035 (57/80) | **no: helps on ToN** |
| P3 | normalised QMeL vs fixed, fidelity (A7 − A1) | +0.013 (48/60) | **+0.080 (88/90)** | +0.099 (78/80) | yes, much larger |
| P3 | end-to-end vs fixed, fidelity (A13 − A1) | +0.004 (36/60) | +0.038 (68/90) | +0.042 (60/80) | yes, larger |
| P3 | HS-QMeL vs fixed, QSVM (A5 − A2) | −0.027 (5/60) | **−0.016 (20/90)** | −0.011 (20/80) | yes |
| P3 | normalised QMeL vs fixed, QSVM (A8 − A2) | −0.011 (7/60) | **+0.019 (81/90)** | +0.021 (71/80) | **no: reversed** |
| P3 | end-to-end vs fixed, QSVM (A14 − A2) | +0.001 (36/60), n.s. | +0.006 (65/90) | +0.005 (56/80) | small effect on both |
| P4 | normalised pre-training + fine-tuning (A11 − A12) | 0.000, n.s. | +0.012 (69/90) | +0.012 (61/80) | no: small gain on ToN |
| P4 | HS pre-training + fine-tuning (A10 − A12) | +0.001, n.s. | +0.002, n.s. | +0.004 (Holm 0.036) | yes, no effect |
| P5 | joint regularisation (A15 − A12) | −0.001, n.s. | +0.002 (Holm 0.046) | +0.004 (Holm 0.012) | negligible on both |
| P6 | scales only vs full encoding (A16 − A12) | −0.022 (8/60) | **−0.016 (21/90)** | −0.015 (21/80) | yes |
| P7 | best quantum vs matched MLP | +0.020 (48/60), CI incl. 0 | −0.004 (39/90), CI incl. 0 | −0.006 (31/80), CI incl. 0 | **yes: no advantage** |
| P7 | best quantum vs best classical | −0.023 (8/60) | **−0.022 (13/90)** | −0.025 (8/80) | yes |

Every ToN binary row has Holm p < 0.05 except A10 − A12 (0.16); the two P7 rows and P5 have Holm p = 0.046, and the
P7 MLP interval includes 0. Removing DDoS changes no direction and no significance decision.

**Central table** (test macro-F1, pooled over the binary ToN tasks):

| Representation | Fidelity | QSVM | VQC |
|---|---|---|---|
| Fixed | 0.754 | 0.894 | 0.818 |
| HS-QMeL | 0.824 | 0.861 | 0.843 |
| Normalised QMeL | **0.869** | **0.921** | 0.851 |
| End-to-end | 0.815 | 0.903 | **0.873** |

### What replicates

- **The QSVM is the best readout in every row**, as on CIC.
- **Training the encoding helps the VQC** (P1), and the gates matter, not only rescaling (P6).
- **QMeL as a separate step is worse for a VQC than end-to-end training** (P2).
- **Normalised QMeL helps the fidelity classifier** (P3), six times more on ToN than on CIC.
- **The best classical model (RF in 89/90 cases) stays ahead**, by the same margin (−0.022 vs −0.023).
- **There is no robust advantage over the parameter-matched MLP.**

### What does not replicate

- **Normalised QMeL helps the QSVM on ToN** (+0.019, 81/90) but hurt it on CIC. On ToN the best quantum arm chosen on
  validation is A8 (normalised QMeL + QSVM) in 75 of 90 cases.
- **HS-QMeL helps the fidelity classifier on ToN** but had no effect on CIC.
- **So which representation suits the QSVM depends on the dataset.** The pattern "each readout prefers its own
  representation" holds for fidelity (normalised QMeL) and VQC (end-to-end) on both datasets, but not for the QSVM.

## Multiclass (Types9, 10 seeds)

- **Scores:** best quantum 0.845 (A8), RF 0.883, matched MLP 0.490.
- **Effects:**
  - QMeL helps the QSVM strongly: A8 − A2 +0.178, A5 − A2 +0.134, both 10/10.
  - Normalised QMeL helps fidelity: A7 − A1 +0.121, 10/10.
  - Training the encoding helps the VQC: A12 − A3 +0.053, 9/10. Holm p = 0.078, not significant after correction.
- **Power is limited:** with 10 pairs the smallest possible Wilcoxon p is 0.002. After Holm over 15 comparisons, the
  smallest adjusted p is 0.029.
- **The matched MLP (as many parameters as A12) fails on 9 classes** (0.490). The +0.355 lead of the best quantum model
  over it says more about that MLP's size than about quantum models.

## Operating points (binary, descriptive)

- **At 1% false alarms, RF detects most attacks** (0.61–0.98) and the best quantum model (mostly A8, a QSVM) much fewer
  in several tasks: DoS 0.20, injection 0.28, scanning 0.15.
- **The normalised QMeL fidelity classifier (A7) is the strongest quantum arm at low false-alarm rates.**
  - At 0.1% false alarms: backdoor 0.82 (RF 0.48), DDoS 0.71, scanning 0.64, all attacks 0.11 (RF 0.06).
  - As on CIC, A7 does better at strict operating points than its macro-F1 suggests.

## Geometry (RQ3)

- **Binary tasks:** state separation correlates strongly with test macro-F1 across task × seed.
  - D_HS, trace distance and KTA: ρ ≈ 0.6–0.95.
  - Normalised overlap correlates negatively: ρ ≈ −0.4 to −0.95.
  - These correlations pool tasks, so differences in task difficulty contribute.
- **Multiclass:** 10 points from one task (KTA undefined), too few to interpret.

## Diagnostic: train–test representation overlap (`analysis/overlap.py`)

Share of test rows identical to at least one of the 400–1,800 training rows, mean over seeds:

| Task | Reduced (4 features) | After angles | … of another class (reduced / angles) | Distinct training vectors |
|---|---|---|---|---|
| All attacks | 43.5% | 43.9% | 0.58% / 0.89% | 64% |
| Backdoor | 52.6% | 52.9% | 2.16% / 2.16% | 39% |
| DDoS | 0.0% | 0.5% | 0 / 0 | 100% |
| DoS | 67.3% | 67.3% | **0 / 2.98%** | 40% |
| Injection | 33.3% | 33.5% | 0 / 0 | 74% |
| MITM | 42.7% | 42.8% | 0.81% / 0.88% | 70% |
| Password | 64.9% | 64.9% | 0 / 0 | 47% |
| Scanning | 58.2% | 58.4% | 0.17% / 0.24% | 49% |
| Types9 | 58.7% | 58.9% | 6.74% / 6.84% | 48% |
| XSS | 25.9% | 25.9% | 0 / 0 | 80% |

- **No record is in both training and test** (the cleaning removed that). But reducing the 33 inputs to the 4 selected
  features (mostly byte counts) makes many different records identical: in most tasks 26–67% of the test rows look
  exactly like a training row. On ToN, part of every task is therefore recognising repeated feature vectors.
- **Contradictions are rare** (0–3% binary, 6.7% Types9). Matching rows are mostly of the same class, so they are easy
  test rows.
- **The angle transform adds a little overlap through clipping at the 1st/99th training percentiles.** In DoS it merges
  rows of different classes (0% → 2.98% of test rows contradicted).
- **Next diagnostic (no retraining):** macro-F1 of every model on matched vs unmatched test rows, from the saved test
  scores. This shows whether the quantum–classical gap comes from the novel rows. The same diagnostic on CIC (E1) gives
  the comparison.
