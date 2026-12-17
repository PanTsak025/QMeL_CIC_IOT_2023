# Post-hoc analyses (PROTOCOL v1.5) — results (2026-12-17)

Everything here is post-hoc and labelled so in the paper. The registered analyses (E1–E7 reports) are unchanged and
come first. Sources: `posthoc_outputs/1–7_*.txt` (outputs of the commands in README section 5).

**Holm families.** The seed-level Holm values printed by `task_level.py` on ToN include the three E12 rows (18 tests
instead of 15), so a few differ slightly from the registered E3 table (e.g. P5 0.061 vs 0.046). The registered values
are those of the E3 report.

---

## 1. Within-task geometry (RQ3)

For every task and seed: change against the fixed encoding of the same task, for each of the three learned
representations (HS-QMeL, normalised QMeL, end-to-end). Within-task ρ = Fisher-z mean of the per-task Spearman ρ
(95% bootstrap over tasks). "Tasks" = tasks whose ρ has the expected sign (more separation → higher F1: positive for
trace distance, KTA and D_HS, negative for normalised overlap); for purity, which has no expected sign, the tasks
with ρ > 0. Pooled = the old correlation of levels
over tasks.

### Binary tasks

| Readout | Geometry change | CIC (5 tasks) within-task ρ | tasks | ToN (9 tasks) within-task ρ | tasks | pooled level ρ (CIC / ToN) |
|---|---|---|---|---|---|---|
| fidelity | trace distance ↑ | **+0.39** [+0.27, +0.50] | 5/5 | **+0.69** [+0.47, +0.82] | 9/9 | 0.93 / 0.93 |
| fidelity | normalised overlap ↓ | **−0.34** [−0.50, −0.15] | 5/5 | **−0.66** [−0.78, −0.49] | 9/9 | −0.85 / −0.84 |
| fidelity | KTA ↑ | +0.17 [−0.14, +0.46] | 4/5 | **+0.59** [+0.43, +0.74] | 9/9 | 0.90 / 0.91 |
| fidelity | D_HS ↑ | −0.31 [−0.63, +0.08] | 1/5 | −0.17 [−0.45, +0.14] | 5/9 | 0.73 / 0.79 |
| fidelity | purity ↑ | **−0.50** [−0.70, −0.25] | 0/5 | **−0.49** [−0.67, −0.25] | 2/9 | 0.17 / 0.16 |
| QSVM | trace distance ↑ | −0.15 [−0.30, +0.01] | 1/5 | **+0.61** [+0.49, +0.71] | 9/9 | 0.65 / 0.78 |
| QSVM | normalised overlap ↓ | +0.24 [+0.06, +0.40] | 1/5 | **−0.56** [−0.69, −0.43] | 9/9 | −0.52 / −0.62 |
| QSVM | KTA ↑ | **−0.44** [−0.62, −0.26] | 0/5 | **+0.38** [+0.15, +0.56] | 7/9 | 0.57 / 0.68 |
| QSVM | D_HS ↑ | **−0.47** [−0.53, −0.42] | 0/5 | **−0.47** [−0.60, −0.32] | 0/9 | 0.47 / 0.50 |
| QSVM | purity ↑ | **−0.37** [−0.48, −0.21] | 0/5 | **−0.72** [−0.79, −0.65] | 0/9 | 0.15 / 0.01 |
| VQC | trace distance ↑ | **−0.45** [−0.63, −0.24] | 0/5 | +0.10 [−0.14, +0.31] | 5/9 | 0.61 / 0.77 |
| VQC | normalised overlap ↓ | **+0.53** [+0.32, +0.69] | 0/5 | −0.07 [−0.26, +0.12] | 5/9 | −0.50 / −0.60 |
| VQC | KTA ↑ | −0.31 [−0.47, −0.12] | 0/5 | +0.14 [+0.02, +0.30] | 6/9 | 0.65 / 0.76 |

The fixed-effects slopes (change in F1 per 1 SD of geometry change, task means removed) agree in sign and in which
intervals exclude 0; e.g. fidelity, trace distance: CIC +0.008 [+0.002, +0.016], ToN +0.037 [+0.016, +0.059] per SD.
Without DDoS (ToN, 8 tasks) no conclusion changes; the largest change is fidelity D_HS (−0.17 → −0.07, still n.s.).

### Multiclass (one task each; intervals resample seeds)

- **CIC 8-class, fidelity:** trace distance +0.84, normalised overlap −0.63, purity −0.82, D_HS −0.75.
- **ToN Types9:**
  - fidelity: trace distance +0.70, normalised overlap −0.70;
  - QSVM: trace distance +0.96, normalised overlap −0.95, purity −0.92.
- **VQC:** weak and mixed on both datasets.

### Reading

1. **Pooled correlations overstate the link.** For D_HS the pooled level correlation (0.73–0.79) becomes zero or
   negative within tasks. Easy tasks have both large separation and high F1, so the pooled correlation reflects task
   difficulty, not the representation.
2. **For the fidelity classifier, separation is associated with the gain within tasks, on both datasets**
   **[wording corrected v1.6: association, not causation].**
   - Representations with larger trace distance and lower normalised overlap than the fixed encoding give larger F1
     gains: 5/5 CIC and 9/9 ToN tasks, and the multiclass tasks too.
   - This is the readout whose decision is the overlap itself, so an association is plausible. The trace distance
     bounds the optimal discrimination of the two class states, which motivates it as a predictor; this does not make
     the observed association causal.
3. **Tightening the classes does not help.** Higher purity goes with lower F1 for the fidelity classifier and the QSVM
   on both datasets.
   - D_HS = Tr ρ² + Tr σ² − 2 Tr ρσ rewards purity. That is why its *unnormalised* growth predicts nothing (fidelity)
     or predicts losses (QSVM, 0/5 and 0/9 tasks).
   - It explains the HS-QMeL results: HS-QMeL raises purity, and it hurts the QSVM on both datasets.
4. **For the QSVM it depends on the dataset**, mirroring the P3 reversal: separation helps on ToN (trace distance
   +0.61, 9/9) and not on CIC (−0.15; KTA −0.44, 0/5).
5. **For the VQC, encoding geometry does not explain the gains.**
   - On ToN there is no association.
   - On CIC the association is reversed: the most separated encoding (normalised QMeL, frozen) gives the worst VQC.
   - A trained readout does not use separation built beforehand, which is consistent with P2.
6. **Seed-to-seed variation within one representation** shows the same signs for the fidelity classifier (trace
   distance median ρ +0.25 CIC, +0.46 ToN) but weaker. Most of the within-task signal comes from the choice of
   representation.

**RQ3 answer (post-hoc).** Geometry explains detection within tasks only for the readout that reads geometry directly
(fidelity), and only through normalised separation (trace distance, normalised overlap), not through D_HS or purity.

---

## 2. Dependence-aware statistics (task level next to the registered seed level)

The task level uses one mean per task, the number of tasks favouring the first arm, an exact Wilcoxon test over tasks
with Holm, and a bootstrap over tasks. The smallest possible task-level p is 0.0625 with 5 tasks (CIC binary) and
0.0039 with 9 (ToN binary). After Holm over 15–18 comparisons, **no task-level result can reach 0.05 on either dataset**
(ToN: 15 × 0.0039 = 0.059; 18 × 0.0039 = 0.070). **[corrected v1.6;** the earlier text said "one needs all 9 tasks plus
a margin on ToN", which was wrong**]**. In the 9-row interaction table the floor is 0.035, so interaction contrasts
can reach 0.05. **Agreement across tasks and the task-level interval are therefore the
informative quantities.**

| Comparison | CIC binary: seed-level wins | tasks agreeing | task-level 95% CI | ToN binary: seed-level wins | tasks | task-level 95% CI |
|---|---|---|---|---|---|---|
| P1 A12 − A3 | 48/50 | 5/5 | [+0.032, +0.042] | 88/90 | 9/9 | [+0.046, +0.065] |
| P2 A6 − A12 | 8/50 | 4/5 | [−0.026, −0.002] | 19/90 | 8/9 | [−0.057, −0.009] |
| P2 A9 − A12 | 5/50 | 5/5 | [−0.066, −0.021] | 29/90 | **5/9** | [−0.040, −0.006] |
| P3 A7 − A1 | 38/50 | 4/5 | [+0.002, +0.049] | 88/90 | 9/9 | [+0.059, +0.181] |
| P3 A5 − A2 | 3/50 | 5/5 | [−0.040, −0.022] | 20/90 | 8/9 | [−0.063, −0.011] |
| P3 A8 − A2 | 7/50 | 5/5 (harm) | [−0.022, −0.009] | 81/90 | 9/9 (gain) | [+0.012, +0.045] |
| P4 A11 − A12 | 22/50 | 2/5 | [−0.003, +0.004] | 69/90 | 9/9 | [+0.005, +0.038] |
| P6 A16 − A12 | 8/50 | 5/5 | [−0.025, −0.015] | 21/90 | 8/9 | [−0.026, −0.007] |
| P7 best quantum − MLP | 38/50 | **4/5** | [−0.014, +0.024] | 39/90 | **4/9** | [−0.039, +0.004] |
| P7 best quantum − best classical | 8/50 | 4/5 | [−0.074, −0.006] | 13/90 | 9/9 | [−0.060, −0.011] |

("tasks agreeing" = tasks whose mean has the sign of the overall effect; for A11 − A12 on CIC and best quantum −
MLP, which have no clear overall sign, the number of tasks with a positive mean.)

**Reading.**
- **Robust at the task level** (all or all but one task agree, and the interval excludes 0 on both datasets): P1, P2
  for HS-QMeL, P3 normalised QMeL for fidelity, P3 HS-QMeL for the QSVM (harm), P6, and the classical lead.
- **Weaker than the pooled test suggested:** normalised QMeL frozen vs end-to-end on ToN agrees in only 5 of 9 tasks.
  It is a consistent effect on CIC but task-dependent on ToN.
- **No difference from the matched MLP:** 4/5 and 4/9 tasks, with intervals including 0, as the registered intervals
  already indicated.
- **CIC binary-only tables** (5 tasks) are in `3_cic_split.txt`. They agree with the pooled E1 table in every
  direction. Central table, binary only (fidelity / QSVM / VQC):
  - fixed 0.710 / 0.756 / 0.700;
  - HS-QMeL 0.717 / 0.724 / 0.722;
  - normalised QMeL 0.730 / 0.742 / 0.694;
  - end-to-end 0.715 / 0.756 / 0.737.

  The 8-class task alone: fixed 0.333 / 0.540 / 0.306, normalised QMeL 0.449 / 0.528 / 0.309.

---

## 3. Objective × readout interactions (central hypothesis)

The interaction is the effect of an objective on readout 1 minus its effect on readout 2, paired by task and seed.

| Objective | Contrast | CIC binary: median (wins), tasks | ToN binary: median (wins), tasks, task-level Holm p |
|---|---|---|---|
| HS-QMeL | fidelity − QSVM | +0.026 (49/50), 5/5 | **+0.063 (82/90), 9/9, 0.035** |
| HS-QMeL | QSVM − VQC | −0.049 (0/50), 5/5 | **−0.061 (7/90), 9/9, 0.035** |
| normalised QMeL | fidelity − QSVM | +0.016 (48/50), 5/5 | +0.069 (81/90), 8/9, 0.070 |
| normalised QMeL | fidelity − VQC | +0.012 (32/50), 4/5 | +0.063 (73/90), 7/9, 0.098 |
| normalised QMeL | QSVM − VQC | −0.014 (16/50), 3/5 | −0.005 (42/90), 6/9, 1.0 |
| end-to-end | fidelity − VQC | −0.035 (6/50), 5/5 | −0.027 (32/90), 6/9, 1.0 |
| end-to-end | QSVM − VQC | −0.041 (2/50), 5/5 | **−0.048 (7/90), 9/9, 0.035** |

- **The interaction exists, and it is consistent across tasks on both datasets.**
  - The metric-learning objectives (HS, normalised) help the fidelity classifier more than the QSVM.
  - End-to-end training helps the VQC more than the kernel readouts.
  - On ToN, three contrasts survive Holm even at the task level.
  - On CIC every task agrees in the main contrasts, but 5 tasks cannot reach significance at the task level.
- **Multiclass differs.** On ToN Types9, QMeL helps the QSVM *more* than the fidelity classifier: normalised
  fidelity − QSVM −0.060 (1/10). On CIC 8-class, normalised QMeL helps fidelity far more (+0.132, 10/10).
- This is direct support for the central statement: the effect of the objective depends on the readout. The direction
  for the QSVM also depends on the dataset and the number of classes.

---

## 4. E12 on ToN: equal-budget control (post-hoc extension)

| ToN binary (9 tasks, 90 pairs) | median (wins) | task mean, tasks | task-level 95% CI |
|---|---|---|---|
| A11 − A12 (registered, 900 vs 600 steps) | +0.0115 (69/90) | +0.018, 9/9 | [+0.005, +0.038] |
| **A11 − A12x900 (equal budget)** | +0.0041 (60/90) | **+0.011, 8/9** | **[+0.002, +0.021]** |
| A10 − A12x900 (equal budget) | −0.001 (41/90) | −0.001, 5/9 | [−0.008, +0.004] |
| A12x900 − A12 (300 extra steps) | 0.000 (40/90; many exact ties) | +0.008, 9/9 | [+0.002, +0.017] |

On Types9: A11 − A12x900 +0.033 (10/10); A10 − A12x900 +0.035 (9/10); A12x900 − A12 +0.007 (6/10).

- **Extra steps alone help end-to-end training slightly** (+0.008 on average; the median is 0 because validation
  checkpoint selection often returns the same model).
- **At equal budget, normalised QMeL pre-training + fine-tuning keeps a smaller but consistent advantage:** +0.011,
  8/9 tasks, interval excluding 0. That is about 60% of the registered gain; the rest was the extra training.
- **HS pre-training has no advantage at equal budget.**
- **On the 9-class task, both pre-training variants keep a clear advantage at equal budget.**

---

## 5. Low false-alarm operating points (verification)

The large benign set is split into a calibration half (threshold) and an evaluation half (achieved FPR), 25,000 rows
each. Values are recall (mean over 10 seeds) [95% bootstrap CI]. **The achieved FPRs match the targets**: 0.1% → 0.000–0.001;
0.5% → 0.004–0.005; 1% → 0.004–0.010 (as printed, 3 decimals). RF at 1% on backdoor reaches only 0.004, because its scores have
few distinct values.

| Task | Model | recall @0.1% | @0.5% | @1% | pAUC (FPR ≤ 1%) |
|---|---|---|---|---|---|
| CIC all attacks | **A7** | **0.282 [0.258, 0.305]** | 0.368 | 0.421 | 0.682 [0.669, 0.696] |
| | A8 / A12 | 0.048 / 0.112 | 0.174 / 0.216 | 0.267 / 0.354 | 0.584 / 0.621 |
| | RBF-mean | 0.146 [0.119, 0.169] | 0.233 | 0.273 | 0.615 |
| | RF | 0.145 [0.132, 0.256] | **0.411** | **0.467** | **0.698** [0.683, 0.712] |
| | RBF-SVM | 0.073 | 0.153 | 0.234 | 0.580 |
| ToN backdoor | **A7** | **0.824 [0.776, 0.872]** | 0.851 | 0.861 | **0.916** [0.894, 0.938] |
| | A8 / A12 | 0.503 / 0.733 | 0.610 / 0.825 | 0.700 / 0.829 | 0.802 / 0.886 |
| | RBF-mean | 0.787 [0.741, 0.836] | 0.860 | 0.867 | 0.916 |
| | RF | 0.482 [0.372, 0.740] | 0.781 | 0.781 | 0.892 |
| | RBF-SVM | 0.014 | 0.863 | 0.866 | 0.822 |
| ToN all attacks | A7 | 0.120 [0.092, 0.198] | 0.286 | 0.330 | 0.631 |
| | RBF-mean | 0.094 [0.067, 0.218] | 0.303 | 0.327 | 0.635 |
| | RF | 0.086 [0.056, 0.160] | **0.517** | **0.624** | **0.737** |
| ToN scanning | A7 | 0.638 [0.596, 0.672] | 0.734 | 0.784 | 0.855 |
| | A12 | 0.584 | 0.649 | 0.660 | 0.804 |
| | RBF-mean | 0.655 [0.597, 0.686] | 0.680 | 0.694 | 0.833 |
| | RF | 0.630 [0.607, 0.660] | **0.810** | **0.865** | **0.893** |

**Unseen vs repeated attack rows**, recall at 0.1% FPR:

| Task (share of unseen attacks) | Model | unseen | repeated |
|---|---|---|---|
| CIC all attacks (81%) | A7 / RF / RBF-mean | **0.179** / 0.091 / 0.095 | 0.761 / 0.379 / 0.375 |
| ToN scanning (27%) | A7 / RF / RBF-mean | 0.060 / 0.117 / 0.046 | 0.852 / 0.822 / 0.880 |
| ToN all attacks (54%) | A7 / RF / RBF-mean | 0.048 / 0.012 / 0.051 | 0.210 / 0.179 / 0.148 |
| ToN backdoor (8%, ≈ 20 rows) | A7 / RF / RBF-mean | 0.369 / 0.121 / 0.242 | 0.944 / 0.574 / 0.912 |

### Reading

1. **The registered finding holds:** the normalised-QMeL fidelity classifier (A7) is the best quantum model at strict
   operating points. It is ahead of A8 and A12 at every point on all four tasks.
2. **Against classical models it is the strongest at 0.1% FPR on CIC all attacks and ToN backdoor**, and level on ToN
   scanning and ToN all attacks. From 0.5% FPR on, RF is ahead on three of the four tasks, and RF has the higher
   partial AUC except on backdoor.
3. **The strict-operating-point strength belongs mostly to prototype classifiers, not to quantum ones.**
   - The classical counterpart of A7, the RBF mean-similarity classifier, matches it on ToN: backdoor 0.787 vs 0.824,
     overlapping intervals; scanning 0.655 vs 0.638; all attacks 0.094 vs 0.120.
   - **The exception is CIC all attacks**, where A7 beats RBF-mean (0.282 vs 0.146, non-overlapping intervals) and
     RF (0.145).
   - There it detects twice as many **unseen** attacks at 0.1% FPR (0.179 vs 0.091). This is the one place where the
     quantum fidelity representation learned by normalised QMeL beats its classical counterpart and RF on new traffic.
4. **On ToN, strict-operating-point detection comes almost entirely from repeated attack vectors.** At 0.1% FPR A7,
   A12, RF and RBF-mean detect 0.79–0.88 of the repeated scanning attacks, but at most 0.12 of the unseen ones. The high strict-FPR
   detection rates on ToN should therefore be reported together with this split.
5. **SVM-type scores (A8, RBF-SVM) are poor at 0.1% FPR:** their benign score tails are long. RBF-SVM jumps from
   0.014 to 0.863 recall between 0.1% and 0.5% on backdoor.
6. **These values come from a different calibration set than T4** (half of the large benign set). They agree with T4
   in direction; for example, A7 on ToN backdoor at 0.1% FPR is 0.824 here and 0.821 in T4.

---

## What changes in the paper

- **RQ3:** report the within-task analysis, not the pooled correlations. Separation predicts the fidelity
  classifier's gains within tasks on both datasets; D_HS and purity do not.
- **Statistics:** add the task-level columns and the across-task agreement next to every registered comparison. State
  that normalised QMeL frozen vs end-to-end is task-dependent on ToN (5/9), and that there is no difference from the
  matched MLP at the task level.
- **Central hypothesis:** the objective × readout interaction table is the most direct evidence, and it is consistent
  across tasks on both datasets.
- **Budget:** the ToN fine-tuning gain is about 60% robust to equal training (+0.011, 8/9 tasks).
- **Security:**
  - A7 is the best quantum detector at strict operating points.
  - It beats every classical model at 0.1% FPR only on CIC all attacks, including on unseen attacks. Elsewhere it
    equals its classical prototype counterpart.
  - Strict-FPR detection on ToN is largely recognition of repeated vectors.
