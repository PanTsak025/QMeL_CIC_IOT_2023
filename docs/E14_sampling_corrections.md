# E14 — sampling corrections for the pooled tasks (PROTOCOL v1.6)

**Status (2026-12-17): COMPLETE.** Every run was inspected: `posthoc_outputs/8_audit_sampling.txt` and `11`–`22`.

## 1. The two issues (verification: `docs/METHODOLOGICAL_REVIEW.md`, A.1 and A.2)

| | Issue | Where | Who is affected |
|---|---|---|---|
| A.1 | The first 200 validation rows of the pooled attack class cover only CIC DDoS/DoS/Mirai (72/72/56) or ToN backdoor/DDoS/DoS/injection (63/63/63/11) | `training.py: train_encoding` (QMeL checkpoints), `geometry.py: geometry` | A4–A11 (QMeL encodings) and all geometry, pooled tasks only |
| A.2 | The pooled ToN training subset follows the candidate proportions (backdoor 218 and MITM 102 of 15,320), about 2.9 and 1.3 of 200 rows; MITM is absent in about a quarter of the seeds | `data.py: training_rows` | every model, ToN pooled task; CIC only by random variation |

VQC checkpoints, QSVM C, the classical models' hyper-parameters and A15's λ are chosen on the **full** validation
set, so they are not affected by A.1 (tested: `tests/test_sampling.py`).

## 2. Corrections

- **`val_order = "family_interleave"`** reorders validation rows inside a multi-family class round-robin across
  families. The first 200 then contain every family: ToN 25 each; CIC 29, 29, 29, 29, 28, 28, 28.
  - The validation set itself is unchanged.
  - Single-family classes keep their order, so the setting changes nothing for any other task.
  - **Why a stratified 200 and not the full validation set:** it fixes the composition while keeping the 200-row
    QMeL budget that every other task used. The pooled task stays comparable with the tasks it is analysed with, and
    the correction changes one thing only.
- **`train_stratify = true`** draws ⌊n/k⌋ training rows per family and rotates the n mod k remainder by seed: ToN
  25 per type; CIC 28–29 per family.
  - It uses the original seeded permutation, so the benign rows are **identical** to E1/E3.
  - It is nested across sizes, never oversamples, and stops on an infeasible allocation.
- **Recording.** Every job records the family composition of its training subset, full validation, QMeL subset,
  geometry subset and test set, plus a hash of its training rows, in `results/<run>/jobs/<job>.json` ("sampling").

## 3. Tests (all pass; `python -m pytest tests -q`)

- `test_default_is_unchanged`: the defaults reproduce the original sampler exactly (10 seeds).
- `test_ton_exactly_25_per_type_and_benign_identical`: 25 per type; benign rows identical; no duplicates.
- `test_cic_remainder_rotates_over_seeds`: 28/29 per family; over 7 seeds each family gets the extra row equally
  often.
- `test_nested_across_sizes`: 25 ⊂ 50 ⊂ 100 ⊂ 200 ⊂ 400 ⊂ 800.
- `test_infeasible_allocation_fails_loudly`: no silent oversampling.
- `test_interleave_balances_the_first_rows_and_keeps_single_family_order`: also reproduces the review's 63/63/63/11.
- `test_cic_original_first_200_matches_review`: 72/72/56.
- `test_validation_order_changes_only_qmel_and_geometry`: end to end. A2, A3, RF, RBF-SVM and RBF-mean are identical
  under both validation orders; only the QMeL subset changes.
- The Study 1 pilot reproduction is unchanged: 36/36 values identical to the earlier run (max difference 0.0).

## 4. Runs

| Config | What | Jobs | Arms |
|---|---|---|---|
| `E14_cic_allattacks` | E1 pooled task, both corrections | 10 | 16 + 6 classical |
| `E14_ton_allattacks` | E3 pooled task, both corrections, + corrected E12 | 10 | 16 + A12x900 + 6 classical |
| `E14v_cic_valonly`, `E14v_ton_valonly` | validation correction only | 10 + 10 | A1, A2 (must equal E1/E3 exactly), A4–A11 |
| `E14s_E2_F1_original`, `E14s_E2_F3_conservative` | CIC pooled task of E2 | 10 + 10 | E2 arm set + 6 classical |
| `E14s_E2m_mask_construction`, `E14s_E2m_mask_environment` | CIC pooled task of E2m | 5 + 5 | idem |
| `E14s_E4_cic_qubits` | CIC pooled task, 2/6/8 qubits | 15 | idem |
| `E14s_E5_cic_sizes` | CIC pooled task, 25–800 rows | 25 | idem |

Unaffected and reused: every single-family task and multiclass task of E1–E7, and E6/E7 entirely (no pooled task).

## 5. Analysis

`analysis/e14_compare.py` builds merged result folders, with the original rows and the pooled task replaced by E14.
It prints:
- family compositions, original vs corrected;
- macro-F1 and security metrics per model, original vs corrected;
- the validation-only decomposition;
- geometry, original vs corrected.

The validated analysis scripts then run unchanged on the merged folders: `summarise.py`, `task_level.py`
(interactions, and sensitivity without the pooled task), `geometry_within.py`, `sweep.py`, `compare_conditions.py`.

## 6. Results (main runs and validation-only control)

### 6.1 Verification on the real files

- **The review's counts are exact.** The original sampling was rebuilt from the task files.
  - First 200 attack validation rows: CIC DDoS 72, DoS 72, Mirai 56, other families 0; ToN backdoor 63, DDoS 63,
    DoS 63, injection 11, other types 0.
  - Original training, mean over 10 seeds:
    - ToN: backdoor 2.5 (minimum 1), MITM 1.5, **absent in 2 of 10 seeds**, the other types 30.7–34.9
      (`8_audit_sampling.txt`; the 1.9 printed in `12_e14_ton.txt` left out the seeds without MITM, a display bug
      fixed in `e14_compare.py`);
    - CIC: 27.5–30.3 per family (random variation only).
- **The corrected runs record:**
  - QMeL and geometry subsets: ToN 25 per type; CIC 28–29 per family;
  - training: ToN 25 per type in every seed; CIC 28.4–28.7 (28 or 29, rotated);
  - test sets unchanged: CIC 143 per family; ToN 125 per type.
- **Determinism and order invariance.** In the validation-only runs, A1 and A2 (unaffected by validation order) equal
  E1/E3 exactly on both datasets: CIC 0.767 / 0.789, ToN 0.725 / 0.766, median change 0.000.

### 6.2 Effect on performance (pooled task; macro-F1, mean over 10 seeds; median paired change)

**Validation correction alone** (QMeL arms):
- **CIC: no effect.** Every median change lies between −0.004 and 0.000.
- **ToN: small effects.** A6 +0.019; A5 +0.007; A9 −0.007; the others within ±0.003.

**Both corrections:**

| Model | CIC orig → corr | median Δ (wins) | ToN orig → corr | median Δ (wins) |
|---|---|---|---|---|
| A1 fixed + fidelity | 0.767 → 0.767 | −0.001 (4/10) | 0.725 → 0.740 | +0.007 (7/10) |
| A2 fixed + QSVM | 0.789 → 0.790 | +0.002 (8/10) | 0.766 → 0.778 | +0.013 (8/10) |
| A3 fixed + VQC | 0.751 → 0.757 | +0.003 (6/10) | 0.727 → 0.754 | +0.036 (9/10) |
| A5 HS-QMeL + QSVM | 0.776 → 0.772 | −0.001 (0/10) | 0.772 → 0.808 | +0.036 (10/10) |
| A7 norm. QMeL + fidelity | 0.776 → 0.777 | +0.001 (5/10) | 0.759 → 0.762 | +0.003 (6/10) |
| A8 norm. QMeL + QSVM | 0.782 → 0.784 | +0.002 (6/10) | 0.831 → 0.848 | +0.017 (8/10) |
| A9 norm. QMeL + frozen VQC | 0.709 → 0.723 | +0.010 (7/10) | 0.769 → 0.765 | −0.008 (3/10) |
| A11 norm. pre-train + fine-tune | 0.782 → 0.784 | +0.005 (6/10) | 0.776 → 0.787 | +0.005 (6/10) |
| A12 end-to-end VQC | 0.782 → 0.776 | −0.007 (3/10) | 0.776 → 0.784 | +0.007 (7/10) |
| A14 end-to-end + QSVM | 0.786 → 0.787 | +0.001 (6/10) | 0.769 → 0.793 | +0.023 (9/10) |
| RBF-SVM | 0.792 → 0.791 | +0.001 (6/10) | 0.773 → 0.791 | +0.017 (10/10) |
| RBF-mean | 0.781 → 0.778 | −0.001 (5/10) | 0.763 → 0.768 | +0.004 (7/10) |
| matched MLP | 0.761 → 0.768 | +0.005 (5/10) | 0.843 → 0.853 | +0.015 (8/10) |
| RF | 0.812 → 0.813 | −0.000 (5/10) | 0.917 → 0.933 | +0.021 (9/10) |
| RF-all | 0.822 → 0.822 | −0.003 (4/10) | 0.920 → 0.946 | +0.021 (10/10) |

(All 22 models: `results/E14_*/analysis/e14_models_orig_vs_corrected.csv`.)

- **CIC: the corrections change nothing material.** Every median change is within ±0.010, smaller than the
  seed-to-seed standard deviation. Training was already balanced in expectation, and the validation correction has no
  effect there.
- **ToN: almost every model improves by 0.01–0.04** (largest: A5, A3, A14, RF, RF-all). Training on all eight types,
  including backdoor and MITM, improves detection on a test set that contains all eight equally. The only decline is
  A9 (−0.008).
- **Ranking:** RF and RF-all lead on both datasets before and after. On ToN the best quantum arm is still A8
  (0.848), and the quantum–classical gap to RF stays about the same (0.917 − 0.831 → 0.933 − 0.848).

### 6.3 Effect on geometry: the original pooled-task geometry was not representative

The original geometry measured only the flood families (CIC) or four types (ToN), which are easier to separate.

| Fixed encoding, pooled task | D_HS | trace distance | normalised overlap | KTA |
|---|---|---|---|---|
| CIC original → corrected | 0.626 → 0.309 | 0.797 → 0.562 | 0.249 → 0.560 | 0.370 → 0.184 |
| ToN original → corrected | 0.308 → 0.113 | 0.487 → 0.371 | 0.621 → 0.851 | 0.166 → 0.059 |

- **The orderings between representations are preserved on both datasets.** Normalised QMeL has the lowest normalised
  overlap (CIC 0.316, ToN 0.474, corrected) and HS-QMeL the highest purity (CIC 0.682, ToN 0.484).
- **The levels changed substantially.** The corrected values replace the originals for the pooled task in every
  geometry analysis.

### 6.4 Security metrics (registered T4 calibration; descriptive; high seed variance)

- **CIC pooled task:**
  - A7 keeps its strict-FPR strength: DR@0.1%FPR 0.282 → 0.268, against RF 0.227 → 0.217 and RF-all 0.424 → 0.425.
  - At 1% FPR: A7 0.413 → 0.413; RF 0.458 → 0.456.
- **ToN pooled task: the strict-FPR results of the similarity classifiers fall.**
  - A1 DR@0.1% 0.083 → 0.004; A7 0.111 → 0.059; RBF-mean 0.094 → 0.055.
  - At 1% FPR A7 rises slightly (0.333 → 0.357), while RF falls (0.610 → 0.564, sd 0.23).
  - The earlier ToN pooled strict-FPR observations depended on the imbalanced training subset. E15 re-evaluates all
    operating points with independent calibration.

### 6.5 The corrected benchmark: which conclusions survive

Merged results replace the pooled task with E14 (`posthoc_outputs/13`–`22`).

| Conclusion | Original | Corrected | Without the pooled task |
|---|---|---|---|
| P1 trained > fixed encoding, VQC | CIC +0.039 (5/5 tasks); ToN +0.054 (9/9) | CIC +0.036 (5/5); ToN +0.050 (9/9) | CIC 4/4; ToN 8/8 |
| P2 HS-QMeL frozen < end-to-end | CIC 4/5; ToN 8/9 | CIC 4/5; ToN 8/9 | CIC 3/4 (interval touches 0); ToN 7/8 |
| P2 normalised QMeL frozen < end-to-end | CIC 5/5; ToN 5/9 | CIC 5/5; ToN 5/9 | CIC 4/4; ToN 4/8 (**task-dependent on ToN**) |
| P3 normalised QMeL helps fidelity | CIC +0.007 (4/5); ToN +0.080 (9/9) | CIC +0.008 (4/5); ToN +0.084 (9/9) | CIC 3/4; ToN 8/8 |
| P3 HS-QMeL hurts QSVM | CIC 5/5; ToN 8/9 | CIC 5/5; ToN 8/9 | CIC 4/4; ToN 8/8 |
| P3 normalised QMeL and the QSVM | CIC hurts (5/5); ToN helps (9/9) | the same | the same |
| P4 normalised pre-training + fine-tuning | ToN 9/9 | ToN 9/9 | ToN 8/8 |
| E12: A11 − A12x900 (equal steps), ToN | +0.004, 8/9 | **+0.007, 9/9**, task interval [+0.004, +0.022] | 8/8 |
| P6 gates matter | CIC 5/5; ToN 8/9 | CIC 5/5; ToN 9/9 | CIC 4/4; ToN 8/8 |
| P7 best quantum vs matched MLP | no reliable difference | no reliable difference (CIC 4/5, ToN 4/9; intervals include 0) | the same |
| P7 best classical ahead | CIC 4/5; ToN 9/9 | CIC 4/5; ToN 9/9 | CIC 3/4; ToN 8/8 |
| Interaction: metric learning helps fidelity more than QSVM | CIC 5/5; ToN 9/9 | CIC 5/5; ToN 8/9 | CIC 4/4; ToN 8/8 |
| Interaction: end-to-end helps the VQC more than the kernel readouts | CIC 5/5; ToN 9/9 | CIC 5/5; ToN 9/9 | CIC 4/4; ToN 8/8 |

(Tasks = tasks whose mean has the sign of the conclusion. For the interactions in the corrected column, the CIC count
is for fidelity − QSVM and the ToN count for QSVM − VQC.)

- **Central table** (pooled binary tasks, fidelity / QSVM / VQC):
  - CIC: fixed 0.710 / 0.756 / 0.701; normalised QMeL 0.730 / 0.742 / 0.697; end-to-end 0.715 / 0.756 / 0.736.
  - ToN: fixed 0.756 / 0.896 / 0.821; normalised QMeL 0.869 / 0.923 / 0.850; end-to-end 0.815 / 0.906 / 0.874.
  - Every value is within 0.004 of the original (largest: ToN HS-QMeL + QSVM 0.861 → 0.865).
- **Task-level interactions on ToN:** **one** contrast survives Holm at the task level (end-to-end helps the VQC more
  than the QSVM, p = 0.035), not three as reported in v1.5. The two HS-QMeL contrasts went from 9/9 to 8/9 tasks
  (p = 0.0625), with the same direction and size.
- **Within-task geometry (RQ3) is unchanged:**
  - fidelity, trace distance: CIC +0.40 (5/5), ToN +0.68 (9/9);
  - normalised overlap: −0.36 (0/5 positive), −0.65 (0/9 positive);
  - purity: negative for fidelity and QSVM on both datasets;
  - QSVM dataset-dependent; VQC no association on ToN, reversed on CIC;
  - the same without the pooled task.
- **E2, E4 and E5 are unchanged.** The quantum lead over the MLP still disappears under environment masking
  (−0.002, 13/30, p = 0.92). The best quantum model across qubits is 0.689–0.738 against best classical 0.731–0.774.
  At 25 rows the gap is −0.002; at 800 rows −0.036.

**Assessment.** The corrections were genuine:
- the pooled-task geometry was measured on the easiest families;
- MITM was missing from 2 of 10 ToN training sets.

They change the pooled ToN task's performance by 0.01–0.04, but **no registered conclusion changes direction**. The
strengthened E12 result and the weaker task-level interaction count are the only changes in what can be claimed. The
original pooled-task results remain available as a sensitivity analysis.
