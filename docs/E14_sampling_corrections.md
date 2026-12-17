# E14 — sampling corrections for the pooled tasks (PROTOCOL v1.6)

**Status: implemented and tested; results PENDING** (runs on the real data, locally). No result in this document is
filled in until the runs exist.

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

## 6. Results — PENDING

To be filled from the actual outputs:
- original vs corrected family distributions;
- original vs corrected macro-F1 and security metrics per model;
- geometry changes;
- changes in P1–P7 and in the interactions;
- the analysis without the pooled task;
- which original conclusions survive.
