---
title: "Research protocol v1.7 (v1.0 frozen for E1 on 2026-12-15; amendments in Section 0): Learning Quantum Representations for Network Intrusion Detection"
subtitle: "Target: International Journal of Information Security (IJIS). Status: FROZEN after the timing pilot; any later change is recorded in Section 0 with its date and reason."
---

# 0-A. Addendum v1.7 (2026-12-28): E17, QMeL-FT encodings read by the QSVM and the fidelity rule

Written before any E17 result was produced, but after all E1–E14 results were known: **post-hoc**. Section 0 (v1.6)
is unchanged.

- **Gap.** The fine-tuned encoding was only ever read by the VQC it was trained with (A10, A11). The end-to-end
  encoding was also read by the fidelity rule and the QSVM (A13, A14). E17 closes this asymmetry.
- **No training.** The encodings saved by E1, E3 and E14 are loaded, the VQC readout is discarded, and the standard
  QSVM (same rows, same C grid, C chosen on validation) or fidelity rule is applied.
- **New arms.** A17 HS-QMeL-FT + QSVM; A18 normalised QMeL-FT + QSVM; A19 and A20 the same with the fidelity rule.
- **Why only the encoding is transferred.** A circuit applied after the encoding cancels in a fidelity kernel,
  |⟨x|W†W|z⟩|² = |⟨x|z⟩|² (tested). So the QSVM receives an encoding fine-tuned by the VQC loss; nothing is trained
  jointly with the SVM.
- **Comparisons (fixed in advance).** VQC: A11−A9, A10−A6, A11−A3, A11−A12, A11−A10, A11−A12x900,
  A10−A12x900. QSVM: A18−A8, A17−A5, A18−A2,
  A18−A14, A18−A17. Fidelity: A20−A7, A19−A4, A20−A1, A20−A13, A20−A19. Metric: test macro-F1. Binary and multiclass
  separate; Holm within each readout, at seed level and at task level.
- **Verification.** A2, A5, A8 and A14 are recomputed first and must equal `metrics.csv`.
- **Limits.** A17–A20 use encodings with 300 + 600 updates, A13/A14 with 600: not equal-budget.
- **E12 on CIC (also v1.7, before any result).** The 900-step end-to-end control existed for ToN only. It is added
  for all 9 CIC tasks and 10 seeds: `E12_cic_budget` (8 tasks, E1 settings) and `E12_cic_budget_pooled` (E14
  sampling). Known beforehand: A11−A12 on CIC showed no reliable difference at 600 steps.
- **Status (2026-12-28).** E15, E17 and E12 on CIC are complete. E16 was not run (limitation). The evaluation is
  closed; see `docs/FINAL_RESULTS.md`.
- **Reporting rule.** The result is reported whichever way it falls. No further arm is added after E17.

# 0. Methodological corrections and final experiments (v1.6, 2026-12-17)

Written after an independent methodological review and before any corrected or new result was produced. The
verification of every issue is in `docs/METHODOLOGICAL_REVIEW.md`. **All E1–E12 outputs are preserved unchanged.**
Corrected and new experiments write to new result folders with new, versioned configurations. Labels used below:
**[C]** methodological correction, **[S]** sensitivity analysis, **[N]** new post-hoc experiment, **[D]** documentation.

## 0.1 [C] E14 — pooled tasks: validation subset and training composition

- **Issue (confirmed).** In the pooled `AllAttacks` tasks:
  - QMeL checkpoint selection and the geometry measurements used the first 200 validation rows of each class. The
    attack class was stored in family blocks, so those 200 rows covered 3 CIC families or 4 ToN types.
  - The pooled ToN training subset under-represented backdoor and MITM, in proportion to their candidates
    (218 and 102 of 15,320). CIC candidates are balanced (2,858 per family), so only random variation applies there.
  - Every other task (single-family binary tasks, Families8, Types9) is not affected.
- **Corrections** (settings; the defaults reproduce E1–E12 exactly, as tested):
  - `val_order = "family_interleave"`: inside a multi-family class, validation rows alternate families
    round-robin. The first 200 rows contain every family (ToN 25 each; CIC 28–29). Single-family classes keep their
    order. The full validation set, used by the VQC, the QSVM and the classical models, is unchanged as a set.
  - `train_stratify = true`: a multi-family class draws ⌊n/k⌋ training rows per family, and the n mod k remainder
    goes to families rotated by seed. It reuses the original seeded permutation, so benign rows are identical to
    the original runs and sizes stay nested. An infeasible allocation stops the run; there is no oversampling.
- **Unchanged:** task files, test sets, selection pools, feature rankings, validation sets (as sets), seeds, arms,
  optimisation settings, hyper-parameter grids and selection rules.
- **Runs:**
  - `E14_cic_allattacks`, `E14_ton_allattacks`: all 16 arms and 6 classical models, 10 seeds. ToN also includes the
    corrected E12 control, A12x900.
  - `E14v_*_valonly`: validation correction only, for A4–A11, plus A1 and A2. A1 and A2 must reproduce E1/E3
    exactly: a determinism and order-invariance check. This run separates the two corrections.
  - `E14s_*`: the CIC pooled task of E2, E2m, E4 and E5, with both corrections. These runs are needed to keep those
    comparisons internally consistent.
- **Reporting.**
  - Original vs corrected, for the pooled task: family compositions, macro-F1, security metrics, geometry.
  - For the corrected benchmark: P1–P7 and the interactions, computed on merged results (original rows with the
    pooled task replaced; `analysis/e14_compare.py`).
  - A sensitivity analysis excluding the pooled task entirely.
  - The original results stay in the record as a documented sensitivity analysis. The corrected values are the
    reference for the pooled task from v1.6 on.

## 0.2 [N] E15 — extended low-false-alarm evaluation (no training)

- **Inputs.** Saved scores only: `test:<model>` and `big:<model>`.
  - E1 and E3 for every binary task except the pooled ones; E14 for the pooled tasks. The original pooled scores are
    reported as a sensitivity analysis.
  - Before any analysis, the macro-F1 recomputed from the saved scores must equal `metrics.csv`, which checks row
    alignment and score orientation.
- **Task groups, analysed separately:** CIC ceiling (DDoS, DoS, Mirai); CIC non-ceiling families (Recon, Spoofing,
  BruteForce, Web); ToN individual types (8); CIC pooled; ToN pooled. No multiclass task.
- **Benign calibration and evaluation.**
  - The 50,000-row large benign test set of each task is split by position into calibration (even) and evaluation
    (odd) halves of 25,000 rows.
  - The same rows are used for every model and seed, and within a dataset they are the same records for every task.
  - The test attacks never set a threshold.
- **Operational threshold (conservative).**
  - For a target FPR f, the threshold t is the smallest calibration score such that at most ⌊f · n_cal⌋ calibration
    scores are greater than t. A row is an alarm if its score is greater than t; ties at t are not alarms.
  - Reported per model, task, seed and f:
    - the achieved FPR on the evaluation half (6 decimals) and the false-positive count;
    - the true positives, recall and false-negative rate on the test attacks;
    - the numbers of benign and attack rows;
    - the number of distinct scores, and of calibration and evaluation scores tied at t.
- **Threshold-free and retrospective measures** (kept separate from the operational ones):
  - standardised partial ROC-AUC for FPR ≤ 1% (McClish), test attacks vs the evaluation half;
  - full ROC-AUC (supplementary);
  - matched-FPR recall: the highest recall on the evaluation half with FPR ≤ f, from the empirical ROC step function
    with no interpolation. It is labelled retrospective.
- **Targets:** 0.1%, 0.5%, 1%.
- **Uncertainty.** 2,000 bootstrap replicates (500 for partial AUC).
  - Each replicate resamples the test attacks, the calibration half and the evaluation half with the same indices
    for every model and seed, and recalibrates every threshold.
  - Seeds are averaged inside a replicate, because seeds share the test rows.
  - Benign indices are shared across the tasks of a dataset (same records).
  - Intervals are percentile 95%. Paired differences are computed inside each replicate.
- **Primary comparisons** (pre-specified):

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

  - **Primary endpoint:** standardised partial AUC (FPR ≤ 1%). **Secondary endpoints:** recall at 0.1%, 0.5% and
    1% FPR.
  - **Inference:** bootstrap p = 2·min(P(Δ ≤ 0), P(Δ ≥ 0)), with Holm over the 8 comparisons within each task group,
    for the primary endpoint only.
  - Directional consistency (tasks and seeds with Δ > 0) and effect sizes are always reported.
  - Every other comparison, and every model beyond those 12, is exploratory and in the supplementary outputs.
- **Family-specific recall from the pooled detectors** (E14 corrected; original as sensitivity).
  - One threshold per model, seed and target FPR, from the calibration half. No per-family thresholds and no
    per-family training.
  - Per family: recall and the number of missed rows. Summaries: macro-average recall over families, minimum
    family recall, and the share of detected rows that come from the volumetric families (CIC DDoS/DoS/Mirai;
    ToN DDoS/DoS/scanning).
  - Paired differences: A7 against A1, A4, RBF-mean, RF and RF-all, and A8 − A2.
- **Previously unmatched input representations.** Test rows are grouped by their angle-encoded vector against the
  seed's training subset:
  - **unmatched**;
  - **matched, same class**;
  - **matched, contradictory class**.

  Recall is reported per group with the group sizes, and the groups must sum to the evaluated population. The terms
  "zero-day", "unseen family" and "unknown attack" are not used.
- **Prevalence sensitivity** (labelled as a calculation, not a measurement): precision = TPR·π / (TPR·π + FPR·(1−π)),
  using the achieved FPR, for π = 0.1%, 1%, 5%.

## 0.3 [N] E16 — temporal robustness (ToN-IoT only; gated by a feasibility audit)

- **Feasibility audit first** (`analysis/temporal_audit.py`, data only, no model). For every ToN type, from the raw
  timestamped files and the clean pools, it reports:
  - first and last timestamp, capture days and file composition;
  - records per chronological partition;
  - normal records inside each attack's time window;
  - how first-occurrence deduplication moves repeated records to their earliest time.
- **Design rules fixed now:**
  - **No global chronological split.** The attack types occupy disjoint time windows, so a global split would remove
    whole classes from training or test.
  - **Within-type chronological holdout:** earliest 60% train (selection pool and candidates), next 20% validation,
    latest 20% test. A gap of 1% of the type's records is discarded at each boundary.
  - **Benign rows** come from the same time window as the attack type (contemporaneous) when the counts allow;
    otherwise from the normal traffic's own chronological split, flagged as non-contemporaneous.
  - **Deduplication.** Records are deduplicated within the eligible population by keeping the **earliest**
    occurrence. A record repeated across time is therefore only in its earliest partition. The audit reports how
    many later repeats are removed this way. Conflicting records are removed as in E0, a global step that is stated
    as a limitation.
- **Eligibility** (decided from the audit counts, before any model). A type is eligible if:
  - each class has at least 500 training records (candidates and selection pool);
  - each class has at least 100 validation records and at least 200 test records;
  - the benign test period has at least 2,000 records, so recall at 1% FPR can be calibrated.

  Lower targets (0.5%, 0.1%) are used only where the benign evaluation half has at least 10/f records. At most 4
  types are selected, by the most distinct records. The pooled task is included only if all its types are eligible.
- **If no type is eligible,** or the audit shows that the partitions do not differ in time in a meaningful way, E16
  stops and the limitation is documented. No random split is ever described as temporal.
- **Models and settings:**
  - Models: A1, A7, A2, A8, A3, A12, A11, RBF-mean, RBF-SVM, RF.
  - 4 qubits, 4 features, 200 rows per class, 5 seeds; E3's circuit, optimisation, grids and selection rules.
  - All preprocessing is refitted on the training partition only: constant and redundant columns, one-hot
    vocabulary, log1p, feature ranking, scaling. Timestamps, IPs, ports and identifiers are never inputs.
- **Matched reference.** A random split of the same eligible records, with the same partition sizes, by content hash.
- **Reported:**
  - macro-F1, recall, FPR, ROC-AUC, and low-FPR recall where supported;
  - absolute and relative change from the random reference, and changes in model ranking;
  - A7 − A1, A8 − A2, A12 − A3, A11 − A12, and quantum vs classical;
  - the share of previously unmatched test vectors;
  - distribution shift between training and test: Kolmogorov–Smirnov statistic per numeric input, total variation
    distance per categorical input, for both splits.
- **Wording.** Descriptive only. No claim of deployment generalisation, cross-dataset transfer or zero-day detection.

## 0.4 [D] Corrections to wording and documentation (no rerun)

- **Task-level statistics.** The smallest exact two-sided Wilcoxon p is 2/2ⁿ (5 tasks 0.0625; 9 tasks 0.0039). After
  Holm over 15 or 18 comparisons no task-level result can fall below 0.05; in the 9-row interaction table it can
  (0.035).
  - The statement in the v1.5 report that ToN "needs all 9 tasks plus a margin" is corrected to "cannot".
  - Task-level results are complementary evidence with effect sizes and directional consistency.
  - Tasks share the benign rows and the pooled task's attack rows, so they are not independent.
  - No equivalence is claimed from a non-significant result. Hypothesis families are not redefined after the fact.
- **Mathematics.** L_HS = 1 − D_HS/2, L_norm = C/√(AB), yᵀKy = m²·D_HS for balanced classes; KTA additionally
  divides by ‖K‖_F. HS-QMeL and KTA are different objectives.
  - Normalised QMeL minimises the relative class overlap. It can do so by raising purities as well as by lowering C.
  - Geometry results are associations, not causal effects. No statement that the VQC "prefers" tighter or looser
    classes.
- **Parameter matching** (4 qubits). The encoding has 26 parameters, the VQC readout 24, and the binary end-to-end
  model 51 with its bias. The matched MLP has 49 parameters (binary, 8 hidden units), 47 (8 classes, 3 units) and
  51 (9 classes, 3 units). It is "approximately parameter-matched"; the "26 parameters" statements are corrected.
- **Feature selection.** The procedure is mutual-information ranking with a Spearman |ρ| ≥ 0.95 redundancy filter,
  not textbook mRMR. ToN one-hot columns were treated as continuous by the MI estimator. Diagnostic:
  `analysis/fs_discrete_diagnostic.py` (no rerun unless the top-4 features change materially for the claims).
- **Learning curves.** The training size is the number of rows that fit the representation and the classifier. The
  pipeline also uses labelled selection and validation slices. Three caveats:
  - the fidelity readout stores at most 200 states per class;
  - QMeL uses 200 rows per class per step above 200 rows;
  - RBF-mean stores all training rows, and the VQC trains for a fixed 600 steps of 32 rows (more passes over the
    data at small sizes).
  
  Plateaus are not attributed to capacity alone.
- **Qubits.** E4 and E6 are joint feature–qubit scaling.
- **Budget.** E12 matches optimisation steps, not compute; measured costs come from `analysis/costs.py`. No
  computational advantage is claimed.
- **Cleaning.** Removing conflicting records changes the evaluated population; per-label retained fractions are
  reported in E0. Six distinctions are kept:
  1. full-representation duplicates;
  2. repeated reduced vectors;
  3. previously unmatched reduced representations;
  4. unknown attack families;
  5. temporal generalisation;
  6. cross-dataset transfer.

  The two datasets form an independent within-dataset replication.

## 0.5 Final status of the planned experiments

| Experiment | Status |
|---|---|
| E0–E7, E9, E10, E12 | completed. Retained; pooled-task rows superseded by E14, originals kept as a sensitivity analysis |
| E8 (34-class), E11 (KTA training), E13 (20 fresh seeds) | **not run for this manuscript** (out of scope). KTA is removed from RQ2 as a training objective; the yᵀKy = m²·D_HS relation and the KTA geometry measurements are kept |
| E14, E15, E16 | v1.6 (above); E16 subject to its feasibility audit |

# 0a. Post-hoc analyses and extension (v1.5, 2026-12-16)

Added after E1–E7, in response to a review of the results. **Everything here is labelled post-hoc in the paper.** The
registered analyses stay unchanged and are reported first.

- **Within-task geometry (RQ3)** (`analysis/geometry_within.py`, no training). The registered T5 correlations pool tasks,
  so task difficulty can inflate them.
  - For every task and seed, the change against the fixed encoding is computed for D_HS, trace distance, normalised
    overlap, KTA and purity, and for test macro-F1 of the same readout. The pairs are fidelity A4/A7/A13 vs A1, QSVM
    A5/A8/A14 vs A2, VQC A6/A9/A12 vs A3.
  - Associations are reported per readout, separately for binary and multiclass tasks:
    - within-task Spearman ρ, with the median, the tasks with ρ > 0, and the Fisher-z mean with a bootstrap over tasks;
    - a fixed-effects slope on task-demeaned changes, with a bootstrap over tasks;
    - the stricter within-(task, representation) ρ over seeds;
    - the old pooled correlation of levels, for comparison.
  - `statsmodels` is not used: task grouping is handled by demeaning and by resampling whole tasks.
- **Dependence-aware statistics and interactions** (`analysis/task_level.py`, no training).
  - Every comparison is reported at the registered seed level (task × seed pairs) and at the task level: one mean per
    task, the tasks with a positive mean, an exact Wilcoxon test over tasks with Holm, and a bootstrap over tasks.
  - The smallest possible task-level p is 2/2ⁿ (5 CIC binary tasks: 0.0625).
  - **Objective × readout interactions:** for each objective, the difference of its effect between two readouts,
    tested the same way.
  - The **CIC binary-only and multiclass tables** are produced with the same grouping as ToN.
- **Low false-alarm verification** (`analysis/low_fpr.py`, no training). Tasks: CIC all attacks; ToN backdoor, all
  attacks, scanning. Models: A7, A8, A12, RBF mean-similarity, RF, RBF-SVM.
  - The calibration scores of T4 were not saved, so the 50,000-row large benign set is split into a calibration half
    (threshold) and an evaluation half (achieved FPR).
  - Reported: recall at 0.1%, 0.5% and 1% FPR and the achieved FPRs. 95% bootstrap intervals resample the attacks and
    both benign halves and re-derive the thresholds (91–95% coverage in a simulation at these sizes).
  - Also reported: standardised partial ROC-AUC over FPR ≤ 1%, and recall on unseen vs repeated attack rows.
- **E12 on ToN (post-hoc extension, the only new training).**
  - A12 is trained for 900 steps on all E3 tasks and seeds (100 jobs, one arm), to compare A10/A11 (300 QMeL + 600
    fine-tuning steps) with end-to-end training at an **equal budget**.
  - Reason: A11 − A12 was +0.012 (69/90) on ToN binary with 900 vs 600 steps, so that gain could be extra training.
  - The original E12 (CIC only) is not needed: on CIC the QMeL arms lose despite their larger budget.
- **Not run:** E8 (34-class; limited value) and E13 (fresh seeds). E11 (KTA training) stays optional. If it is not run,
  KTA is removed from RQ2 as a training objective; the exact relation yᵀKy = m²·D_HS and the KTA geometry measurements
  are kept.

# 0b. Ceiling rule, ToN-4 and analysis groups (v1.4, 2026-12-16)

Frozen after the ToN screening and **before any E3 result was inspected**. No CIC run or CIC result changes.

- **Ceiling rule, identical for both datasets.** A task is in the ceiling group if the best single-feature stump
  (depth-1 tree fit on the task's training candidates **with balanced class weights**) reaches macro-F1 ≥ 0.90 on the
  task's **validation** rows, compared **unrounded**. It is applied to F2 with `analysis/ceiling.py`, recomputed from
  the task data. The same weighted stump defines the per-feature artefact flag (≥ 0.90).
  - **Why balanced weights (clarified before E3 ran):**
    - The first, unweighted ToN check gave MITM 0.3333. With 390 MITM against 20,000 normal candidates, the stump
      predicted "normal" everywhere, so the score measured the imbalance, not separability.
    - A synthetic check of the same imbalance gave 0.696 unweighted vs 0.925 balanced for a well-separating feature.
    - Equal class counts give equal weights, so balanced tasks score exactly as before (checked to the last digit).
  - **Result of the weighted check (run before E3 was analysed):**
    - **CIC:** Mirai 0.993, DoS 0.966, DDoS 0.950 (the existing ceiling group). The non-flood tasks reach at most 0.791.
      Only BruteForce changed (0.619 → 0.679; 4,501 vs 20,000 candidates).
    - **ToN:** no task; DDoS 0.897764 is near threshold. MITM rose from 0.333 to 0.775 and backdoor is unchanged
      (0.883).
- **DDoS (ToN) is a near-threshold case.** It is reported as such. Every aggregate binary comparison on ToN is repeated
  without it as a sensitivity summary.
- **ToN-4 (sweeps E6, E7):** DDoS, XSS, Password (the binary tasks with the most clean records) and Types9.
- **Binary and multiclass analyses are separate on ToN.**
  - Each group gets its own comparison table, with Holm correction within the table, and its own pooled central table
    and geometry correlations.
  - The multiclass group has one task (Types9), so its pairs are its 10 seeds and the bootstrap resamples seeds.
  - Implemented as `--groups split` in `summarise.py` and `sweep.py`. The default pooled analysis is unchanged and
    remains CIC's pre-registered E1 analysis.
- **E6/E7 use the E2 arm set**, as CIC's E4/E5 (v1.2): A1, A2, A3, A7, A8, A9, A12, A14 + classical models; 5 seeds;
  QMeL mini-batches of 200 above 200 rows per class. The anchor point is E3 (seeds 0–4). In E7, Types9 uses 25, 50
  and 100 rows (200 from E3).
- **Diagnostic, train–test representation overlap** (`analysis/overlap.py`). For every job it records how many
  validation and test rows equal a training row:
  - in the q selected features;
  - after the angle transform;
  - and how many equal a training row of another class.

  Cleaning removes identical records across the split, but a coarse feature or clipping at the training percentiles can
  make different records coincide. The split, the rows and the models are not changed.
  - **Follow-up (`analysis/matched.py`):** balanced accuracy of every model separately on unmatched, matched and
    contradicted test rows, rebuilt from the saved test scores (checked against `metrics.csv`). It also gives the
    quantum–classical gap on new vs repeated rows. This is descriptive and changes no result.

# 0c. Amendments for ToN-IoT (v1.3, 2026-12-16)

Decided after the ToN-IoT inventory and cleaning (`docs/E0_ton_inventory.md`) and before any ToN task was built or any
ToN model trained. No CIC-IoT-2023 decision changes.

- **Inputs (33):**
  - 10 numeric quantities and 23 categorical fields. The categorical fields include numeric codes: DNS class, type and
    rcode, HTTP status. `-` ("not applicable") is its own category.
  - Not inputs: identifiers (`ts`, IPs, ports, `uid`) and free text (`dns_query`, `http_uri`, `http_user_agent`,
    `ssl_subject`, `ssl_issuer`, `http_referrer`).
  - Cleaning as for CIC on these inputs: copies kept once; records with more than one type removed; test ⇔ hash % 5 = 0;
    869 normal rows with a non-number in a numeric input dropped.
- **Ransomware is excluded from the predictive benchmark.** Only 91 clean records are left (73 training), fewer than the
  200 per class trained on. Its full cleaning statistics stay in E0.
- **Tasks:**
  - 8 binary tasks (backdoor, DDoS, DoS, injection, MITM, password, scanning, XSS vs normal);
  - all attacks vs normal (equal shares of the 8 types);
  - a 9-class task (`Types9`, replaces T-M10).
- **Backdoor and MITM:**
  - In the three tasks that contain them as a class (`Backdoor_vs_Normal`, `MITM_vs_Normal`, `Types9`), every class has
    100 validation and 300 selection rows. Backdoor keeps 506 training candidates and MITM 390.
  - 200 training rows per class are drawn independently for each seed; all arms of a seed share them (paired).
  - Their test sets are all held-out rows (238 and 204).
- **No oversampling:** the runner stops if a class has fewer candidates than the requested training size.
- **E7 (learning curves):** the 9-class task is limited to 25, 50, 100 and 200 rows per class. The binary ToN-4 tasks keep
  25–800.
- **Preprocessing:**
  - Unchanged levels: global rule (constant columns, Spearman 0.999 redundancy, log1p), per-task mRMR ranking on the
    selection pool, angle scaling on each training subset.
  - ToN-specific: one-hot encoding of the categorical inputs, fitted once on the global training sample, with no grouping
    of rare categories.
  - log1p is considered for numeric inputs only: a 0/1 column only changes scale under log1p, so its skewness cannot
    change.
- **Feature set:** F2 = all 33 inputs; no construction-dependent field is known for ToN. The stump screening is reported per
  task; the artefact review and the ToN-4 choice follow it.
- **Duplicate reporting:** within-label duplicates and cross-label conflicts are reported separately for every original
  label, with a label × label matrix. The record representation is verified: column roles, hash = exact equality (checked
  with an independent second hash), effect of canonicalisation, and the pools against the deduplication.

# 0d. Amendments after E2 (v1.2, 2026-12-15)

Recorded before E4/E5 were run.

- **E4 (qubits) and E5 (training sizes) use the E2 arm set** (A1, A2, A3, A7, A8, A9, A12, A14 + all classical models) instead of the sweep set, for the same reasons as E2 (v1.1). 5 seeds (0–4).
- **The anchor point (4 qubits, 200 rows) is E1** restricted to seeds 0–4; it is not run again.
- **QMeL mini-batches above 200 rows per class:** for 400 and 800 rows per class, each QMeL step uses 200 random rows per class (same 300 steps). Reason: full-batch QMeL on 8 classes × 800 rows compares 6,400 states with each other at every step (several GB). Up to 200 rows per class it stays full batch, as in E1; the pilot reproduction is unchanged.
- **Curves** average each model over the tasks it has at every point (the VQC readout cannot do 8 classes with 2 qubits, so its 2-qubit point excludes the 8-class task).

# 0e. Amendments after E1 (v1.1, 2026-12-15)

Recorded after E1 and before E2 was run. Neither changes how E1 is analysed.

- **E13 (20-seed confirmation) deferred.** Reason: in E1 the comparisons it would re-test are already consistent across 60 task-seed pairs, with 95% bootstrap intervals excluding zero after Holm correction (e.g. P1 58/60, P2 52/60 and 55/60). Fresh seeds on the same test sets add little; the ToN-IoT replication (E3) is the stronger independent check. E13 can still be run unchanged if needed.
- **E2 arm set reduced** from the sweep set to the arms that carry E1's conclusions: A1, A2, A3 (fixed encoding, three readouts), A7, A8, A9 (normalised QMeL, three readouts), A12, A14 (end-to-end, VQC and QSVM), plus all classical models. A15 and A16 are dropped: in E1 A15 showed no effect (P5) and A16 answers a different question (P6). The HS-QMeL arms are dropped because the normalised cost is the QMeL variant with an effect in E1. Reason: workload; 4 trainings per job instead of 6.
- **E2 masking defined as two runs:** F1 with `Number` and `Tot sum` masked (5 seeds, compared with F1), and F2 with `Time_To_Live`, `HTTPS` and `IAT` masked (5 seeds, compared with E1). Masked columns are replaced by their training median, in the same feature positions.

# 0f. Changes in v1.0 (2026-12-15)

- **Frozen after the timing pilot.** No design change. Validation macro-F1 is now recorded for every model, so the best quantum arm and the best classical model (P7) are chosen on validation only. The deprecated `probability` argument of the RBF-SVM was removed (no effect on results).
- **Measured timings** replace the hypothetical table in Section 8 (single worker, one job = all 20 arms + 6 classical models): Spoofing 4 qubits / 200 rows 179 s; Spoofing 8 qubits / 800 rows 1,933 s; 8-class 4 qubits / 200 rows 274 s; 34-class 6 qubits / 200 rows 2,128 s; the λ selection of A15 adds 84–377 s once per configuration.
- **E1 estimate:** 90 jobs at about 140 s (binary) and 220 s (8-class) = about 3.7 h of compute, about 1 h with 8 workers.

# 0g. Changes in v0.5

- **E0 (CIC) done:** cleaning counts, global preprocessing and screening are recorded in `docs/E0_data_audit.md`. Consequences: the flood tasks stay a ceiling group; no environment-sensitive feature is removed by rule; C-M34 needs smaller slices.

- **Preprocessing split into three levels** (Section 4.4): **global** (cleaning, constant and redundant columns, log1p; identical for every task, as in the earlier conference pipeline), **per task** (mRMR ranking on the selection pool), **per training subset** (angle scaling). v0.4 decided the column cleaning per task.

# 0h. Changes in v0.4 (alignment with the implementation)

- **Construction-dependent features:** `Number` and `Tot sum` only. The 39-feature release has no `Weight` column.
- **$\lambda$ for A15:** chosen per configuration (task, qubits, training size) on seed 0; ties go to the smallest $\lambda$ (closest to plain end-to-end training).
- **QSVM:** scikit-learn `SVC` on the precomputed kernel (one-vs-one training; one-vs-rest decision scores for multiclass).
- **A13/A14** reuse A12's encoding, so they are skipped wherever A12 cannot run (multiclass with too few qubits).
- **Slice sizes per class** (Section 4.4) fixed as implemented.
- **Reproduction check passed:** the new code reproduces 36/36 per-seed values of the Study 1 sweep (Spoofing, 2 qubits, 10 rows, seeds 0–8: fixed VQC, QMeL + frozen VQC, end-to-end, QMeL + fidelity).

# 0i. Changes from v0.2

- **Four research questions** instead of five.
- **Kernel–target alignment (KTA)** added as a third, supplementary training objective. The QMeL ↔ KTA relation is stated exactly (Section 5.2).
- **QSVM** = quantum fidelity kernel + classical SVM solver, counted as a trained readout.
- **Classical RBF mean-similarity classifier** added as the counterpart of the fidelity classifier.
- **Artefacts:** three feature sets. The 0.90 stump threshold now only **flags** features; it does not remove them. A masking experiment is added (Section 4.3).
- **Budgets:** an explicit table, plus an equal-budget control (Section 6).
- **Seeds:** 10 main, 5 sweeps (descriptive), **20 fresh seeds** for the confirmatory comparisons.
- **34-class:** optional appendix. Multiclass VQC readout defined exactly.
- **Security metrics** extended: PR-AUC, detection at 1% and 0.1% FPR, precision at 1% and 5% prevalence.
- **Earlier conference submission:** not cited in the manuscript while under review, but **disclosed to the IJIS editor** (Section 2).
- **Run counts:** overlapping configurations reused; four-setting timing pilot.

# 1. The question

> **Does learning *where* network records are placed in a quantum state space improve intrusion detection, and how does the answer depend on the objective that learns the representation and on the readout that turns it into a decision?**

Notation: $D_{\mathrm{HS}} = \mathrm{Tr}[(\rho-\sigma)^2]$, following Lloyd et al. (some texts write this squared quantity as $D^2$). Background: *Lesson 1*.

# 2. Relationship to the earlier conference submission

| Earlier submission (under review) | This paper |
|---|---|
| Dataset shortcut audit | Quantum representation learning |
| Fixed-encoding VQC benchmark | Trainable quantum feature maps, 16 configurations |
| CIC-IoT-2023 | CIC-IoT-2023 and ToN-IoT |
| Readout limits a fixed VQC | Objective × readout × state geometry |

- **In the manuscript:** the shared data cleaning is described in full as method. Earlier findings are not presented as new contributions, and no text is reused.
- **To the editor:** the related manuscript under review is disclosed in the cover letter, with the differences above.
- **IJIS overlap policy:** must be checked against the current submission guidelines before submission. The citation is added once the earlier paper is published.

# 3. Research questions

| RQ | Question |
|---|---|
| **RQ1 — Representation learning** | To what extent do trainable quantum feature maps improve intrusion detection compared with fixed quantum encodings and competitive classical models? |
| **RQ2 — Objectives and readouts** | How do metric learning (HS, normalised), kernel–target alignment, end-to-end optimisation and joint training affect fidelity-based, kernel-based and variational classifiers? |
| **RQ3 — Geometry** | To what extent do purity, class overlap, distinguishability and kernel alignment explain detection performance? |
| **RQ4 — Security robustness and scalability** | How consistent are the effects across attack families, datasets, lab artefacts, training sizes, qubit counts and false-alarm constraints? |

**Expected central statement to test:** *whether a learned quantum representation helps depends on the objective that built it, the readout that uses it, and the traffic.*

# 4. Data

## 4.1 CIC-IoT-2023 (main)

- **Cleaning:** NaN/inf removed; exact duplicates kept once; label-conflicting vectors removed; hash split 80/20.
- **Tasks:**
  - **C-B1 … C-B7:** each family vs Benign (DDoS, DoS, Mirai, Recon, Spoofing, BruteForce, Web);
  - **C-B8:** all attacks vs Benign;
  - **C-M8:** 8 classes;
  - **C-M34:** 34 classes (optional appendix, only if the per-label counts after cleaning allow it; checked in E0).

## 4.2 ToN-IoT (independent cross-dataset replication)

- **Files:** the **full processed network CSVs** (not the train_test subset), with the sampling documented completely.
- **Inputs exclude:**
  - IP addresses and direct identifiers;
  - **timestamps** (kept only for splitting and auditing);
  - **ports** (a conservative choice: they can carry service information, but also lab-specific patterns; stated as such);
  - high-cardinality text fields (DNS query, HTTP URI, user agent, SSL subject/issuer).
- **Low-cardinality categorical fields** (protocol, service, connection state, …) are one-hot encoded, with the encoding fitted on training rows only.
- **Same cleaning as CIC.**
- **Tasks:**
  - **T-B1 … T-B9:** each attack type vs normal (backdoor, DDoS, DoS, injection, MITM, password, ransomware, scanning, XSS);
  - **T-B10:** all attacks vs normal;
  - **T-M10:** 10 classes.
- **Wording in the paper:** "independent cross-dataset replication". Models are trained and tested within each dataset; no fitted model is transferred.

## 4.3 Lab artefacts: three feature sets

**Screening (fixed).** A feature is **flagged** if its single-feature stump reaches macro-F1 ≥ 0.90 on a non-flood task, or if its definition depends on how the dataset was built. A flagged feature is then classified by its **provenance**, because a highly predictive feature is not automatically an artefact.

| Category | CIC-IoT-2023 features | Reason | Treatment |
|---|---|---|---|
| **Construction-dependent** | `Number`, `Tot sum` | `Number` = packets per record = the window size chosen per family (10 or 100 packets); `Tot sum` = sum over that window | removed from the primary set |
| **Environment-sensitive** | `Time_To_Live`, `HTTPS`, `IAT` | TTL: OS and network path of the lab machines. HTTPS: the lab's benign traffic mix. IAT: capture timing. | kept in the primary set, removed in a sensitivity set |

**Evidence so far** (pilot task files, stump macro-F1 on validation):

- **None of the environment-sensitive features reaches 0.90 alone:** `Time_To_Live` 0.49 (Recon) / 0.54 (Spoofing); `HTTPS` 0.73 / 0.61; `IAT` 0.56 / 0.63.
- **Together they still mattered:** in the pilot, removing TTL and HTTPS erased the only QMeL-alone lead.
- This is why they are tested by **ablation**, not removed by rule.

| Feature set | Description | Role |
|---|---|---|
| **F1 — Original** | all eligible features | sensitivity |
| **F2 — Construction-clean** | construction-dependent features removed | **primary** |
| **F3 — Conservative** | F2 minus `Time_To_Live`, `HTTPS`, `IAT` | sensitivity |

**Masking control.** If features are re-ranked after removal, the effect mixes "losing the artefact" with "getting different features". So we also keep **F1's selected features in the same positions** and replace only the flagged columns by their training median. This isolates the artefacts' own influence.

The ToN-IoT equivalents are decided by the same screening in E0.

## 4.4 Splits, sizes and feature selection

**Three levels of preprocessing:**

| Operation | Global (per dataset and feature set) | Per task | Per training subset |
|---|---|---|---|
| Invalid records, duplicates, label conflicts, hash split | ✓ | | |
| Removal of the feature set's excluded features (F2: construction-dependent; F3: + environment-sensitive) | ✓ | | |
| Negative IAT → 0; constant features; Spearman $\lvert\rho\rvert \ge 0.999$ redundancy; choice of log1p features | ✓ | | |
| Mutual information and mRMR ranking (selection pool; features constant in that pool excluded) | | ✓ | |
| Top 2, 4, 6 or 8 features | | ✓ | |
| Percentile-based angle scaling to $[0, \pi]$ | | | ✓ |
| Quantum representation learning, classical models | | | ✓ |

- **Rows for the global decisions:** the first 50,000 training rows of **every** family in content order (equal shares, so the flood families do not dominate), **excluding every validation row** of every task. Test rows are in the other split. The decisions are saved in `reports/global_preprocessing_<feature set>.json`.
- **Why global:** all tasks share one candidate feature space. Differences between tasks then cannot come from different available features, log transforms or redundancy decisions. It also matches the earlier conference pipeline.
- **Limitation:** a feature that is redundant globally could still carry information for one minority family. The threshold is kept conservative ($\lvert\rho\rvert \ge 0.999$) for this reason.

> *Wording for the paper:* Feature preprocessing was performed globally within each dataset using the training partition to establish a consistent candidate feature space across classification tasks. Constant and highly redundant features were removed, and logarithmic transformations were determined prior to task construction. Subsequently, task-specific supervised feature selection was performed using an independent feature-selection pool. For each task and input dimensionality, all quantum and matched classical models received identical selected features and training observations.


- **Disjoint slices per class**, in the content-defined order of the clean pools:
  - **training split:** validation (500) | selection pool (5,000) | calibration (10,000; benign, binary tasks only) | training candidates (up to 20,000);
  - **test split:** fixed test (1,000) | large benign test (50,000; binary tasks only).
- For all-attacks, the attack class takes equal shares of every slice from the 7 families.
- Thresholds for the low false-alarm metrics are calibrated on the calibration slice and evaluated on the large benign test set.
- **Training sizes:** 200 rows per class (main); 25, 50, 100, 200, 400, 800 (learning curves).
- **Features:** $n$ (one per qubit), selected once per task by mRMR on a **selection pool disjoint** from training, validation and test rows.
- **Interpretation of the learning curves (stated in the paper):** *performance as a function of training size under a fixed feature representation*. It is not label efficiency in the strict sense, since selection and validation use more labels.

# 5. Models

## 5.1 Encodings

- **Trainable encoding** $U_\eta(x)$: data re-uploading ($L = 2$), a trainable scale per feature and per upload, neighbour $ZZ$ and $R_Y$ gates (26 parameters at 4 qubits). It starts next to a plain angle encoding.
- **Scales-only encoding (A16):** the $ZZ$ and $R_Y$ gates are removed from the encoding; the readout is identical to A12. This isolates the encoding's trainable gates, **not** entanglement in the whole model (the VQC readout still entangles).

## 5.2 Training objectives for the encoding

With $A = \mathrm{Tr}\rho^2$, $B = \mathrm{Tr}\sigma^2$, $C = \mathrm{Tr}\rho\sigma$ and the fidelity kernel $K_{ij} = |\langle\psi(x_i)|\psi(x_j)\rangle|^2$:

| Objective | Loss to minimise | Used in |
|---|---|---|
| **HS-QMeL** | $1 - \tfrac12(A + B - 2C)$ | main grid |
| **Normalised QMeL** | $C / \sqrt{AB}$ | main grid |
| **KTA** | $1 - \dfrac{y^\top K y}{N\,\lVert K\rVert_F}$ | supplementary (E11) |
| **Classification** | log-loss of the VQC | main grid |
| **Joint** | $(1-\lambda)\,L_{C} + \lambda\,C/\sqrt{AB}$ | main grid (A15) |

**Exact relations (balanced classes, $m$ per class, $N = 2m$):**

$$y^\top K y = m^2\, D_{\mathrm{HS}}, \qquad \mathrm{KTA} = \frac{m\, D_{\mathrm{HS}}}{2\,\lVert K\rVert_F}.$$

- **HS-QMeL** maximises the **unnormalised** alignment (kernel polarity).
- **KTA** divides by $\lVert K\rVert_F$, which changes during training.
- **Normalised QMeL** is a third, different quantity.
- The three can learn different representations, which RQ2 tests.
- **Multiclass QMeL:** the average of the pairwise cost over all class pairs.

## 5.3 Readouts

| Readout | Decision | What is trained |
|---|---|---|
| **Fidelity classifier** | $\frac1m\sum_{i\in A}K(x,x_i) - \frac1n\sum_{j\in B}K(x,x_j)$; multiclass $\arg\max_c$ of the mean fidelity to class $c$ | nothing (200 stored states per class, equal weights) |
| **QSVM** | $\sum_i \alpha_i y_i K(x_i,x) + b$: **quantum fidelity kernel + classical SVM solver** (scikit-learn `SVC`, precomputed kernel; one-vs-one training, one-vs-rest decision scores) | SVM coefficients; $C \in \{0.1, 1, 10, 100\}$ tuned on validation |
| **VQC** | binary: $\langle Z_0\rangle$ after 2 StronglyEntanglingLayers, + bias. $K$ classes: probabilities of the $2^r$ basis states of the first $r = \lceil\log_2 K\rceil$ qubits; class $c$ ↔ basis state $c$; the $2^r - K$ unused outcomes are dropped and the $K$ probabilities renormalised; cross-entropy. | circuit + bias (Adam) |

The direct multiclass VQC readout needs $r \le$ number of qubits: 3 for 8 classes, 4 for 10, 6 for 34. It is skipped where there are fewer qubits; the fidelity and QSVM readouts always run.

## 5.4 The 16 arms, in four groups

| Group | ID | Encoding | Readout |
|---|---|---|---|
| **I — Fixed representations** | A1 | fixed | fidelity |
| | A2 | fixed | QSVM |
| | A3 | fixed | VQC |
| **II — Metric-learned** | A4 | HS-QMeL | fidelity |
| | A5 | HS-QMeL | QSVM |
| | A6 | HS-QMeL, frozen | VQC |
| | A7 | normalised QMeL | fidelity |
| | A8 | normalised QMeL | QSVM |
| | A9 | normalised QMeL, frozen | VQC |
| **III — Classification-driven** | A10 | HS pre-training + fine-tuning | VQC |
| | A11 | normalised pre-training + fine-tuning | VQC |
| | A12 | end-to-end | VQC |
| | A13 | end-to-end encoding | fidelity |
| | A14 | end-to-end encoding | QSVM |
| **IV — Regularisation and ablation** | A15 | joint classification + normalised QMeL | VQC |
| | A16 | scales only, end-to-end | VQC |

**The central results table** (repeated per task), with geometry measured for each representation:

| Representation | Fidelity | QSVM | VQC |
|---|---|---|---|
| Fixed | A1 | A2 | A3 |
| HS-QMeL | A4 | A5 | A6 |
| Normalised QMeL | A7 | A8 | A9 |
| End-to-end | A13 | A14 | A12 |

## 5.5 Classical comparators

| Quantum architecture | Classical counterpart |
|---|---|
| Fidelity classifier | **RBF mean-similarity** classifier: $\frac1m\sum_i e^{-\gamma\lVert x-a_i\rVert^2} - \frac1n\sum_j e^{-\gamma\lVert x-b_j\rVert^2}$, $\gamma$ tuned on validation |
| QSVM | RBF-SVM |
| VQC | parameter-matched MLP |
| (any) | logistic regression, random forest on the same $n$ features |
| (practical reference) | random forest on all eligible features |

All use the same rows and $n$ features, and are tuned on validation only. Random forest on all features is a **practical performance reference**, not a theoretical ceiling.

# 6. Training budgets

| Arms | QMeL steps | Classification steps | Total |
|---|---|---|---|
| A3 | 0 | 600 | 600 |
| A6, A9 | 300 | 600 | 900 |
| A10, A11 | 300 | 600 (joint fine-tuning) | 900 |
| A12, A16 | 0 | 600 | 600 |
| A15 | joint | 600 | 600 |

- **Primary question:** does adding QMeL improve an equally trained classifier?
- **Control (E12):** A12 trained for **900** steps on C-B4 (Recon) and C-B5 (Spoofing), to check whether any QMeL gain is just longer training.
- **Reported per run:** wall-clock time, batch size, and the number of circuit evaluations. One full-batch QMeL step and one mini-batch VQC step cost different amounts.
- **$\lambda$ for A15:** chosen per configuration (task, qubits, size) on validation with seed 0 from {0.1, 0.25, 0.5}, then fixed for all seeds; ties go to the smallest $\lambda$.

# 7. Metrics and statistics

- **Binary:**
  - macro-F1;
  - ROC-AUC, PR-AUC;
  - detection rate at **1% FPR**, and at **0.1% FPR** where the benign test set supports it (at least 10,000 benign rows);
  - the achieved FPR at the validation-selected threshold;
  - **precision at 1% and 5% attack prevalence**, computed as
    $$\mathrm{Precision}(\pi) = \frac{\pi\,\mathrm{TPR}}{\pi\,\mathrm{TPR} + (1-\pi)\,\mathrm{FPR}}$$
    (assumes stable class-conditional rates; e.g. TPR 0.95 and FPR 0.01 give 0.83 at 5% and 0.49 at 1% prevalence).
- **Multiclass:** macro-F1, per-class recall, confusion matrices.
- **Geometry:** $A$, $B$, $C$, normalised overlap, $D_{\mathrm{HS}}$, trace distance, KTA, kernel concentration.
- **Statistics:**
  - paired Wilcoxon over seeds, pooled over tasks; Holm over the pre-specified comparisons; bootstrap over tasks for confidence intervals;
  - **with 5 pairs the smallest possible two-sided $p$ is 0.0625**, so the sweeps are descriptive;
  - the seeds share test examples, so seed variation does not measure uncertainty about unseen networks. The ToN replication addresses that.

**Pre-specified comparisons:**

> **Editorial note (v1.4, documentation only, no result changes):** the analysis (`analysis/summarise.py`) and all
> result reports label the same pairs differently, and those labels are used in the reports and the paper:
> analysis P1 = A12 − A3 and P2 = A6 − A12, A9 − A12 (both from row P3 below); analysis P3 = A4, A7, A13 − A1 and
> A5, A8, A14 − A2 (rows P1 and P2 below); P4–P7 are the same. Every pair below is tested; only the labels differ.


| | Comparison | Question |
|---|---|---|
| P1 | A1 vs A4 vs A7 vs A13 | which encoding helps the fidelity classifier? |
| P2 | A2 vs A5 vs A8 vs A14 | which encoding gives the best SVM kernel? |
| P3 | A3 vs A6 vs A9 vs A12 | which training strategy helps a VQC? |
| P4 | A10, A11 vs A12 | does pre-training improve end-to-end training? |
| P5 | A15 vs A12 | does metric regularisation help? |
| P6 | A16 vs A12 | do the encoding's trainable gates help beyond scaling? |
| P7 | best quantum (validation-selected) vs matched counterpart and vs best classical | is the detector competitive? |

**Confirmation (E13):** every pre-specified comparison with a median difference of at least 0.01 macro-F1 in E1 is re-tested on **20 fresh seeds**, on C-B4/5/6/7 and T-B10. The rule is fixed now and applied before E13 runs.

# 8. All configurations

Shorthand: **CIC-6** = Recon, Spoofing, BruteForce, Web, all-attacks, 8-class. **ToN-4** = 3 binary tasks (the non-ceiling tasks with the most clean rows, chosen by this rule in E0) + T-M10. **Sweep set** = A3, A7, A8, A9, A12, A15, A16 (6 trainings per configuration) + matched counterparts + best classical.

| Exp. | Dataset | Tasks | Features | Qubits | Rows/class | Arms | Seeds | Trainings |
|---|---|---|---|---|---|---|---|---|
| **E1** main | CIC | C-B1–B8, C-M8 (9) | F2 | 4 | 200 | all 16 + classical | 10 | 10 × 9 × 10 = **900** |
| **E2** artefacts | CIC | CIC-6 | **F1, F3** | 4 | 200 | sweep set | 10 | 6 × 6 × 2 × 10 = **720** |
| **E2m** masking | CIC | CIC-6 | F1 positions, flagged masked | 4 | 200 | sweep set | 5 | 6 × 6 × 5 = **180** |
| **E3** ToN main | ToN | T-B1–B10, T-M10 (11) | F2 | 4 | 200 | all 16 + classical | 10 | 10 × 11 × 10 = **1,100** |
| **E4** qubits | CIC | CIC-6 | F2 | **2, 6, 8** (4 from E1) | 200 | sweep set | 5 | 6 × 6 × 3 × 5 = **540** |
| **E5** learning curves | CIC | CIC-6 | F2 | 4 | **25, 50, 100, 400, 800** (200 from E1) | sweep set | 5 | 6 × 6 × 5 × 5 = **900** |
| **E6** qubits | ToN | ToN-4 | F2 | 2, 6, 8 | 200 | sweep set | 5 | 6 × 4 × 3 × 5 = **360** |
| **E7** learning curves | ToN | ToN-4 | F2 | 4 | 25, 50, 100, 400, 800 | sweep set | 5 | 6 × 4 × 5 × 5 = **600** |
| **E8** 34-class (optional) | CIC | C-M34 (slices: validation 100, selection 500 per label; test ≥ 256) | F2 | 6 | 200 | fidelity/QSVM arms + A12, A15 | 5 | **20** |
| **E11** KTA | CIC + ToN | C-B4, C-B5, C-B8, T-B10 | F2 | 4 | 200 | KTA encoding × fidelity, QSVM, frozen VQC | 10 | 2 × 4 × 10 = **80** |
| **E12** budget control | CIC | C-B4, C-B5 | F2 | 4 | 200 | A12 at 900 steps | 10 | **20** |
| **E13** confirmation | CIC + ToN | C-B4–B7, T-B10 | F2 | 4 | 200 | arms in retained comparisons | 20 new | ≤ 7 × 5 × 20 = **≤ 700** |
| **E9** geometry | — | from all | — | — | — | — | — | none |
| **E10** security | — | from E1, E3 | — | — | — | — | — | none |

**Total:** at most about **6,100** quantum trainings, plus SVM fits and classical models. The 4-qubit / 200-row configurations of E4–E7 reuse E1 and E3 (seeds 0–4).

**Timing pilot before freezing** (1 seed, all relevant arms):

| Pilot | Qubits | Rows/class | Classes |
|---|---|---|---|
| standard binary | 4 | 200 | 2 |
| large binary | 8 | 800 | 2 |
| multiclass | 4 | 200 | 10 |
| stress test | 6 | 200 | 34 |

The QSVM kernel grows with the square of the training size: 34 classes × 200 rows = 6,800 rows → a 6,800 × 6,800 float64 kernel of about 370 MB. The pilot decides whether E8 is feasible.

| Mean time per training | Sequential | 8 workers (ideal) |
|---|---|---|
| 30 s | ≈ 51 h | ≈ 6 h |
| 1 min | ≈ 102 h | ≈ 13 h |
| 3 min | ≈ 305 h | ≈ 38 h |

# 9. Pilot evidence (Study 1, exploratory)

| Finding (Spoofing, 4 qubits, 200 rows, 10 seeds) | Value |
|---|---|
| QMeL-then-frozen VQC vs fixed VQC | +0.039 macro-F1, 10/10 seeds |
| End-to-end vs QMeL-then-frozen | +0.023, 7/10; not significant after Holm; unequal steps |
| Normalised overlap during training | HS cost +0.15 to +0.26 (tightens); normalised cost −0.12 to −0.21 (separates) |
| QMeL-alone lead without `Time_To_Live` and `HTTPS` | +0.004, $p = 0.24$ (disappears) |

# 10. Order of work

1. **Freeze v1.0** after the timing pilot.
2. **New repository:** CIC cleaning (from the earlier pipeline), ToN loader, QMeL/KTA/readout code, maths tests (fidelity invariance, $y^\top K y = m^2 D_{\mathrm{HS}}$, parameter counts), one runner.
3. **E0:** ToN inventory, per-label counts (C-M34), artefact screening on both datasets.
4. **E1, E3 → E2, E2m → E4–E7 → E11, E12 → E13 → E8** (if feasible); E9 and E10 alongside.
5. **Writing:** background and methods now; results after each experiment.

# 11. Title options

- **Learning Quantum Representations for Network Intrusion Detection: Metric Learning, Kernel Methods and Variational Classification** (proposed)
- Trainable Quantum Feature Maps for Network Intrusion Detection: A Comparative Study of Learning Objectives and Readouts
- Does Quantum Metric Learning Improve Network Intrusion Detection?
