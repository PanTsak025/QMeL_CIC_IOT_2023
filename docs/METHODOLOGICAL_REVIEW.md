# Methodological review — independent verification (PROTOCOL v1.6, 2026-12-17)

An independent review of the repository raised the issues below. Each was checked against the code; the code used for
E1–E12 is identical to the repository version checked here (compared file by file). Counts that depend on the real
task files were confirmed by `analysis/audit_sampling.py`, `fs_discrete_diagnostic.py` and `costs.py` on the real
data (`posthoc_outputs/8`–`10`, 2026-12-17); every count below that depends on them is from those outputs.

Verdicts: **confirmed**, **partially confirmed** (confirmed with a narrower scope), **rejected**.

---

## A.1 Pooled tasks: QMeL checkpoint selection and geometry used a family-biased validation subset — **confirmed, narrower scope than stated**

- **Original observation.** Task builders concatenate attack rows in family order; QMeL checkpoint selection uses
  the first `eval_rows = 200` validation rows per class; geometry uses the first 200; the first 200 attack rows of
  the pooled tasks therefore contain only some families (CIC DDoS 72, DoS 72, Mirai 56; ToN backdoor 63, DDoS 63,
  DoS 63, injection 11).
- **Source.**
  - `data/build_tasks_cic.py: class_rows` (also used by `build_tasks_ton.py`): each source family contributes
    `ceil(n / k)` rows to every slice, and the families are appended in source order. The pooled class's validation
    slice is therefore stored as consecutive family blocks: CIC 7 × 72 = 504 rows, ToN 8 × 63 = 504 rows.
  - `qmelnids/training.py: train_encoding`, line 46: `va = [g[: s["eval_rows"]] for g in _groups(A_va, y_va, classes)]`.
  - `qmelnids/geometry.py: geometry`, line 33: `A[y == c][:rows_per_class]`, with `geometry_rows = 200`
    (`qmelnids/arms.py: DEFAULTS`).
- **Independent verification.**
  - By construction, the first 200 attack validation rows are CIC DDoS 72 + DoS 72 + Mirai 56, and ToN backdoor
    63 + DDoS 63 + DoS 63 + injection 11. These are exactly the reviewer's numbers, reproduced by
    `tests/test_sampling.py::test_cic_original_first_200_matches_review` and `::test_interleave_...`.
  - **On the real files: confirmed exactly** (`posthoc_outputs/8_audit_sampling.txt`). Only the two pooled tasks have a
    multi-family class (Labels34 included in the check).
- **Scope (narrower than the observation).** Only two things use the first 200 rows:
  1. QMeL / KTA checkpoint selection (`train_encoding`): the encodings of A4–A11 (and K1–K3, which were not run);
  2. the geometry measurements.

  **Not affected:**
  - the VQC checkpoints (`train_vqc` scores the full validation set), so A3, A12, A13, A14, A15 and A16 are not
    affected *through validation*;
  - the QSVM C selection (`qsvm`: full validation);
  - every classical model (`_select`: full validation);
  - the A15 λ selection (full-validation macro-F1).

  The end-to-end test `tests/test_sampling.py::test_validation_order_changes_only_qmel_and_geometry` confirms that
  reordering validation leaves A2, A3, RF, RBF-SVM and RBF-mean bit-for-bit identical.
- **Tasks affected.** Only classes built from several families: the pooled `AllAttacks_vs_Benign` (CIC) and
  `AllAttacks_vs_Normal` (ToN).
  - Every other class (single-family binary tasks, Families8, Types9) has one family. Its validation rows are in
    the content-hash order of the clean pool, so its first 200 are a random sample of that family, not a biased
    one.
  - The audit script lists every task with a multi-family class, to confirm this on the real files.
- **Correction.** `val_order = "family_interleave"` (`qmelnids/data.py: interleave_order`, applied in
  `arms.prepare`).
  - Within a multi-family class the validation rows are reordered round-robin across families, so the first 200
    contain every family: ToN 25 each; CIC 29, 29, 29, 29, 28, 28, 28.
  - Single-family classes keep their exact order (tested), so applying the setting anywhere leaves every
    unaffected task unchanged.
  - **Why a stratified 200 rather than the full validation set:**
    - It removes the bias while keeping the 200-row budget that every other task used. The correction then changes
      composition only, not the validation size, and the corrected pooled tasks stay comparable to the uncorrected
      single-family tasks they are analysed with.
    - The full set is computationally feasible, but it would change the QMeL selection rule for the pooled task
      only.
- **Experiments affected.**
  - E1, E3 (pooled task: A4–A11, geometry);
  - E2, E2m, E4, E5 (CIC pooled task: A7–A9, geometry);
  - downstream analyses using those rows: E9 geometry, E10 security for the QMeL arms, the v1.5 within-task
    geometry, task-level statistics, interactions and low-FPR verification.

  E6 and E7 do not contain the pooled task, so they are not affected. E12 (A12x900) does not use QMeL; its
  comparison with A10/A11 on the pooled task is affected through A10/A11.
- **Impact on conclusions (E14, `docs/E14_sampling_corrections.md` §6.5).** No registered conclusion changes direction.
  Pooled-task geometry levels were strongly biased; the orderings between representations were not.

## A.2 ToN pooled training subset under-represents backdoor and MITM — **confirmed for ToN; partially confirmed (random variation only) for CIC**

- **Original observation.** ToN pooled candidates are backdoor 218, DDoS 2,500, DoS 2,500, injection 2,500,
  MITM 102, password 2,500, scanning 2,500, XSS 2,500. 200 attack rows are drawn without stratification, giving
  about 2.5 backdoor and 1.5 MITM per seed, with some seeds containing no MITM.
- **Source.**
  - `class_rows` targets `ceil(20,000 / 8) = 2,500` candidates per type. Backdoor has 906 training rows −
    63 validation − 625 selection = 218, and MITM has 790 − 63 − 625 = 102, so they cannot fill their share.
  - `qmelnids/data.py: training_rows` takes the first n of a seeded permutation of the class's candidates, so the
    expected composition is proportional to the candidates: backdoor 200 · 218/15,320 = 2.85; MITM 1.33.
  - P(no MITM in a seed) = C(15,218, 200)/C(15,320, 200) ≈ 0.26, so about 2–3 of 10 seeds are expected to have none.
- **Independent verification.**
  - Confirmed by code and on the real files (`posthoc_outputs/8_audit_sampling.txt`):
    - original training: backdoor 2.5 per seed (minimum 1); MITM 1.5, **absent in 2 of 10 seeds**;
    - selection pools balanced: CIC 715 per family, ToN 625 per type;
    - no validation or test row identical to a training candidate in any task.
  - **CIC:** every family fills its share (2,858 × 7 = 20,006 candidates, as printed by `ceiling.py`:
    "20000/20006"). The draw is therefore unbiased in expectation, with only sampling variation (about 28.6 ± 4.9
    per family). This is a weaker issue than ToN's.
- **Documentation error found.** `docs/E0_ton_inventory.md` and the project record state "15,320 candidates in equal
  shares". The shares are equal only as a target; backdoor and MITM fall short. To be corrected.
- **Correction.** `train_stratify = True` (`qmelnids/data.py: training_rows`, `family_allocation`).
  - A multi-family class draws ⌊n/k⌋ rows per family, and the n mod k remainder goes to families rotated by seed:
    ToN 25 each at n = 200; CIC 28–29.
  - It reuses the original permutation, so benign rows are identical to the original run (tested), and subsets are
    nested across sizes 25–800 (tested). An infeasible allocation raises an error instead of oversampling (tested).
  - Feasible everywhere needed: ToN at n = 200 needs 25 ≤ 102 (MITM); CIC at n = 800 needs 115 ≤ 2,858.
- **Experiments affected.** All arms of the pooled tasks in E1, E2, E2m, E4, E5 (CIC) and E3, E12 (ToN).

## 6.1 Statistical inference — **confirmed; one statement in our post-hoc report was wrong**

- **Minimum attainable p-values.** With n tasks and an exact two-sided Wilcoxon test the minimum p is 2/2ⁿ:
  - 5 tasks: 0.0625;
  - 8 tasks: 0.0078;
  - 9 tasks: 0.00390625.
  - After Holm over m comparisons, the smallest adjusted p is m · 2/2ⁿ: ToN with 15 comparisons 0.0586, with 18
    0.0703. **No task-level comparison table can reach 0.05**, whatever the agreement across tasks.
  - The 9-row interaction table: 9 × 0.0039 = 0.035, so it can.
- **Wrong statement.** `docs/posthoc_v15_results.md` §2 says "one needs all 9 tasks plus a margin on ToN". That is
  incorrect: it is impossible. The statement is corrected (v1.6). The claim that three ToN interaction contrasts
  survive Holm at task level (p = 0.035) is correct: 9-row table.
- **Further dependence (found in this audit).**
  - (i) All binary tasks of a dataset share the same benign rows: `class_rows` reads the first rows of the same
    benign pool.
  - (ii) The pooled task's attack rows are the first rows of each family pool, i.e. a subset of the rows used by the
    single-family tasks.
  - Tasks are therefore not independent, and task-level tests are approximate. The sensitivity analysis without
    the pooled task removes (ii); (i) is stated as a limitation.

## 6.2 Mathematical interpretation — **confirmed definitions; some wording to correct**

- **Definitions** (`qmelnids/objectives.py`): HS loss 1 − D_HS/2; normalised loss C/√(AB); KTA loss
  1 − yᵀKy/(N ‖K‖_F). All are identical to the review's definitions.
  - For balanced classes yᵀKy = m²·D_HS (checked by `tests/test_math.py`).
  - Normalised KTA divides by ‖K‖_F, so it is not the same objective as HS-QMeL. Our protocol already states this
    (§5.2).
- **Wording to correct:**
  - `posthoc_v15_results.md` §1 "separation explains the gain" and "the theoretically expected predictor" become
    association language, with no causal claim.
  - E4 report: "the separated representation ... becomes harder for a one-qubit VQC readout to use" is a
    hypothesis, not a result.
  - "Normalised QMeL makes classes separate" becomes "minimises the relative class overlap C/√(AB)". It can lower
    this ratio by raising purities as well as by lowering C.

## 6.3 Parameter matching — **confirmed; our documentation was wrong**

- From `qmelnids/encoding.py: n_map_params` and `qmelnids/classical.py: quantum_param_count, matched_hidden` at
  4 qubits:

| Model | Parameters |
|---|---|
| trainable encoding | 26 |
| VQC readout (2 StronglyEntanglingLayers) | 24 |
| binary end-to-end model (encoding + readout + bias) | 51 |
| matched MLP, binary (8 hidden units) | 49 |
| matched MLP, 8 classes (3 hidden units) | 47 |
| matched MLP, 9 classes (3 hidden units) | 51 |

- **Errors in our documents.** The project record (limitation 6) and earlier messages say the matched MLP has "26
  parameters". That is wrong: 26 is the encoding alone. To be corrected to "approximately parameter-matched to the
  end-to-end model (49 vs 51)".
- **Consequence.** The 3-hidden-unit multiclass MLP explains its collapse on 8 and 9 classes.

## 6.4 Feature selection — **confirmed**

- **Implementation** (`build_tasks_cic.py: build` and `build_tasks_ton.py: mrmr_ranking`, identical procedure):
  1. mutual information with the class on the standardised selection pool;
  2. greedy ranking by mutual information;
  3. skipping a feature whose |Spearman ρ| with an already ranked feature is ≥ 0.95.

  This is an **MI ranking with a correlation-based redundancy filter**, not textbook mRMR, and it must be described
  as such.
- **One-hot columns.** `mutual_info_classif` is called without `discrete_features`, so the ToN one-hot columns are
  estimated as continuous. A synthetic check earlier gave estimates close to the exact discrete MI.
- **Diagnostic.** `analysis/fs_discrete_diagnostic.py` rebuilds every ToN selection pool, verifies the rebuild
  reproduces the stored ranking, and reruns it with the one-hot columns declared discrete. **On real data
  (`9_fs_diagnostic.txt`): the rebuild reproduces every stored ranking. The top-4 features are identical in all
  10 ToN tasks, and the top 8 share 7–8 features. No material effect; no rerun.**

## 6.5 Learning curves — **confirmed; two further confounds found**

- **Confirmed** (code):
  - the selection pool adds 5,000 labelled rows per class (or 300 in the rare-class tasks);
  - the fidelity readout stores at most `n_ref = 200` states per class (`reference_states`);
  - QMeL uses 200 rows per class per step above 200 rows (`qmel_batch`, E5 and E7).
- **Found:**
  - (i) **RBF-mean** stores *all* training rows as references (`RBFMean.fit`). Above 200 rows it uses more
    references than the fidelity classifier, so their comparison is not like-for-like there.
  - (ii) **The VQC trains for a fixed 600 steps of 32 rows at every size**: about 384 passes over the data at
    25 rows per class, about 12 at 800. Its plateau is therefore not only a capacity effect.
- Wording: training sizes are the rows used to fit the representation and the classifier. The pipeline also uses
  the selection and validation slices.

## 6.6 Qubit scaling — **confirmed**

`arms.prepare` takes the top-q ranked features (`feature_columns(T, q)`), so q changes the inputs, the parameters
((L+1)q + L(2q−1) + 6q + 1), the state dimension and the optimisation together. E4 and E6 are joint feature–qubit
scaling.

## 6.7 Training budget — **confirmed (wording)**

E12 matches optimisation **steps** (A11 = 300 QMeL + 600 fine-tuning; A12x900 = 900), not compute. A full-batch
QMeL step costs differently from a 32-row VQC step. `analysis/costs.py` reports the measured wall-clock time per arm
from the saved job timings. **On real data (`10_costs.txt`, ToN):**
  - A11 (300 QMeL + 600 fine-tuning steps) takes a median 48.2 s per job, against 33.5 s for A12x900, a ratio of
    1.36 (IQR 1.23–1.53);
  - 300 full-batch QMeL steps take about 26 s;
  - matched steps therefore give A11 about a third more compute.

## 6.8 Dataset cleaning and generalisation — **confirmed (documentation)**

- **Conflicting records change the evaluated population.** The per-label retained fractions are already reported in
  `docs/E0_ton_inventory.md` (e.g. backdoor 0.23%, ransomware 0.12%, DoS 2.7% of raw rows) and
  `docs/E0_data_audit.md`.
- **Six distinctions to keep:**
  1. duplicate removal on all inputs;
  2. repeated vectors after selecting 4 features (diagnostic);
  3. previously unmatched input representations;
  4. unknown attack families (not studied);
  5. temporal generalisation (E16);
  6. cross-dataset transfer (not studied).

  The two-dataset design is an independent within-dataset replication.

---

## Summary

| Issue | Verdict | Experiments affected | Action |
|---|---|---|---|
| A.1 validation subset of pooled tasks | confirmed (QMeL checkpoints + geometry only) | E1, E3, E2, E2m, E4, E5 (pooled task); analyses using them | E14, E14v |
| A.2 pooled training composition | confirmed (ToN), partial (CIC: random variation) | same, all arms | E14 |
| 6.1 task-level inference | confirmed; one wrong statement | analyses | corrected wording; sensitivity without the pooled task |
| 6.2 mathematical wording | definitions confirmed; wording to correct | documents | corrected |
| 6.3 parameter matching | confirmed; documentation wrong | documents | corrected |
| 6.4 feature selection naming / one-hot MI | confirmed | E1–E7 (description only): top-4 identical in all 10 ToN tasks | wording corrected; no rerun |
| 6.5 learning-curve confounds | confirmed + 2 found | E5, E7 interpretation | documented |
| 6.6 joint feature–qubit scaling | confirmed | E4, E6 interpretation | documented |
| 6.7 budget = steps, not compute | confirmed | E12 interpretation | costs measured |
| 6.8 population and generalisation terms | confirmed | documents | documented |
| (new) shared benign rows; pooled rows ⊂ family rows | found | task-level statistics | limitation; sensitivity without the pooled task |
| (new) fixed VQC step budget across sizes | found | E5, E7 interpretation | documented |

**Not affected:** every single-family binary task, Families8, Types9, E6, E7, the data cleaning and the splits.
