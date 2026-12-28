# Project record — Learning quantum representations for network intrusion detection

> **Update 2026-12-28:** E14, E15, E17 and the CIC budget control are complete. `FINAL_RESULTS.md` is the current
> summary; where this record differs on the pooled tasks or on QMeL-FT, `FINAL_RESULTS.md` applies.

**Status: all computation for the paper is finished, including the post-hoc analyses of v1.5 (2026-12-17).** This document tells the whole project in
order:

- what was done, and why each decision was taken;
- what was checked to make sure it is correct;
- what was not done, and what that means for the paper.

The detailed reports follow it as appendices:

| Part | Content |
|---|---|
| **This record** | the story, the decision log, the verification, the limits, the open writing decisions |
| **Appendix A** | the research protocol (v1.5) with its dated amendments |
| **Appendices B–C** | data audits: CIC-IoT-2023 (E0) and ToN-IoT (E0) |
| **Appendices D–J** | experiment reports: E1, E2, E4, E5 (CIC); E3, E6/E7 (ToN); the new-vs-repeated-rows diagnostic |
| **Appendix K** | post-hoc analyses (v1.5): within-task geometry, task-level statistics, objective × readout interactions, E12 on ToN, low false-alarm verification |
| **Appendix L** | the code repository guide with every command, in order |
| **Appendix M** | Lesson 1: states, fidelity and QMeL in plain words |

The paper draft (`docs/paper/draft_CIC.md`) is a separate document. It covers CIC-IoT-2023 only, and ToN-IoT is not yet
written into it (Section 10).

---

## 1. The question and the ground rules

**Question.** Does learning *where* network records are placed in a quantum state space improve intrusion detection?
And how does the answer depend on two things:

- the **objective** that learns the placement: quantum metric learning (QMeL), end-to-end classification or joint
  training;
- the **readout** that turns it into a decision: a fidelity classifier, a QSVM or a variational quantum classifier
  (VQC)?

**Target journal:** International Journal of Information Security (IJIS).

**Ground rules**, set at the start and kept throughout:

- **Decided before tested.** Every design choice, success criterion and comparison is fixed in the protocol before the
  experiment that tests it. Every later change is an amendment with a date, a reason and its evidence (Appendix A,
  Section 0).
- **Fair comparisons.**
  - Quantum and classical models get the same rows and the same features.
  - Everything is tuned on validation rows only.
  - The "best quantum" and "best classical" models are chosen on validation, never on test.
- **Reproducible.**
  - Every split is defined by the content of a record, not by a random seed or a file order.
  - Every run is resumable and deterministic.
  - Every number in the reports comes from a script.
- **Honest wording.** No result is claimed beyond what the statistics support. Descriptive findings are labelled as such.
- **Related conference paper.** A related submission is under double-blind review. It is not cited in the manuscript
  while under review, and it is disclosed to the IJIS editor in the cover letter.
- **References.** No reference is cited unless verified. One reference in the draft (Q-FLAIR) is still marked "to
  verify".

---

## 2. Timeline

| Date | Step | Outcome |
|---|---|---|
| 2026-12-15 | Lesson 1 (background) | states, fidelity, Hilbert–Schmidt distance, QMeL costs explained (Appendix M) |
| 2026-12-15 | Protocol v0.1 → v1.0 | 4 research questions, 16 arms, 3 feature sets, budgets, statistics; frozen after a timing pilot |
| 2026-12-15 | New code base + checks | 11 maths tests; the Study 1 pilot reproduced 36/36 values exactly |
| 2026-12-15 | E0 CIC: cleaning, global preprocessing, screening | 19,852,712 clean rows; F1/F2/F3 = 33/31/28 features; floods = ceiling group |
| 2026-12-15 | E1: CIC main benchmark (90 jobs) | central conclusions P1–P7 |
| 2026-12-15 | v1.1: E2 arm set reduced, E13 deferred | E2: lab artefacts (4 runs) |
| 2026-12-15 | v1.2: E4/E5 arm set, QMeL mini-batches | E4 qubits 2–8; E5 sizes 25–800 |
| 2026-12-16 | Paper draft (CIC) + figures | draft with 3 figures (Section 10) |
| 2026-12-16 | ToN inventory, cleaning, verification | 22,339,021 rows → 6,764,245 clean records |
| 2026-12-16 | v1.3: ToN task rules | 8 binary + all attacks + 9-class; ransomware excluded |
| 2026-12-16 | v1.4: ceiling rule, ToN-4, analysis groups, diagnostics | frozen before any E3 result was seen |
| 2026-12-16 | E3: ToN main benchmark (100 jobs) | replication of the CIC conclusions |
| 2026-12-16 | E6/E7: ToN qubits and sizes | scale trends compared with CIC |
| 2026-12-16 | Diagnostics: representation overlap, new vs repeated rows | the classical lead holds on new rows |
| 2026-12-16 | v1.5: post-hoc analyses requested in a review; E12 on ToN | declared post-hoc before running |
| 2026-12-17 | Post-hoc results (Appendix K) | RQ3 within tasks; task-level statistics; interactions; equal budget; low FPR |

---

## 3. What is compared

Full definitions are in Appendix A, Section 5.

- **Encoding.** Data re-uploading with L = 2 layers, a trainable scale per feature and upload, and neighbour ZZ and RY
  gates: 26 parameters at 4 qubits. It starts close to a plain angle encoding. A scales-only variant removes the gates.
- **Objectives for the encoding:**
  - HS-QMeL (1 − ½·D_HS): makes classes tight and far apart;
  - normalised QMeL (the normalised overlap C/√(AB)): makes classes separate;
  - end-to-end training through the VQC loss;
  - joint (classification + normalised QMeL).
  - Kernel–target alignment was planned as a supplement (E11, not run; Section 7).
- **Readouts:**
  - **fidelity classifier:** mean fidelity to 200 stored states per class, nothing trained;
  - **QSVM:** quantum fidelity kernel + classical SVM, C tuned on validation;
  - **VQC:** 2 entangling layers, read from ⟨Z₀⟩ (binary) or from basis-state probabilities (multiclass).
- **The 16 arms** combine encoding × readout (central table: rows fixed / HS-QMeL / normalised QMeL / end-to-end;
  columns fidelity / QSVM / VQC), plus pre-training then fine-tuning (A10, A11), joint training (A15) and scales only
  (A16).
- **Classical models**, on the same rows and features: logistic regression, random forest, RBF-SVM (counterpart of the
  QSVM), RBF mean-similarity (counterpart of the fidelity classifier), and an MLP with the same number of parameters as
  the end-to-end VQC. RF on all features is a practical reference only.
- **Budgets:** every VQC is trained for 600 steps. QMeL adds 300 steps before the VQC, so the QMeL arms get more training,
  not less.
- **Statistics:**
  - paired Wilcoxon tests over task × seed, with Holm correction within each table;
  - 95% bootstrap intervals (tasks, then seeds within tasks);
  - 10 seeds for the main benchmarks; 5 for the sweeps, which are descriptive.

**Comparison labels used in all reports.** These follow the analysis code; the mapping to protocol Section 7 is given
there.

| Label | Comparison |
|---|---|
| P1 | trained vs fixed encoding for the VQC (A12 − A3) |
| P2 | QMeL then frozen VQC vs end-to-end (A6 − A12, A9 − A12) |
| P3 | each trained encoding vs the fixed one, for the fidelity classifier (A4, A7, A13 − A1) and the QSVM (A5, A8, A14 − A2) |
| P4 | pre-training + fine-tuning vs end-to-end (A10, A11 − A12) |
| P5 | joint vs end-to-end (A15 − A12) |
| P6 | scales only vs full encoding (A16 − A12) |
| P7 | best quantum vs matched MLP, and vs best classical (all chosen on validation) |

---

## 4. Data: what was done and why

### 4.1 CIC-IoT-2023 (main dataset; Appendix B)

| Step | What | Why |
|---|---|---|
| Cleaning | drop NaN/inf rows; keep each exact duplicate once; remove feature vectors that carry more than one label | 53% of the rows are copies, so a random split would put copies in both training and test; a vector with two labels cannot be learned |
| Split | test ⇔ content hash mod 5 = 0 | identical rows can never be on both sides; no seed, no file order |
| Result | 45,019,234 labelled rows → **19,852,712 clean rows**; 1,152,528 conflict rows | matches the earlier pipeline exactly |
| Feature sets | F1 all; **F2 without Number and Tot sum (primary)**; F3 also without Time_To_Live, HTTPS, IAT | Number and Tot sum encode the window size chosen per family (construction artefacts); TTL/HTTPS/IAT depend on the lab environment (tested by ablation, not removed by rule) |
| Global preprocessing | decided once per feature set on 50,000 training rows per family (equal shares, all validation rows excluded): constant columns, Spearman \|ρ\| ≥ 0.999 redundancy (7 pairs), log1p where it lowers skewness | every task gets the same candidate features, so differences between tasks cannot come from different preprocessing |
| Per task | mRMR feature ranking on a **separate selection pool** | feature selection never sees training, validation or test rows |
| Per training subset | angle scaling from the training rows' 1st/99th percentiles | the scaling uses only the rows a model is trained on |
| Slices per class | validation 500 / selection 5,000 / calibration 10,000 (benign, binary) / candidates ≤ 20,000; test 1,000 / large benign test 50,000 | disjoint by construction; calibration and large benign sets allow honest low false-alarm metrics |
| Screening | single-feature stump (depth-1 tree) per feature: fit on candidates, macro-F1 on validation | finds features that separate a task alone |
| Ceiling group | DDoS, DoS, Mirai: one feature alone reaches 0.95–0.99 | they cannot show differences between models; reported separately |

### 4.2 ToN-IoT (independent replication; Appendix C)

**Replication, not transfer.** The same methods are trained and tested within ToN-IoT; no model trained on CIC is
tested on ToN. Transfer is impossible here: the two datasets have different features and different labels.

| Step | What | Why (evidence) |
|---|---|---|
| Files | the full processed network dataset, 23 files, 22,339,021 rows | protocol 4.2: full data, not the train/test subset |
| Inventory first | a read-only script measured every column, the missing markers, the label consistency, the time ranges, and duplicates under three definitions | decisions from evidence, not assumptions |
| `uid` column | found only in file 6 (Zeek's connection id); dropped everywhere | an identifier; it would make every row look unique |
| Time | each attack type was recorded in its own time window; normal traffic covers the whole month | the timestamp identifies the attack, so it is never an input; stated as a limitation |
| Inputs | 33: 10 numeric quantities + 23 categorical fields (including DNS/HTTP codes; "-" = "not applicable" as its own category) | codes name categories, not amounts; no value is imputed |
| Not inputs | IPs, ports, timestamp, `uid`; free text (DNS query, URI, user agent, SSL subject/issuer, `http_referrer`) | identifiers and lab-specific text (the user agent "Hydra" names the attack tool; the SSL subject names the lab's target server) |
| Cleaning | as CIC, on the 33 inputs | protocol: same cleaning |
| Result | **6,764,245 clean records** (30% of rows); 869 rows with an IP address in `src_bytes` (malformed) dropped | half of all rows were records that also appear with another type: a rejected or empty connection looks the same whatever its intent |
| Verification | column roles; second independent hash (0 collisions); canonicalisation (no merges); pools re-hashed (100%) | proves duplicate detection used exactly the 33 inputs |
| Per-label report | within-label duplicates and cross-label conflicts separately for each of the 10 labels | requested for transparency; e.g. backdoor shares 11,644 of 12,901 records with scanning |
| Ransomware | excluded from the predictive benchmark (91 clean records, 73 for training < 200 needed); statistics kept | not enough data for any task |
| Tasks | 8 binary (vs normal), all attacks vs normal (equal target shares; backdoor and MITM fall short, corrected in E14), 9-class | protocol tasks without ransomware |
| Rare classes | backdoor and MITM tasks (and the 9-class task): validation 100 / selection 300 per class; candidates 506 and 390; test = all held-out rows (238, 204) | keeps validation and selection balanced; no oversampling (the runner stops if a class has too few rows) |
| Preprocessing | same three levels; categorical inputs one-hot encoded (fitted on the global training sample, no grouping of categories): 158 columns → 144 eligible | the same global rule as CIC |
| Screening and ceiling | the same rule as CIC with class-balanced stumps: **no ToN task reaches 0.90**; DDoS 0.897764 is near the threshold | frozen before E3 (Section 5.1) |
| ToN-4 (sweeps) | DDoS, XSS, Password (binary tasks with the most clean records) + 9-class | protocol rule |

---

## 5. Decision log (amendments in order)

Every decision was taken before the results it affects were seen. The exact wording is in Appendix A, Section 0.

| Version | Decision | Reason |
|---|---|---|
| v1.0 | freeze the protocol after the timing pilot; record validation macro-F1 for every model | best models must be chosen on validation |
| v1.1 | E2 uses 8 arms that carry E1's conclusions; E13 (20 fresh seeds) deferred | workload; E1's comparisons were already consistent over 60 pairs; ToN is the stronger independent check |
| v1.2 | E4/E5 use the E2 arm set; QMeL uses 200 rows per class per step above 200 rows | workload; memory of full-batch QMeL at 8 classes × 800 rows |
| v1.3 | ToN inputs, cleaning, tasks, rare-class slices, no oversampling, 9-class curve stops at 200 rows | ToN inventory and cleaning evidence |
| v1.4 | ceiling rule for both datasets: best single-feature stump ≥ 0.90 on validation, unrounded, **class-balanced weights**; ToN has no ceiling group; DDoS near threshold → sensitivity analysis without it; ToN-4 = DDoS, XSS, Password, Types9; binary and multiclass analysed separately on ToN; overlap and new-vs-repeated diagnostics | one rule for both datasets; balanced weights because an imbalanced stump measured the imbalance (MITM 0.333) instead of separability |
| v1.4 (editorial) | mapping of comparison labels between protocol Section 7 and the analysis | documentation only |
| v1.5 (post-hoc) | within-task geometry; task-level statistics next to the registered seed level; objective × readout interactions; CIC binary-only tables; low-FPR verification from saved scores; E12 on ToN (A12 for 900 steps) | a review of the results: pooled correlations confounded by task difficulty; task × seed pairs not independent; the ToN fine-tuning gain could be extra training |

### 5.1 Why the ceiling rule is defined as it is

- **CIC.** The flood tasks were set apart because one feature alone separates them.
- **ToN.** The same rule was written down before any ToN result existed: best stump ≥ 0.90 on validation, compared
  unrounded.
- **The imbalance problem.** The first check gave MITM 0.3333, which is "predict normal everywhere". The cause was 390
  MITM against 20,000 normal candidates.
- **The fix.** The stump was refitted with balanced class weights, before E3 was analysed.
  - Balanced tasks give identical scores, to the last digit.
  - CIC keeps its ceiling group: Mirai 0.993, DoS 0.966, DDoS 0.950.
  - ToN has none: highest DDoS 0.897764; MITM rises to 0.775.

---

## 6. Experiments run

| Exp. | Dataset | What | Jobs | Report |
|---|---|---|---|---|
| Pilot check | CIC (Study 1 file) | reproduce 36 per-seed values | 9 | Appendix A §0 |
| Timing pilot | CIC | 4 settings, 1 seed | 4 | Appendix A §0 |
| E1 | CIC | main: 9 tasks × 10 seeds, 4 qubits, 200 rows, 16 arms + 6 classical | 90 | D |
| E2 / E2m | CIC | F1, F3, construction masked, environment masked | 4 runs | E |
| E4 | CIC | 2, 6, 8 qubits (4 from E1), CIC-6, 5 seeds | 90 | F |
| E5 | CIC | 25–800 rows (200 from E1), CIC-6, 5 seeds | 150 | G |
| E3 | ToN | main: 10 tasks × 10 seeds | 100 | H |
| E6 | ToN | 2, 6, 8 qubits, ToN-4, 5 seeds | 60 | I |
| E7 | ToN | 25–800 rows (9-class 25–100), ToN-4, 5 seeds | 90 | I |
| Diagnostics | both | representation overlap; new vs repeated rows | no training | H, J |
| E12 (post-hoc) | ToN | A12 for 900 steps on all E3 tasks and seeds | 100 | K |
| Post-hoc analyses | both | within-task geometry, task level, interactions, low FPR | no training | K |

---

## 7. What was not run, and what it means

| Planned | Status | Consequence for the paper |
|---|---|---|
| **E11 — kernel–target alignment (KTA) as an objective** | not run | RQ2 lists KTA. Without E11 the paper either drops KTA from RQ2 (keeping only the exact theoretical relation KTA = m·D_HS/(2‖K‖_F) in the background) or states it as future work. KTA is still *measured* as geometry for every representation. |
| **E12 — 900-step budget control for end-to-end** | run on ToN as a post-hoc extension (v1.5); not on CIC | On CIC the QMeL arms lose despite their larger budget, so the control is not needed there. On ToN, normalised pre-training + fine-tuning keeps +0.011 (8/9 tasks) over A12 at 900 steps, about 60% of the registered +0.018 (Appendix K). |
| **E13 — 20 fresh seeds** | deferred (v1.1) | ToN serves as the independent check. All main comparisons replicate there or are reported as dataset-dependent. |
| **E8 — 34-class CIC** | not run (optional) | Appendix task only; task files exist; future work. |
| **Within-task geometry analysis** | done (v1.5, post-hoc) | RQ3 is answered within tasks (Appendix K, Section 1). |
| **Split CIC table** (binary and multiclass separately, as for ToN) | done (v1.5) | Same directions as the pooled table (Appendix K, Section 2). |

---

## 8. Results in brief

### RQ1 and RQ2: representation learning, objectives and readouts

Median paired difference in test macro-F1 (wins/pairs). CIC: 6 comparison tasks, 60 pairs. ToN: 9 binary tasks, 90
pairs.

| | CIC | ToN (binary) | Holds on both? |
|---|---|---|---|
| P1 trained vs fixed encoding, VQC | +0.041 (58/60) | +0.054 (88/90) | **yes** |
| P2 HS-QMeL frozen vs end-to-end | −0.023 (8/60) | −0.021 (19/90) | **yes** |
| P2 normalised QMeL frozen vs end-to-end | −0.040 (5/60) | −0.013 (29/90) | **yes** |
| P3 normalised QMeL vs fixed, fidelity | +0.013 (48/60) | +0.080 (88/90) | **yes** |
| P3 HS-QMeL vs fixed, fidelity | −0.002 n.s. | +0.018 (63/90) | no (ToN only) |
| P3 HS-QMeL vs fixed, QSVM | −0.027 (5/60) | −0.016 (20/90) | **yes** |
| P3 normalised QMeL vs fixed, QSVM | −0.011 (7/60) | +0.019 (81/90) | **reversed** |
| P6 scales only vs full encoding | −0.022 (8/60) | −0.016 (21/90) | **yes** |
| P7 best quantum vs matched MLP | +0.020, CI incl. 0 | −0.004, CI incl. 0 | **no reliable difference** |
| P7 best quantum vs best classical | −0.023 (8/60) | −0.022 (13/90) | **yes: classical ahead** |

- **The readout matters most.** The QSVM is the best readout for every encoding on both datasets.
- **The objective must match the readout.** Normalised QMeL helps the fidelity classifier (its natural readout).
  End-to-end training is best for the VQC.
- **The QSVM's preferred encoding depends on the dataset**, which supports the central statement.
- **ToN multiclass (Types9, 10 pairs):**
  - QMeL strongly helps the QSVM (+0.178, 10/10) and the fidelity classifier (+0.121, 10/10).
  - Best quantum 0.845 vs RF 0.883.
  - The parameter-matched MLP fails on 9 classes (0.49), so the comparison with it is not meaningful there.

### RQ4: robustness

- **Lab artefacts (E2, CIC).** Removing the construction features matters only for the 8-class task.
  - Without TTL/HTTPS/IAT, every model loses 0.02–0.04.
  - P2, P3 (fidelity) and "classical ahead" survive.
  - The quantum lead over the matched MLP disappears when those features are masked.
- **Qubits (E4, E6).**
  - P1 holds from 4 qubits on CIC and at every count on ToN.
  - QMeL-then-frozen falls further behind as qubits grow, on both datasets (CIC to −0.098; ToN 9-class to −0.167).
  - No sign of kernel concentration up to 8 qubits.
- **Training size (E5, E7).**
  - Fidelity and VQC readouts level off at 25–50 rows; the QSVM and classical models keep improving.
  - The quantum–classical gap is smallest at 25 rows and grows with data, on both datasets.
  - On the easy ToN binary tasks, QMeL-then-frozen catches up with end-to-end from 100 rows on.
- **Low false-alarm rates.**
  - The normalised-QMeL fidelity classifier (A7) is the best quantum model at strict operating points on both datasets
    (e.g. ToN backdoor at 0.1% false alarms: 0.82 vs RF 0.48).
  - This is descriptive.

### RQ3: geometry

- **Normalised QMeL separates the classes most; HS-QMeL mainly tightens them.**
- **Across tasks**, separation (D_HS, trace distance, KTA) correlates with performance (ToN binary ρ ≈ 0.6–0.95), but
  pooling over tasks inflates this.
- **Within tasks** (post-hoc, Appendix K):
  - For the fidelity classifier, a larger trace distance and a lower normalised overlap than the fixed encoding go with
    a larger F1 gain in every task: CIC 5/5, ρ +0.39 / −0.34; ToN 9/9, +0.69 / −0.66.
  - D_HS and purity do not predict gains within tasks. D_HS rewards purity, and tighter classes lower F1 for the
    fidelity classifier and the QSVM.
  - For the QSVM, separation helps on ToN (9/9) and not on CIC.
  - For the VQC, encoding geometry does not explain gains.

### Diagnostics

- **Overlap.** After reducing to 4 features, 26–65% of ToN test rows (8 of 10 tasks) repeat a training vector exactly;
  6–14% on CIC. The cleaning guaranteed that no record is shared.
- **New vs repeated rows.**
  - On genuinely new test rows the best classical model is still ahead: median −0.017 (CIC), −0.018 (ToN).
  - On repeated rows the gap is larger, because RF recognises exact repeats (≈1.00) and smooth quantum readouts do not.
  - On new rows the quantum models match or beat the parameter-matched MLP (CIC +0.017, 38/50).

### Post-hoc: statistics, interactions, budget, low FPR (Appendix K)

- **Task level.** Every task (or all but one) agrees, and the task-level interval excludes 0 on both datasets, for: P1,
  P2 (HS), P3 normalised QMeL for fidelity, P3 HS-QMeL for the QSVM, P6, and the classical lead. Normalised QMeL frozen
  vs end-to-end is task-dependent on ToN (5/9). There is no difference from the matched MLP (4/5, 4/9). With 5 tasks
  no task-level p can fall below 0.0625, so agreement and intervals are reported.
- **Objective × readout interaction.** Metric learning helps the fidelity classifier more than the QSVM (CIC 5/5,
  ToN 9/9). End-to-end training helps the VQC more than the kernel readouts (5/5, 9/9). Three ToN contrasts survive
  Holm at the task level.
- **Equal budget (E12, ToN).** Normalised pre-training + fine-tuning keeps +0.011 (8/9 tasks) over end-to-end at 900
  steps; HS pre-training keeps nothing. On Types9 both keep about +0.03.
- **Low false-alarm rates.**
  - A7 is the best quantum detector at strict operating points.
  - It beats all classical models at 0.1% FPR on CIC all attacks, including on unseen attacks (0.179 vs RF 0.091),
    and on ToN backdoor.
  - Elsewhere its classical prototype counterpart (RBF mean-similarity) matches it.
  - RF leads from 0.5% FPR on.
  - On ToN, strict-FPR detection is mostly of repeated attack vectors.

**Overall answer.** Learning the quantum representation helps when the objective suits the readout. Whether it helps
the QSVM depends on the traffic. No quantum model beats a random forest on the same features, on either dataset, even
on new inputs. The quantum models are competitive with small classical models and in the smallest-data settings.

---

## 9. Verification: how we know the runs are correct

| Check | Result |
|---|---|
| Maths tests (fidelity invariance under a unitary readout, yᵀKy = m²·D_HS, parameter counts, …) | 11/11 pass |
| Reproduction of the Study 1 pilot by the new code (36 per-seed values) | 36/36 exact; re-checked after the QMeL mini-batch change |
| CIC cleaning counts against the earlier pipeline | 19,852,712 clean rows and 1,152,528 conflicts: exact |
| CIC global preprocessing against the earlier pipeline | 33 features and the same 7 redundant pairs |
| Determinism (E2) | Spoofing selects the same 4 features in F1 and F2; every model gives identical results in both runs |
| ToN duplicate detection | 0 collisions (independent second hash); 0 canonicalisation merges; pools re-hashed 100%; no record in two pools or both splits |
| ToN task files | 0 test rows identical to a training candidate in the 144 eligible columns |
| No oversampling | runner stops if a class has fewer candidates than requested; tested |
| Analysis scripts | the new options (ceiling file, split groups) reproduce the old CIC tables byte for byte in default mode |
| Saved predictions vs reported metrics | macro-F1 rebuilt from the saved test scores equals `metrics.csv` exactly (difference 0.0) on E1 and E3 |
| Class-balanced stumps | identical to the stored values on every balanced task |
| Post-hoc scripts (v1.5) | the seed-level columns of `task_level.py` reproduce the registered `summarise.py` tables exactly; the fast task bootstrap of `geometry_within.py` equals the direct slope; the low-FPR bootstrap intervals cover the truth 91–95% in a simulation at the real sizes; the A12x900 arm runs alone and merges with E3 |
| Synthetic end-to-end tests | inventory, cleaning, verification, task building, runner, overlap and new-vs-repeated scripts tested on synthetic data with known answers before use |

**What these checks cannot guarantee:**

- **Interruptions.** Some runs were interrupted by laptop suspension (E1: 8 jobs; E5: some jobs). The runner resumes
  finished jobs, and the results are unaffected, but their timings are inflated and excluded from cost estimates.
- **Absolute performance.** All quantum models run in exact simulation, without noise or hardware.
- **Figures.** The draft's preview figures were drawn from the reported tables. Regenerate them from the result files
  with `analysis/figures.py` before submission.

---

## 10. Limitations to state in the paper

1. Exact simulation, 2–8 qubits; no noise or hardware.
2. Seeds share test rows, so seed variation does not measure uncertainty about unseen networks. The ToN replication is
   the independent check.
3. **CIC:** results depend partly on environment-sensitive features (E2). The floods are a ceiling group.
4. **ToN:**
   - each attack was recorded in its own time window;
   - the binary sweep tasks are nearly saturated (0.97–0.99);
   - the multiclass analysis has one task and 10 pairs;
   - ransomware is excluded.
5. Repeated feature vectors after selecting 4 features, especially on ToN. The gap is reported on new rows as well.
6. The MLP is approximately parameter-matched to the end-to-end quantum model (51 parameters at 4 qubits, binary):
   49 parameters with 8 hidden units (binary), 47 (8 classes) and 51 (9 classes), both with 3 hidden units. It fails
   on 9 classes, where P7 against it is not meaningful. **[corrected v1.6:** earlier text said 26 parameters, which is
   the encoding alone**]**.
7. KTA as a training objective was not run (E11). The budget control is post-hoc (ToN in v1.5, CIC in v1.7).
   No temporal test was run (E16).
8. The v1.5 analyses are post-hoc. The registered results are reported first and unchanged.
9. With 5 (CIC) or 9 (ToN) binary tasks, task-level tests have little power; across-task agreement and intervals are
   reported instead.
10. The low-FPR verification uses half of the large benign set for calibration, because the original calibration
    scores were not saved.

## 11. Open writing decisions (no computation needed unless chosen)

1. **KTA in RQ2 (recommended):** E11 was not run, so remove KTA as a training objective from RQ2. Keep the exact relation
   yᵀKy = m²·D_HS and the KTA geometry measurements (protocol v1.5).
2. **Which post-hoc results go in the main text and which in the supplement:** suggested main text = within-task
   geometry, interaction table, task-level agreement column; supplement = full task-level tables, low-FPR details.
3. **The paper draft:**
   - add the ToN method, the replication table, the sweeps, the diagnostics and figures for both datasets;
   - update the abstract, discussion and limitations;
   - verify the Q-FLAIR reference;
   - write the related-work section.
4. **The cover letter** discloses the related conference submission.
