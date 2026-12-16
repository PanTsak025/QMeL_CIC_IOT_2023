---
title: "Research protocol v1.0 (frozen for E1, 2026-12-15): Learning Quantum Representations for Network Intrusion Detection"
subtitle: "Target: International Journal of Information Security (IJIS). Status: FROZEN after the timing pilot; any later change is recorded in Section 0 with its date and reason."
---

# 0. Amendments after E2 (v1.2, 2026-12-15)

Recorded before E4/E5 were run.

- **E4 (qubits) and E5 (training sizes) use the E2 arm set** (A1, A2, A3, A7, A8, A9, A12, A14 + all classical models) instead of the sweep set, for the same reasons as E2 (v1.1). 5 seeds (0–4).
- **The anchor point (4 qubits, 200 rows) is E1** restricted to seeds 0–4; it is not run again.
- **QMeL mini-batches above 200 rows per class:** for 400 and 800 rows per class, each QMeL step uses 200 random rows per class (same 300 steps). Reason: full-batch QMeL on 8 classes × 800 rows compares 6,400 states with each other at every step (several GB). Up to 200 rows per class it stays full batch, as in E1; the pilot reproduction is unchanged.
- **Curves** average each model over the tasks it has at every point (the VQC readout cannot do 8 classes with 2 qubits, so its 2-qubit point excludes the 8-class task).

# 0a. Amendments after E1 (v1.1, 2026-12-15)

Recorded after E1 and before E2 was run. Neither changes how E1 is analysed.

- **E13 (20-seed confirmation) deferred.** Reason: in E1 the comparisons it would re-test are already consistent across 60 task-seed pairs, with 95% bootstrap intervals excluding zero after Holm correction (e.g. P1 58/60, P2 52/60 and 55/60). Fresh seeds on the same test sets add little; the ToN-IoT replication (E3) is the stronger independent check. E13 can still be run unchanged if needed.
- **E2 arm set reduced** from the sweep set to the arms that carry E1's conclusions: A1, A2, A3 (fixed encoding, three readouts), A7, A8, A9 (normalised QMeL, three readouts), A12, A14 (end-to-end, VQC and QSVM), plus all classical models. A15 and A16 are dropped: in E1 A15 showed no effect (P5) and A16 answers a different question (P6). The HS-QMeL arms are dropped because the normalised cost is the QMeL variant with an effect in E1. Reason: workload; 4 trainings per job instead of 6.
- **E2 masking defined as two runs:** F1 with `Number` and `Tot sum` masked (5 seeds, compared with F1), and F2 with `Time_To_Live`, `HTTPS` and `IAT` masked (5 seeds, compared with E1). Masked columns are replaced by their training median, in the same feature positions.

# 0b. Changes in v1.0 (2026-12-15)

- **Frozen after the timing pilot.** No design change. Validation macro-F1 is now recorded for every model, so the best quantum arm and the best classical model (P7) are chosen on validation only. The deprecated `probability` argument of the RBF-SVM was removed (no effect on results).
- **Measured timings** replace the hypothetical table in Section 8 (single worker, one job = all 20 arms + 6 classical models): Spoofing 4 qubits / 200 rows 179 s; Spoofing 8 qubits / 800 rows 1,933 s; 8-class 4 qubits / 200 rows 274 s; 34-class 6 qubits / 200 rows 2,128 s; the λ selection of A15 adds 84–377 s once per configuration.
- **E1 estimate:** 90 jobs at about 140 s (binary) and 220 s (8-class) = about 3.7 h of compute, about 1 h with 8 workers.

# 0c. Changes in v0.5

- **E0 (CIC) done:** cleaning counts, global preprocessing and screening are recorded in `docs/E0_data_audit.md`. Consequences: the flood tasks stay a ceiling group; no environment-sensitive feature is removed by rule; C-M34 needs smaller slices.

- **Preprocessing split into three levels** (Section 4.4): **global** (cleaning, constant and redundant columns, log1p; identical for every task, as in the earlier conference pipeline), **per task** (mRMR ranking on the selection pool), **per training subset** (angle scaling). v0.4 decided the column cleaning per task.

# 0d. Changes in v0.4 (alignment with the implementation)

- **Construction-dependent features:** `Number` and `Tot sum` only. The 39-feature release has no `Weight` column.
- **$\lambda$ for A15:** chosen per configuration (task, qubits, training size) on seed 0; ties go to the smallest $\lambda$ (closest to plain end-to-end training).
- **QSVM:** scikit-learn `SVC` on the precomputed kernel (one-vs-one training; one-vs-rest decision scores for multiclass).
- **A13/A14** reuse A12's encoding, so they are skipped wherever A12 cannot run (multiclass with too few qubits).
- **Slice sizes per class** (Section 4.4) fixed as implemented.
- **Reproduction check passed:** the new code reproduces 36/36 per-seed values of the Study 1 sweep (Spoofing, 2 qubits, 10 rows, seeds 0–8: fixed VQC, QMeL + frozen VQC, end-to-end, QMeL + fidelity).

# 0e. Changes from v0.2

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
