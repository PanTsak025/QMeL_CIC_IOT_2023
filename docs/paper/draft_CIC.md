---
title: "Learning Quantum Representations for Network Intrusion Detection: Metric Learning, Kernel Methods and Variational Classification"
subtitle: "Draft, CIC-IoT-2023 part (2026-12-16). Sections marked [ToN] are completed after the ToN-IoT replication."
---

# Abstract

*[Draft; finalised after the ToN-IoT replication.]* Trainable quantum feature maps have been proposed as a way to adapt
the representation of data inside a quantum classifier, and quantum metric learning (QMeL) trains such a map so that
the classes become distinguishable as quantum states. We study whether learning the representation improves network
intrusion detection, and how the answer depends on the training objective and on the readout that turns the
representation into a decision. On a deduplicated, leakage-controlled version of CIC-IoT-2023 we compare 16 quantum
configurations (fixed, metric-learned and end-to-end trained encodings, each read out by a fidelity classifier, a
quantum-kernel SVM or a variational circuit) with classical counterparts on identical rows and features, over 9 tasks,
2–8 qubits and 25–800 training rows per class. Training the encoding improves a variational classifier (+0.04 macro-F1,
58/60 paired runs), but QMeL is not the way to do it: a QMeL-trained, frozen encoding loses to end-to-end training, and
increasingly so with more qubits. QMeL does improve the fidelity classifier it was designed for, at every scale and
without lab-specific features, while it degrades the quantum-kernel SVM. The readout matters more than the encoding: the
quantum-kernel SVM is the strongest quantum model and behaves like a classical RBF-SVM. A random forest on the same
features remains ahead, and the gap grows with data. *[ToN-IoT results.]*

# 1 Introduction

Quantum machine learning (QML) has been proposed repeatedly for network intrusion detection (NIDS) [1]–[4], [13]–[15].
Most of these studies use a *fixed* quantum encoding (feature map) and train only the classifier that follows it.
Yet the encoding decides how network records are arranged in the quantum state space, and a trained circuit applied
after a fixed encoding cannot change how similar two encoded records are (Section 2.2). Whether learning the
encoding helps intrusion detection is therefore a natural question.

Quantum metric learning (QMeL) [5] answers part of it: it trains the encoding so that the average quantum states of
the classes are far apart, and pairs it with a fidelity classifier that needs no further training. Related work
studies structure-preserving encodings [6] and efficient construction of feature maps [7, *to verify*], and trained
quantum kernels optimise a closely related alignment objective [10], [11]. For intrusion detection, it is not known
(i) whether a learned representation improves detection over a fixed one and over classical models on equal terms,
(ii) whether QMeL is a better way to learn it than training on the detection task itself, and (iii) how the answer
depends on the readout.

Evaluation choices matter as much as the model in security machine learning [16], [17]. CIC-IoT-2023 [12], the dataset
of this study, contains more than half duplicate records, records with conflicting labels, and features that reflect
how the dataset was built. We therefore audit and clean the data, compare every quantum model with classical models on
identical rows, features and tuning budgets, and test the main findings for their dependence on lab-specific features,
on the number of qubits and on the amount of training data.

**Research questions.**

- **RQ1 — Representation learning.** To what extent do trainable quantum feature maps improve intrusion detection compared
  with fixed quantum encodings and competitive classical models?
- **RQ2 — Objectives and readouts.** How do metric learning, end-to-end optimisation and joint training affect
  fidelity-based, kernel-based and variational classifiers?
- **RQ3 — Geometry.** To what extent do purity, class overlap and distinguishability of the learned states explain
  detection performance?
- **RQ4 — Security robustness and scale.** How consistent are the effects across attack families, lab-specific
  features, qubit counts, training sizes, false-alarm constraints and datasets?

**Contributions** *[final list after ToN]*.

1. A controlled comparison of 16 quantum configurations that separates *what trains the encoding* (nothing, QMeL with
   two costs, classification, both) from *what reads it out* (fidelity classifier, quantum-kernel SVM, variational
   circuit), against classical counterparts on identical inputs.
2. Evidence that the benefit of a learned quantum representation depends on the pair (objective, readout): QMeL helps
   the fidelity classifier, harms the quantum-kernel SVM and is dominated by end-to-end training for a variational
   circuit.
3. A sensitivity analysis to lab artefacts, qubits and training size, and detection results at 1% and 0.1% false-alarm
   rates.
4. The exact relation between the QMeL cost and kernel–target alignment, and an open, deterministic pipeline.

# 2 Background

## 2.1 Encoding and fidelity

A network record $x \in \mathbb{R}^n$ is mapped to angles $a \in [0, \pi]^n$ and encoded into $n$ qubits,
$|\psi(x)\rangle = U(x)|0\rangle^{\otimes n}$. For one qubit with $R_X$ encoding,

$$R_X(a)|0\rangle = \cos\tfrac{a}{2}\,|0\rangle - i \sin\tfrac{a}{2}\,|1\rangle .$$

The similarity of two records inside the quantum computer is the **fidelity**

$$F(x, x') = |\langle\psi(x)|\psi(x')\rangle|^2 ,$$

which equals $\prod_i \cos^2\!\big((a_i - a'_i)/2\big)$ for a product of single-qubit rotations. It is also the
**quantum fidelity kernel** $K(x, x')$ used by quantum-kernel methods [8], [9].

## 2.2 Why the encoding matters

A variational quantum classifier (VQC) applies a trained circuit $V_\theta$ after the encoding and measures an observable:
$f_\theta(x) = \langle\psi(x)|V_\theta^\dagger Z_0 V_\theta|\psi(x)\rangle + b$. Because $V_\theta$ is unitary,

$$|\langle\psi(x)|V_\theta^\dagger V_\theta|\psi(x')\rangle|^2 = F(x, x') ,$$

so the trained part can change *how the states are measured* but never *how similar they are*. If the encoding places
an attack and a benign record close together, no readout can separate them reliably. This motivates training the
encoding itself, $|\psi_\eta(x)\rangle = U_\eta(x)|0\rangle^{\otimes n}$. Interleaving data uploads with trainable
gates (data re-uploading [18]) lets the trained parameters change pairwise fidelities.

## 2.3 Quantum metric learning

For classes $A$ (attack, $m$ records) and $B$ (benign, $n_B$ records) the average states are

$$\rho = \frac{1}{m}\sum_{a \in A}|\psi(a)\rangle\langle\psi(a)| ,\qquad \sigma = \frac{1}{n_B}\sum_{b \in B}|\psi(b)\rangle\langle\psi(b)| .$$

Three quantities describe them and are averages of fidelities: the purities $\mathrm{Tr}\rho^2$ and $\mathrm{Tr}\sigma^2$
(how tight each class is) and the overlap $\mathrm{Tr}\rho\sigma$ (how much the classes overlap). The Hilbert–Schmidt
distance is

$$D_{\mathrm{HS}} = \mathrm{Tr}\big[(\rho - \sigma)^2\big] = \mathrm{Tr}\rho^2 + \mathrm{Tr}\sigma^2 - 2\,\mathrm{Tr}\rho\sigma .$$

QMeL [5] trains $\eta$ to minimise $C_{\mathrm{HS}} = 1 - \tfrac12 D_{\mathrm{HS}}$. Because $D_{\mathrm{HS}}$ grows when
the classes become tighter even if they do not move apart, we also use the **normalised** cost

$$C_{\mathrm{norm}} = \frac{\mathrm{Tr}\rho\sigma}{\sqrt{\mathrm{Tr}\rho^2\,\mathrm{Tr}\sigma^2}} ,$$

the cosine of the angle between $\rho$ and $\sigma$, which only rewards separation.

**Relation to kernel–target alignment.** With balanced classes ($m$ per class, labels $y = \pm 1$, $N = 2m$) and the
fidelity kernel $K$,

$$y^\top K y = m^2 D_{\mathrm{HS}} ,\qquad \mathrm{KTA} = \frac{y^\top K y}{N\,\lVert K\rVert_F} = \frac{m\,D_{\mathrm{HS}}}{2\,\lVert K\rVert_F} .$$

The HS cost therefore maximises the *unnormalised* alignment used to train quantum kernels [10], [11], while the
normalised kernel–target alignment and $C_{\mathrm{norm}}$ are different quantities.

## 2.4 Readouts

| Readout | Decision | Trained parameters |
|---|---|---|
| Fidelity classifier [5] | $f(x) = \langle\psi(x)\vert(\rho - \sigma)\vert\psi(x)\rangle$: mean fidelity to the attacks minus mean fidelity to the benign records | none |
| Quantum-kernel SVM (QSVM) | $f(x) = \sum_i \alpha_i y_i K(x_i, x) + b$, fidelity kernel, classical SVM solver | SVM coefficients |
| VQC | trained circuit $V_\theta$ and measurement | circuit and bias |

# 3 Related work

*[To complete.]*

- **QML for intrusion detection.** Variational classifiers, quantum kernels and hybrid models have been evaluated on
  NSL-KDD, CICIDS2017, UNSW-NB15, ToN-IoT and CIC-IoT-2023 [1]–[4], [13]–[15]. These studies use fixed encodings or
  trained classifiers on fixed encodings; controlled comparisons find tuned classical models competitive [13], [19].
- **Trainable quantum embeddings and kernels.** QMeL [5]; kernel–target alignment for quantum embedding kernels [10],
  [11]; structure-preserving encodings [6]; feature-map construction [7, *to verify*]; data re-uploading [18] and its
  Fourier view [20].
- **Evaluation in security ML.** Pitfalls such as spurious correlations and inappropriate baselines [16], the gap between
  closed-world results and deployment [17], and the base-rate effect on alarm precision [21].

# 4 Method

## 4.1 Data and cleaning

We use the merged CSV release of CIC-IoT-2023 [12]: 63 files, 39 numeric features, 34 labels grouped into 8 families
(Benign, DDoS, DoS, Mirai, Recon, Spoofing, BruteForce, Web).

| Step | Result |
|---|---|
| Rows in the files / with a label | 45,019,243 / 45,019,234 |
| Rows with NaN or infinite features (removed) | 1,000 (991 of the labelled rows) |
| Exact duplicate rows (each kept once) | 24,013,003 removed (53.3%) |
| Feature vectors carrying more than one label (removed) | 1,152,528 rows |
| **Clean rows** | **19,852,712** |
| Split | by a 64-bit content hash: test if hash mod 5 = 0 (19.9–20.1% per family) |

Identical vectors can never be on both sides of the split. Under a naive random 80/20 split, at least 42.7% of test
records would have an exact copy in training. Most label conflicts are flood records labelled both DDoS and DoS (e.g.
168,771 TCP-flood vectors).

## 4.2 Global preprocessing and feature sets

Decisions that depend on the data are taken **once per feature set** on the training split and are identical for every
task: negative inter-arrival times set to 0; constant features removed; Spearman $|\rho| \ge 0.999$ duplicates removed
(7 pairs, 6 features: `fin_count`, `rst_count`, `IPv`, `LLC`, `Tot size`, `Variance`); `log1p` applied where it lowers
the absolute skewness. They use the first 50,000 training rows of every family in content order (equal shares, so the
flood families do not dominate; 325,387 rows), excluding every validation row of every task.

| Feature set | Excluded | Eligible features | Role |
|---|---|---|---|
| F1 | — | 33 | sensitivity |
| **F2** | `Number` (packets per record, i.e. the window size the authors chose per family) and `Tot sum` (sum over that window) | **31** | **primary** |
| F3 | F2 and the environment-sensitive `Time_To_Live`, `HTTPS`, `IAT` | 28 | sensitivity |

A single-feature decision stump per feature and task (fit on training candidates, macro-F1 on validation) screens for
shortcuts (threshold 0.90). On the non-flood tasks no feature reaches it in any feature set (maximum: `HTTPS`, 0.79). The
flood tasks remain nearly separable by one feature even without `Number` (e.g. `HTTPS` 0.95–0.97, `Header_Length` up to
0.993), so DDoS, DoS and Mirai vs Benign form a **ceiling group**: they are reported but excluded from comparisons.

## 4.3 Tasks, splits and feature selection

- **Tasks.** 7 binary tasks (each family vs Benign), all attacks vs Benign (attack class drawn in equal shares from the
  7 families), and 8-class detection. The comparisons use the 6 non-flood tasks.
- **Disjoint slices per class**, in content order: training split → validation (500) | feature-selection pool (5,000) |
  calibration (10,000 benign rows, binary tasks) | training candidates (up to 20,000); test split → fixed test (1,000) |
  large benign test set (50,000, binary tasks).
- **Feature selection** per task by mRMR (mutual information with a $|\rho| \ge 0.95$ redundancy filter [22]) on the
  selection pool only, so selection never sees training, validation or test rows. The top $n$ features feed $n$ qubits.
- **Training rows**: $n$ per class, the first $n$ of a seeded permutation of the candidates (nested across sizes).
- **Angles**: each feature mapped to $[0, \pi]$ with the 1st and 99th percentiles of the training rows (clipped).

## 4.4 Models

**Trainable encoding.** $L = 2$ layers, data uploaded three times:
$U_\eta(x) = D_2(x)\,W_1\,D_1(x)\,W_0\,D_0(x)$, with $D_l(x) = \bigotimes_i R_X(s_{l,i} a_i)$ (a trainable scale per
feature and upload) and $W_l$ = nearest-neighbour `IsingZZ` gates followed by `RY` gates. It has
$(L{+}1)n + L(2n{-}1)$ parameters (26 at 4 qubits) and starts next to the plain angle encoding (scales $1/(L{+}1)$,
gate angles $\sim \mathcal{N}(0, 0.1)$). A **scales-only** variant removes the gates.

**Readouts.** Fidelity classifier with 200 stored training states per class; QSVM with scikit-learn `SVC` on the
precomputed fidelity kernel, $C \in \{0.1, 1, 10, 100\}$; VQC with 2 `StronglyEntanglingLayers` and $\langle Z_0\rangle$
plus a bias for binary tasks (25 parameters at 4 qubits). For $K$ classes the VQC reads the probabilities of the first
$\lceil \log_2 K\rceil$ qubits, keeps the $K$ outcomes assigned to the classes and renormalises them.

**Arms.**

| Group | Arm | Encoding trained by | Readout |
|---|---|---|---|
| Fixed | A1 / A2 / A3 | nothing | fidelity / QSVM / VQC |
| Metric-learned | A4 / A5 / A6 | HS-QMeL (then frozen) | fidelity / QSVM / VQC |
| | A7 / A8 / A9 | normalised QMeL (then frozen) | fidelity / QSVM / VQC |
| Classification-driven | A10 / A11 | HS / normalised QMeL, then fine-tuned with the VQC | VQC |
| | A12 | classification, end-to-end | VQC |
| | A13 / A14 | A12's encoding | fidelity / QSVM |
| Regularisation, ablation | A15 | classification + $\lambda\,C_{\mathrm{norm}}$ (joint) | VQC |
| | A16 | scales only, end-to-end | VQC |

**Classical counterparts** (same rows, same $n$ inputs, tuned on validation): RBF mean-similarity classifier
(counterpart of the fidelity classifier), RBF-SVM (of the QSVM), an MLP with the parameter count of A12 (of the VQC),
logistic regression and random forest. A random forest on all eligible features is a practical reference.

## 4.5 Training and fairness

- Adam [23]. VQC: learning rate 0.05, batches of 32, **600 classification steps for every VQC**. QMeL: learning rate
  0.03, 300 full-batch steps (200 rows per class per step above 200 training rows), **on top of** the 600 VQC steps,
  so QMeL arms are never disadvantaged.
- Checkpoints, $\lambda \in \{0.1, 0.25, 0.5\}$ (per configuration, seed 0) and all hyper-parameters are chosen on
  validation only. The "best quantum" and "best classical" models are chosen per task and seed on validation macro-F1.
- Every model within a seed sees the same rows and features. Exact statevector simulation (PennyLane).

## 4.6 Metrics and statistics

Test macro-F1 (primary), ROC-AUC, and detection at 1% and 0.1% false alarms: thresholds are the 99th / 99.9th
percentiles of the calibration benign scores, detection is measured on the test attacks and the achieved false-alarm
rate on the 50,000-row benign test set. Precision at attack prevalence $\pi$ is
$\pi\,\mathrm{TPR} / (\pi\,\mathrm{TPR} + (1-\pi)\,\mathrm{FPR})$. Pre-specified comparisons are paired by task and
seed (60 pairs), tested with the Wilcoxon signed-rank test, Holm-corrected [24], and given 95% bootstrap intervals
(tasks resampled, then seeds).

# 5 Results on CIC-IoT-2023

## 5.1 Main benchmark (4 qubits, 200 rows per class, 10 seeds)

**Central table** (test macro-F1, mean over the 6 comparison tasks):

| Encoding | Fidelity | QSVM | VQC |
|---|---|---|---|
| Fixed | 0.648 | **0.720** | 0.634 |
| HS-QMeL | 0.653 | 0.691 | 0.656 |
| Normalised QMeL | **0.683** | 0.706 | 0.630 |
| End-to-end | 0.658 | **0.721** | 0.677 |

![**Figure 1.** Test macro-F1 of each readout for each way of obtaining the encoding (mean over the 6 comparison tasks
and 10 seeds; same numbers as the central table). The QSVM is the best readout for every encoding; each readout prefers
a different encoding.](figures/fig1_central.png){width=50%}

**Pre-specified comparisons** (60 pairs; median difference, wins, 95% CI of the mean, Holm-adjusted $p$):

| | Comparison | Median | Wins | 95% CI | $p_{\mathrm{Holm}}$ |
|---|---|---|---|---|---|
| P1 | end-to-end vs fixed encoding, VQC (A12 − A3) | +0.041 | 58/60 | [+0.032, +0.057] | < 0.001 |
| P2 | HS-QMeL frozen vs end-to-end (A6 − A12) | −0.023 | 8/60 | [−0.037, −0.005] | < 0.001 |
| P2 | normalised QMeL frozen vs end-to-end (A9 − A12) | −0.040 | 5/60 | [−0.069, −0.026] | < 0.001 |
| P3 | HS-QMeL vs fixed, fidelity (A4 − A1) | −0.002 | 26/60 | [−0.012, +0.031] | 1.0 |
| P3 | normalised QMeL vs fixed, fidelity (A7 − A1) | +0.013 | 48/60 | [+0.004, +0.076] | < 0.001 |
| P3 | HS-QMeL vs fixed, QSVM (A5 − A2) | −0.027 | 5/60 | [−0.039, −0.018] | < 0.001 |
| P3 | normalised QMeL vs fixed, QSVM (A8 − A2) | −0.011 | 7/60 | [−0.021, −0.009] | < 0.001 |
| P3 | end-to-end vs fixed encoding, QSVM (A14 − A2) | +0.001 | 36/60 | [−0.004, +0.007] | 1.0 |
| P4 | HS / normalised pre-training + fine-tuning vs end-to-end (A10, A11 − A12) | +0.001 / 0.000 | 32 / 30 | include 0 | 1.0 |
| P5 | joint QMeL regularisation vs end-to-end (A15 − A12) | −0.001 | 27/60 | [−0.006, +0.007] | 1.0 |
| P6 | scales only vs full encoding (A16 − A12) | −0.022 | 8/60 | [−0.049, −0.015] | < 0.001 |
| P7 | best quantum vs matched MLP | +0.020 | 48/60 | [−0.006, +0.086] | < 0.001 |
| P7 | best quantum vs best classical | −0.023 | 8/60 | [−0.071, −0.010] | < 0.001 |

Training the encoding improves the VQC (P1), but a QMeL-trained, frozen encoding is worse for the VQC than end-to-end
training (P2), even though the QMeL arms receive 300 additional training steps. QMeL brings nothing as an initialisation
(P4) or as a regulariser (P5). Normalised QMeL improves the fidelity classifier (P3; e.g. 8-class 0.33 → 0.45, Spoofing
0.61 → 0.68) but degrades the QSVM. The readout dominates: the QSVM column is the best in every row, and a QSVM arm is
the validation-selected best quantum model in 55 of 60 cases. The best quantum model is ahead of the parameter-matched
MLP in 48 of 60 cases, but the interval over tasks includes zero; the best classical model (mostly random forest) is
better (e.g. Spoofing 0.875 vs 0.762). In the ceiling group all models except the normalised QMeL + frozen VQC (0.85–0.96)
and the fixed VQC (0.92–0.94) reach 0.98–0.996.

## 5.2 Geometry (RQ3)

Normalised QMeL gives the lowest normalised overlap in every task (e.g. all-attacks 0.094 vs 0.249 for the fixed
encoding; Spoofing 0.673 vs 0.946). HS-QMeL mainly increases the purities, and its overlap often rises (Spoofing 0.461
vs 0.389): it tightens the classes instead of separating them. Separation helps the readout it is designed for (the
fidelity classifier) but not the QSVM or the VQC. Across tasks, lower overlap goes with higher F1 for the fixed encoding
(Spearman −0.84), which mostly reflects task difficulty; *[within-task analysis to add]*.

## 5.3 Operating points

The calibrated thresholds achieve the targeted false-alarm rates (0.8–1.0% and ≈ 0.1%). At 1% false alarms, detection on
the non-flood tasks is low for every model: Recon ≤ 0.26, Web ≤ 0.15, BruteForce ≤ 0.33; on Spoofing a random forest
detects 0.67 against 0.18 for the best quantum arm. On all-attacks the normalised QMeL fidelity classifier (A7) detects
0.41, below the random forest (0.46). At 1% attack prevalence, precision on these tasks is 0.05–0.36: most alarms would be
false.

## 5.4 Lab artefacts (E2)

With the same rows and seeds, we rerun the key arms with F1 (adding `Number`, `Tot sum`) and F3 (removing
`Time_To_Live`, `HTTPS`, `IAT`), and mask the same features in place (training median).

- **Construction features** change almost nothing on the comparison tasks (median change 0 for the best quantum and
  best classical models); they help weaker models on 8-class only (+0.05 to +0.09), where they encode the flood/non-flood
  split. A determinism check: on Spoofing, F1 and F2 select the same features and every model reproduces exactly.
- **Environment-sensitive features** are used by every model: removing them costs 0.02–0.04 macro-F1 (F3) and 0.03–0.10
  when masked; the best quantum model loses more (−0.047) than the best classical one (−0.029).

| Conclusion | F1 | F3 | Masked TTL/HTTPS/IAT |
|---|---|---|---|
| P1 end-to-end > fixed, VQC | +0.030 (57/60) | +0.027 (53/60) | +0.005 (19/30) |
| P2 QMeL frozen < end-to-end | −0.053 (5/60) | −0.043 (1/60) | −0.020 (12/30) |
| P3 normalised QMeL helps fidelity | +0.009 (53/60) | +0.031 (58/60) | +0.061 (29/30) |
| P7 best quantum vs matched MLP | +0.019 (51/60) | +0.015 (47/60) | −0.001 (14/30, $p$ = 0.98) |
| P7 best quantum vs best classical | −0.021 | −0.038 (6/60) | −0.047 (2/30) |

The QMeL conclusions and the advantage of the classical model are robust, and the benefit of QMeL for the fidelity
classifier grows without the environment-sensitive features. The lead of the quantum model over the parameter-matched
MLP is not robust: it disappears when these features are masked.

## 5.5 Number of qubits (E4; 5 seeds)

| Model | 2 | 4 | 6 | 8 |
|---|---|---|---|---|
| Fixed + fidelity (A1) | 0.582 | 0.646 | 0.660 | 0.666 |
| Normalised QMeL + fidelity (A7) | 0.649 | 0.683 | 0.706 | 0.709 |
| Normalised QMeL + frozen VQC (A9)* | 0.709 | 0.696 | 0.680 | 0.644 |
| End-to-end VQC (A12)* | 0.722 | 0.738 | 0.742 | 0.738 |
| End-to-end + QSVM (A14)* | 0.732 | 0.755 | 0.758 | 0.760 |
| Best quantum | 0.689 | 0.722 | 0.734 | 0.736 |
| Best classical | 0.731 | 0.759 | 0.770 | 0.773 |

\*5 tasks: the VQC readout cannot separate 8 classes with 2 qubits.

Training the encoding helps the VQC from 4 qubits on (+0.02 to +0.04, 28–29/30) but not at 2. The gap between QMeL-frozen
and end-to-end grows with the number of qubits (−0.011 → −0.098), because the QMeL + frozen VQC arm degrades. Normalised
QMeL helps the fidelity classifier at every qubit count (+0.024 at 2, +0.008 at 8). The best classical model stays ahead
(−0.032 → −0.021). We see no loss of information from kernel concentration up to 8 qubits (Figures 2a and 3a).

![**Figure 2.** Best quantum model, best classical model (both chosen on validation) and the MLP with the same number of
trainable parameters as the end-to-end VQC. (a) Against the number of qubits, at 200 training rows per class. (b) Against
the number of training rows per class, at 4 qubits. Mean test macro-F1 over the 6 comparison tasks and 5 seeds.](figures/fig2_scale.png)

![**Figure 3.** The main paired differences of Section 5.1 at every number of qubits (a) and training size (b): median
over tasks × seeds (30 pairs; 25 for the VQC arms at 2 qubits, where the 8-class task is not possible). Above 0: the
first arm is better.](figures/fig3_conclusions.png)

## 5.6 Training size (E5; 5 seeds)

| Model | 25 | 50 | 100 | 200 | 400 | 800 |
|---|---|---|---|---|---|---|
| Fixed + fidelity (A1) | 0.625 | 0.642 | 0.644 | 0.646 | 0.648 | 0.646 |
| End-to-end VQC (A12) | 0.659 | 0.670 | 0.676 | 0.678 | 0.673 | 0.677 |
| Fixed + QSVM (A2) | 0.677 | 0.697 | 0.709 | 0.719 | 0.727 | 0.732 |
| RBF-SVM | 0.680 | 0.697 | 0.710 | 0.722 | 0.732 | 0.738 |
| Matched MLP | 0.631 | 0.647 | 0.670 | 0.693 | 0.707 | 0.713 |
| Random forest | 0.698 | 0.725 | 0.746 | 0.760 | 0.770 | 0.780 |
| Best quantum | 0.686 | 0.702 | 0.713 | 0.722 | 0.729 | 0.734 |
| Best classical | 0.713 | 0.734 | 0.747 | 0.759 | 0.770 | 0.779 |

The QMeL conclusions hold at every size. Fidelity classifiers and VQCs level off by 25–50 rows per class, while the QSVM
keeps improving up to 200–400 rows and stays within 0.006 of the classical RBF-SVM at every size. With 25 rows per class
the best quantum model is close to the best classical one (−0.003, 10/30) and ahead of the matched MLP (+0.044); with
800 rows the classical model is clearly ahead (−0.036, 2/30). These curves vary the training size under a fixed feature
representation. Figure 2b shows the curves and Figure 3b the conclusions at every size.

# 6 Discussion

**RQ1.** A learned encoding improves a variational classifier, consistently and from 4 qubits on, but no quantum
configuration matches a random forest on the same features, and the gap grows with data and without environment-specific
features.

**RQ2.** Whether QMeL helps depends on the readout. It improves the fidelity classifier, the readout its theory is built
for [5], at every qubit count, training size and feature set. It is worse than end-to-end training for a VQC, adds
nothing as initialisation or regulariser, and degrades the quantum-kernel SVM. Separating class *means* is not what a
margin-based classifier needs, and a single-qubit readout cannot exploit a representation optimised for separation.

**RQ3.** The objectives produce the geometry they target: normalised QMeL separates the classes, HS-QMeL tightens them.
Geometry predicts the fidelity readout better than the others.

**RQ4 (CIC part).** The QMeL conclusions are robust to lab artefacts, qubits and training size. The apparent lead of
the quantum model over a parameter-matched classical network is not, and at low false-alarm rates all models detect
few attacks on the non-flood tasks. *[ToN-IoT replication.]*

**Implications for security.** Near-perfect flood detection on this dataset is a property of the data, not of the
model. Features such as `Time_To_Live` and `HTTPS` carry signal for every model but describe the lab; a detector relying
on them may not transfer. Reported quantum advantages should be checked against identical-input classical models,
against masking of such features, and at calibrated false-alarm rates.

# 7 Limitations and threats to validity

- One dataset so far *[ToN-IoT pending]*; noiseless simulation of one encoding family; at most 8 qubits.
- Seeds share the test set; the bootstrap over 6 tasks is coarse. The sweeps use 5 seeds and are descriptive.
- Feature selection uses a separate labelled pool, so the learning curves are not label efficiency in the strict sense.
- QMeL uses mini-batches above 200 rows per class (memory); learning rates and step counts were fixed, not tuned per arm.
- The masking condition leaves qubits with constant inputs and is harsher than F3.

# References

*[Numbers follow first use; to check against the final list.]*

[1] A. Gouveia, M. Correia, "Towards quantum-enhanced machine learning for network intrusion detection," IEEE NCA, 2020.
[2] M. Kalinin, V. Krundyshev, "Security intrusion detection using quantum machine learning techniques," J. Computer Virology and Hacking Techniques, 19, 2023.
[3] A. Kukliansky et al., "Network anomaly detection using quantum neural networks on noisy quantum computers," IEEE Trans. Quantum Engineering, 5, 2024.
[4] D. Abreu, C. E. Rothenberg, A. Abelem, "QML-IDS: Quantum machine learning intrusion detection system," arXiv:2410.16308, 2024.
[5] S. Lloyd, M. Schuld, A. Ijaz, J. Izaac, N. Killoran, "Quantum embeddings for machine learning," arXiv:2001.03622, 2020.
[6] A. J. Parzygnat, T.-D. Bradley, A. Vlasic, A. Pham, "Toward structure-preserving quantum encodings," Phys. Rev. Research 7, 041001, 2025.
[7] Jäger et al., quantum feature-map learning with reduced resource overhead (Q-FLAIR), Phys. Rev. Research, DOI 10.1103/v29j-rh32. *[Authors and title to verify from the PDF.]*
[8] V. Havlíček et al., "Supervised learning with quantum-enhanced feature spaces," Nature 567, 2019.
[9] M. Schuld, N. Killoran, "Quantum machine learning in feature Hilbert spaces," Phys. Rev. Lett. 122, 040504, 2019.
[10] N. Cristianini, J. Shawe-Taylor, A. Elisseeff, J. Kandola, "On kernel-target alignment," NIPS, 2001.
[11] T. Hubregtsen et al., "Training quantum embedding kernels on near-term quantum computers," Phys. Rev. A 106, 042431, 2022.
[12] E. C. P. Neto et al., "CICIoT2023: A real-time dataset and benchmark for large-scale attacks in IoT environment," Sensors 23(13), 5941, 2023.
[13] S. A. Gillani et al., "How quantum is the advantage? A fair, calibration- and noise-aware benchmark and attribution audit of quantum machine learning for network intrusion detection," arXiv:2608.18155, 2026.
[14] F. Cirillo, C. Esposito, J. T. Seo, "Benchmarking quantum machine learning methods for intrusion detection on noisy quantum computers," Quantum Machine Intelligence 8, 2026.
[15] A. Thomas, T. Andronikos, "Evaluation of variational quantum classifiers (VQC) for cyberattack detection in the NISQ era," arXiv:2606.21715, 2026.
[16] D. Arp et al., "Dos and don'ts of machine learning in computer security," USENIX Security, 2022.
[17] R. Sommer, V. Paxson, "Outside the closed world: On using machine learning for network intrusion detection," IEEE S&P, 2010.
[18] A. Pérez-Salinas, A. Cervera-Lierta, E. Gil-Fuster, J. I. Latorre, "Data re-uploading for a universal quantum classifier," Quantum 4, 226, 2020.
[19] J. Bowles, S. Ahmed, M. Schuld, "Better than classical? The subtle art of benchmarking quantum machine learning models," arXiv:2403.07059, 2024.
[20] M. Schuld, R. Sweke, J. J. Meyer, "Effect of data encoding on the expressive power of variational quantum-machine-learning models," Phys. Rev. A 103, 032430, 2021.
[21] S. Axelsson, "The base-rate fallacy and the difficulty of intrusion detection," ACM TISSEC 3(3), 2000.
[22] H. Peng, F. Long, C. Ding, "Feature selection based on mutual information," IEEE TPAMI 27(8), 2005.
[23] D. P. Kingma, J. Ba, "Adam: A method for stochastic optimization," ICLR, 2015.
[24] S. Holm, "A simple sequentially rejective multiple test procedure," Scand. J. Statistics 6(2), 1979.
