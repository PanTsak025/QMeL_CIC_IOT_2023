# E6 and E7 — qubits and training size on ToN-IoT (2026-12-16)

**Setup.**

- **Tasks:** ToN-4 = DDoS, Password, XSS (binary) and Types9 (9 classes).
- **Arms:** the E2 arm set (A1, A2, A3, A7, A8, A9, A12, A14) + classical models; F2; 5 seeds. The anchor point (4 qubits
  / 200 rows) is E3, seeds 0–4.
- **Groups (PROTOCOL v1.4):** binary and multiclass analysed separately; a binary summary without the near-threshold DDoS
  task.
- **Cells:** median paired difference (wins). Binary: 15 pairs per point (3 tasks × 5 seeds); multiclass: 5.

**Headroom caveat.** The three binary ToN-4 tasks are easy for multi-feature models: best classical 0.97–0.99, best
quantum 0.93–0.98. No single feature reaches 0.90, so the frozen rule keeps them, but the differences are compressed.
Types9 has more headroom (0.35–0.92).

## E6 — number of qubits (200 rows per class)

### Binary (DDoS, Password, XSS)

| Model | 2 | 4 | 6 | 8 |
|---|---|---|---|---|
| A1 fixed + fidelity | 0.635 | 0.797 | 0.822 | 0.883 |
| A2 fixed + QSVM | 0.904 | 0.952 | 0.966 | 0.974 |
| A7 norm. QMeL + fidelity | 0.869 | 0.920 | 0.944 | 0.947 |
| A8 norm. QMeL + QSVM | 0.936 | 0.967 | 0.976 | 0.963 |
| A9 norm. QMeL + frozen VQC | 0.907 | 0.917 | 0.890 | **0.848** |
| A12 end-to-end VQC | 0.901 | 0.926 | 0.931 | 0.924 |
| matched MLP | 0.949 | 0.970 | 0.969 | 0.975 |
| **best quantum** | 0.933 | 0.967 | 0.976 | 0.976 |
| **best classical** | 0.968 | 0.975 | 0.981 | 0.982 |

| Conclusion | 2 | 4 | 6 | 8 |
|---|---|---|---|---|
| P1 A12 − A3 | +0.048 (14/15) | +0.060 (15/15) | +0.067 (15/15) | +0.052 (15/15) |
| P2 A9 − A12 | +0.005 (10/15) | −0.007 (6/15) | −0.032 (3/15) | **−0.047 (0/15)** |
| P3 A7 − A1 | +0.212 (15/15) | +0.076 (15/15) | +0.106 (15/15) | +0.050 (15/15) |
| P3 A8 − A2 | +0.024 (15/15) | +0.014 (14/15) | +0.006 (12/15) | −0.001 (7/15) |
| P7 best quantum − MLP | −0.016 (1/15) | −0.001 (7/15) | +0.009 (11/15) | +0.001 (9/15) |
| P7 best quantum − best classical | −0.029 (0/15) | −0.004 (6/15) | −0.005 (1/15) | −0.006 (3/15) |

Without DDoS (10 pairs per point), the directions are the same. A9 − A12 is about 0 at 2–4 qubits and −0.045 at 8.

### Multiclass (Types9)

The VQC readout cannot separate 9 classes with 2 qubits, so the VQC-based arms have no 2-qubit point.

| Model | 2 | 4 | 6 | 8 |
|---|---|---|---|---|
| A1 / A7 (fidelity) | 0.371 / 0.400 | 0.423 / 0.520 | 0.471 / 0.631 | 0.491 / 0.678 |
| A2 / A8 (QSVM) | 0.529 / 0.631 | 0.673 / 0.843 | 0.784 / 0.872 | 0.814 / 0.862 |
| matched MLP | 0.190 | 0.479 | 0.605 | 0.657 |
| best quantum / best classical | 0.630 / 0.852 | 0.843 / 0.882 | 0.872 / 0.897 | 0.862 / 0.903 |

- **P2 (A9 − A12):** −0.039 (4 qubits), −0.123, −0.167 (8): degrades with qubits.
- **P3:** A7 − A1 from +0.030 to +0.179 and A8 − A2 from +0.154 to +0.053, 5/5 everywhere.
- **Best quantum − best classical:** −0.172 at 2 qubits, then −0.025 to −0.037, 0/5 everywhere.

### Reading (E6)

- **P1 holds at every qubit count, including 2** (on CIC it needed ≥ 4).
- **QMeL-then-frozen VQC falls behind end-to-end training as qubits increase.** It is the same trend as CIC
  (−0.011 → −0.098 there), because A9 degrades (binary 0.907 → 0.848).
- **Normalised QMeL helps the fidelity classifier at every qubit count**, on both datasets.
- **Its benefit for the QSVM shrinks with qubits:** binary +0.024 → −0.001, multiclass +0.154 → +0.053. On CIC the
  effect was negative and also became more negative.
- **The gap to the best classical model is −0.029 at 2 qubits and about −0.005 from 4 on** (binary; CIC −0.032 →
  −0.021). The kernel readouts keep improving up to 8 qubits (A2 0.904 → 0.974), so there is no sign of kernel
  concentration.
- **Cost (median seconds per job):** 54 (2 qubits), 223 (6), 600 (8).

## E7 — training rows per class (4 qubits)

### Binary

| Model | 25 | 50 | 100 | 200 | 400 | 800 | Plateau* |
|---|---|---|---|---|---|---|---|
| A1 fixed + fidelity | 0.784 | 0.788 | 0.790 | 0.797 | 0.797 | 0.801 | 25 |
| A7 norm. QMeL + fidelity | 0.903 | 0.908 | 0.914 | 0.920 | 0.924 | 0.922 | 25 |
| A12 end-to-end VQC | 0.911 | 0.917 | 0.916 | 0.926 | 0.919 | 0.925 | 25 |
| A2 fixed + QSVM | 0.912 | 0.931 | 0.940 | 0.952 | 0.960 | 0.965 | 200 |
| A8 norm. QMeL + QSVM | 0.922 | 0.948 | 0.958 | 0.967 | 0.975 | 0.980 | 200 |
| RBF-SVM | 0.914 | 0.935 | 0.948 | 0.961 | 0.971 | 0.972 | 200 |
| matched MLP | 0.919 | 0.945 | 0.960 | 0.970 | 0.979 | 0.982 | 200 |
| RF | 0.925 | 0.953 | 0.965 | 0.976 | 0.983 | 0.988 | 200 |
| **best quantum** | 0.930 | 0.947 | 0.958 | 0.967 | 0.974 | 0.980 | 200 |
| **best classical** | 0.931 | 0.953 | 0.966 | 0.975 | 0.984 | 0.989 | 200 |

*Smallest size within 0.02 of the 800-row mean.

| Conclusion | 25 | 50 | 100 | 200 | 400 | 800 |
|---|---|---|---|---|---|---|
| P1 A12 − A3 | +0.050 (15) | +0.052 (14) | +0.039 (15) | +0.060 (15) | +0.059 (15) | +0.057 (15) |
| P2 A9 − A12 | −0.009 (3) | −0.022 (4) | −0.001 (7) | −0.007 (6) | +0.004 (8) | +0.003 (8) |
| P3 A7 − A1 | +0.062 (14) | +0.067 (15) | +0.087 (15) | +0.076 (15) | +0.096 (15) | +0.084 (15) |
| P3 A8 − A2 | +0.012 (11) | +0.011 (12) | +0.015 (13) | +0.014 (14) | +0.006 (12) | +0.007 (12) |
| P7 best quantum − MLP | +0.008 (10) | +0.004 (8) | +0.001 (8) | −0.001 (7) | −0.003 (4) | −0.002 (5) |
| P7 best quantum − best classical | **−0.001 (7)** | −0.005 (5) | −0.007 (5) | −0.004 (6) | −0.006 (0) | **−0.010 (0)** |

(wins out of 15)

### Multiclass (Types9; 25–200 rows, no oversampling)

| Model | 25 | 50 | 100 | 200 |
|---|---|---|---|---|
| A2 / A8 (QSVM) | 0.618 / 0.722 | 0.641 / 0.786 | 0.660 / 0.820 | 0.673 / 0.843 |
| A12 / A14 (end-to-end VQC / QSVM) | 0.440 / 0.637 | 0.428 / 0.651 | 0.438 / 0.714 | 0.444 / 0.714 |
| RBF-SVM | 0.623 | 0.642 | 0.657 | 0.684 |
| RF (best classical) | 0.762 | 0.812 | 0.853 | 0.882 |

- **A8 − A2 grows with data:** +0.084 → +0.167 (5/5).
- **A9 − A12 is negative at every size:** −0.073 → −0.039.
- **Best quantum − best classical is −0.026 to −0.037** (0/5 everywhere).
- **The matched MLP stays near 0.47.**

### Reading (E7)

- **The QMeL conclusions hold at every size:** P1 and P3 (fidelity), and on ToN also P3 for the QSVM.
- **Exception: on the binary ToN-4 tasks, QMeL-then-frozen catches up with end-to-end from 100 rows on** (A9 − A12 ≈ 0,
  8/15 at 400–800). On CIC it stayed behind at every size, and on Types9 it stays behind.
- **Fidelity and VQC readouts level off at 25 rows; the QSVM and classical models keep improving to 200+.**
  The QSVM stays close to the classical RBF-SVM (within 0.01 fixed, ahead with normalised QMeL), as on CIC.
- **Small data narrows the gap to classical.** At 25 rows the best quantum model matches the best classical one (binary −0.001,
  7/15). At 800 rows the classical model is ahead in every pair (−0.010, 0/15). It is the same pattern as CIC (−0.003 →
  −0.036), at smaller amplitude because the binary ToN tasks are nearly saturated.

## Across both datasets (scale sweeps)

| Finding | CIC (E4, E5) | ToN (E6, E7) |
|---|---|---|
| Trained > fixed encoding, VQC (P1) | from 4 qubits; every size | every qubit count and size |
| QMeL-frozen VQC worsens with qubits (P2) | yes (−0.011 → −0.098) | yes (binary +0.005 → −0.047; Types9 → −0.167) |
| Normalised QMeL helps fidelity (P3) | every point | every point |
| Normalised QMeL and the QSVM | hurts; recovers with data | helps; fades with qubits, grows with data on Types9 |
| Quantum–classical gap | smallest at few rows, grows with data | same |
| Fidelity / VQC plateau | 25–50 rows | 25 rows |
| QSVM ≈ RBF-SVM | within 0.006 | within ~0.01 |
