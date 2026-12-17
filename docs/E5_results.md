# E5 — training size on CIC-IoT-2023 (2026-12-16)

**Setup.** 25, 50, 100, 400 and 800 training rows per class, 4 qubits, F2, the 6 comparison tasks, 5 seeds (0–4), the
E2 arm set. The 200-row point is E1 (seeds 0–4). Above 200 rows QMeL uses 200 rows per class per step (PROTOCOL v1.2).
The features are selected once per task on a separate pool, so these are learning curves **under a fixed feature
representation**, not label efficiency in the strict sense.

**Timing note.** The laptop was suspended twice during the run (Web at 400/800 rows: about 28,760 s; all-attacks at
50/100 rows: about 2,500 s). The results are unaffected; those timings are excluded. Typical job: 83–109 s.

## Test macro-F1 vs training rows per class (mean over the 6 tasks)

| Model | 25 | 50 | 100 | 200 | 400 | 800 | Plateau* |
|---|---|---|---|---|---|---|---|
| A1 fixed + fidelity | 0.625 | 0.642 | 0.644 | 0.646 | 0.648 | 0.646 | 50 |
| A3 fixed + VQC | 0.594 | 0.623 | 0.636 | 0.636 | 0.634 | 0.641 | 50 |
| A7 norm. QMeL + fidelity | 0.653 | 0.670 | 0.681 | 0.683 | 0.685 | 0.685 | 50 |
| A9 norm. QMeL + frozen VQC | 0.578 | 0.608 | 0.614 | 0.631 | 0.634 | 0.628 | 50 |
| A12 end-to-end VQC | 0.659 | 0.670 | 0.676 | 0.678 | 0.673 | 0.677 | 25 |
| A2 fixed + QSVM | 0.677 | 0.697 | 0.709 | 0.719 | 0.727 | 0.732 | 200 |
| A8 norm. QMeL + QSVM | 0.653 | 0.673 | 0.690 | 0.708 | 0.718 | 0.731 | 400 |
| A14 end-to-end + QSVM | 0.680 | 0.698 | 0.707 | 0.720 | 0.727 | 0.734 | 200 |
| RBF-SVM | 0.680 | 0.697 | 0.710 | 0.722 | 0.732 | 0.738 | 200 |
| matched MLP | 0.631 | 0.647 | 0.670 | 0.693 | 0.707 | 0.713 | 400 |
| RF | 0.698 | 0.725 | 0.746 | 0.760 | 0.770 | 0.780 | 200 |
| **best quantum** (validation) | 0.686 | 0.702 | 0.713 | 0.722 | 0.729 | 0.734 | 200 |
| **best classical** (validation) | 0.713 | 0.734 | 0.747 | 0.759 | 0.770 | 0.779 | 200 |
| RF on all features (reference) | 0.706 | 0.743 | 0.771 | 0.793 | 0.810 | 0.821 | 400 |

\*Plateau: the smallest size whose mean is within 0.02 of the 800-row mean, at that size and every larger one.

## E1's conclusions at each training size (median difference, wins out of 30)

| Conclusion | 25 | 50 | 100 | 200 | 400 | 800 |
|---|---|---|---|---|---|---|
| P1: trained > fixed encoding, VQC (A12 − A3) | +0.063 (29) | +0.042 (29) | +0.029 (30) | +0.040 (29) | +0.035 (29) | +0.033 (28) |
| P2: QMeL-then-frozen < end-to-end (A9 − A12) | −0.086 (1) | −0.058 (2) | −0.059 (1) | −0.038 (2) | −0.043 (4) | −0.043 (1) |
| P3: norm. QMeL helps fidelity (A7 − A1) | +0.011 (19) | +0.006 (20) | +0.010 (25) | +0.012 (25) | +0.014 (25) | +0.012 (23) |
| P3: QMeL hurts QSVM (A8 − A2) | −0.023 (5) | −0.020 (2) | −0.013 (3) | −0.009 (4) | −0.007 (8) | −0.002 (14) |
| P7: best quantum vs matched MLP | +0.044 (27) | **+0.053 (28)** | +0.026 (27) | +0.025 (23) | +0.014 (22) | +0.004 (17) |
| P7: best quantum vs best classical | **−0.003 (10)** | −0.007 (9) | −0.022 (8) | −0.025 (5) | −0.029 (3) | **−0.036 (2)** |

## Reading

1. **E1's QMeL conclusions hold at every size:**
   - training the encoding helps the VQC (+0.03 to +0.06, 28–30 of 30);
   - QMeL-then-frozen loses to end-to-end (−0.04 to −0.09);
   - normalised QMeL helps the fidelity classifier (+0.006 to +0.014).
2. **QMeL's harm to the QSVM shrinks with data** (−0.023 at 25 rows → −0.002 at 800, 14/30): with enough rows, the
   QMeL-trained kernel catches up with the fixed one.
3. **Two kinds of quantum model behave differently:**
   - **Fidelity classifier and VQC level off by 25–50 rows.** More data does not help them: their capacity is the limit.
   - **QSVM keeps improving up to 200–400 rows**, almost exactly like the classical RBF-SVM (within 0.006 at every
     size). The quantum fidelity kernel behaves like a classical smooth kernel here.
4. **Quantum vs classical depends on the amount of data:**
   - **With little data, the best quantum model is close to the best classical** (−0.003 at 25 rows, 10/30) and ahead
     of the matched MLP (+0.04 to +0.05).
   - **With more data, classical models pull away:** RF keeps improving and the gap grows to −0.036 at 800 rows; the
     lead over the MLP fades to +0.004.
   - E2 showed that the lead over the MLP (at 200 rows) depends on TTL/HTTPS/IAT, so the small-data lead is reported
     descriptively, not as a robust advantage.
