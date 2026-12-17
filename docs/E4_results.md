# E4 — number of qubits on CIC-IoT-2023 (2026-12-15)

**Setup.** 2, 6 and 8 qubits (= the top 2, 6 or 8 mRMR features), 200 rows per class, F2, the 6 comparison tasks,
5 seeds (0–4), the E2 arm set. The 4-qubit point is E1 (seeds 0–4). The VQC readout cannot separate 8 classes with
2 qubits, so the curves of the VQC arms (A3, A9, A12) and of A14 (which uses A12's encoding) average 5 tasks; all
others average 6.

## Test macro-F1 vs qubits (mean over tasks)

| Model | 2 | 4 | 6 | 8 |
|---|---|---|---|---|
| A1 fixed + fidelity | 0.582 | 0.646 | 0.660 | 0.666 |
| A2 fixed + QSVM | 0.672 | 0.719 | 0.735 | 0.736 |
| A3 fixed + VQC (5 tasks) | 0.712 | 0.703 | 0.719 | 0.711 |
| A7 norm. QMeL + fidelity | 0.649 | 0.683 | 0.706 | 0.709 |
| A8 norm. QMeL + QSVM | 0.679 | 0.708 | 0.716 | 0.715 |
| A9 norm. QMeL + frozen VQC (5 tasks) | 0.709 | 0.696 | 0.680 | **0.644** |
| A12 end-to-end VQC (5 tasks) | 0.722 | 0.738 | 0.742 | 0.738 |
| A14 end-to-end + QSVM (5 tasks) | 0.732 | 0.755 | 0.758 | 0.760 |
| matched MLP | 0.656 | 0.693 | 0.699 | 0.703 |
| RF | 0.731 | 0.760 | 0.770 | 0.772 |
| **best quantum** (validation) | 0.689 | 0.722 | 0.734 | 0.736 |
| **best classical** (validation) | 0.731 | 0.759 | 0.770 | 0.773 |
| RF on all features (reference) | 0.793 | 0.793 | 0.793 | 0.793 |

Most models improve from 2 to 6 qubits and level off between 6 and 8. There is no sign of the fidelity kernel
concentrating (losing information) up to 8 qubits with this encoding.

## E1's conclusions at each qubit count (median difference, wins)

| Conclusion | 2 | 4 | 6 | 8 |
|---|---|---|---|---|
| P1: trained > fixed encoding, VQC (A12 − A3) | −0.000 (12/25) | +0.040 (29/30) | +0.023 (28/30) | +0.035 (28/30) |
| P2: QMeL-then-frozen < end-to-end (A9 − A12) | −0.011 (5/25) | −0.038 (2/30) | −0.071 (0/30) | **−0.098 (0/30)** |
| P3: norm. QMeL helps fidelity (A7 − A1) | **+0.024 (28/30)** | +0.012 (25/30) | +0.010 (25/30) | +0.008 (24/30) |
| P3: QMeL hurts QSVM (A8 − A2) | +0.001 (18/30) | −0.009 (4/30) | −0.014 (1/30) | −0.019 (1/30) |
| P7: best quantum vs matched MLP | +0.005 (19/30) | +0.025 (23/30) | +0.030 (29/30) | +0.038 (29/30) |
| P7: best quantum vs best classical | −0.032 (2/30) | −0.025 (5/30) | −0.021 (1/30) | −0.021 (5/30) |

## Reading

1. **Training the encoding of a VQC needs at least 4 qubits.** At 2 qubits there is no gain; from 4 qubits on it is
   +0.02 to +0.04 in 28–29 of 30 cases.
2. **QMeL-then-frozen falls further behind end-to-end as qubits grow** (−0.01 → −0.10), because normalised QMeL +
   frozen VQC (A9) gets *worse* with more qubits (0.709 → 0.644). **[corrected v1.6]** One possible explanation, not tested here, is
   that the representation QMeL builds is harder for a one-qubit VQC readout to use. The data show the degradation,
   not its cause.
3. **Normalised QMeL helps the fidelity classifier at every qubit count.** The gain is largest with few qubits
   (+0.024 at 2) and shrinks as the fixed encoding gets richer.
4. **QMeL hurts the QSVM more as qubits grow** (+0.001 → −0.019).
5. **Quantum vs classical:**
   - The best quantum model's lead over the matched MLP grows with qubits (+0.005 → +0.038). E2 showed that at
     4 qubits this lead disappears when TTL/HTTPS/IAT are blanked, so it is not claimed as robust.
   - The best classical model (RF) stays ahead at every qubit count; the gap narrows only slightly (−0.032 → −0.021).
6. **The strongest quantum model** is the QSVM on the end-to-end encoding (A14): 0.758–0.760 at 6–8 qubits on the
   5 tasks it covers. That is close to RF on the same features but still below it.

## Cost (median seconds per job, E2 arm set)

2 qubits 53 s · 6 qubits 211 s · 8 qubits 595 s (the 4-qubit value, 198 s, is from E1, which has more arms).
