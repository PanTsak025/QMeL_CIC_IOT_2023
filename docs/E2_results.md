# E2 — lab artefacts on CIC-IoT-2023 (2026-12-15)

**Setup.** As E1 (4 qubits, 200 rows per class, the 6 comparison tasks; same seeds, so the same training rows), with the
reduced arm set of PROTOCOL v1.1 (A1, A2, A3, A7, A8, A9, A12, A14) and all classical models. Four conditions, each
paired by task and seed with its reference:

| Run | Condition | Reference | Seeds |
|---|---|---|---|
| E2_F1_original | F1: `Number` and `Tot sum` allowed | E1 (F2) | 10 |
| E2_F3_conservative | F3: also without `Time_To_Live`, `HTTPS`, `IAT` | E1 (F2) | 10 |
| E2m_mask_construction | F1's features, `Number` / `Tot sum` replaced by the training median | E2_F1_original | 5 |
| E2m_mask_environment | F2's features, TTL / HTTPS / IAT replaced by the training median | E1 (F2) | 5 |

**Check.** On Spoofing, F1 and F2 select the same 4 features. Every model gives exactly the same result in both runs
(change 0.000), which confirms that the pipeline is deterministic.

**Note.** RF-all uses all eligible features without masking, so it is unaffected by the masking runs by design.

## 1. Construction artefacts (`Number`, `Tot sum`): little effect outside the 8-class task

- With F1, `Tot sum` enters the top-4 features of Web, all-attacks and 8-class; `Number` never does.
- **Median change is 0 for almost every model.** The best quantum model (+0.000, 26/60) and the best classical
  model (+0.000, 20/60) do not change.
- The gains are concentrated in **8-class**: A3 +0.090, A1 +0.076, A7 +0.051, A12 +0.048, LogReg +0.034. In the
  8-class task `Tot sum` separates the flood families from the rest, by construction.
- **Masking confirms it:** blanking `Tot sum` in place costs 8-class −0.03 to −0.11 (A7 −0.111, A1 −0.109) and almost
  nothing elsewhere.

## 2. Environment-sensitive features (TTL, HTTPS, IAT): every model relies on them

| Model | F3 vs F2 (re-ranked) | Masked in place vs F2 |
|---|---|---|
| best quantum | −0.028 (5/60 better) | −0.047 (2/30) |
| best classical | −0.021 (0/60) | −0.029 (1/30) |
| A1 fixed + fidelity | −0.036 | −0.095 |
| A12 end-to-end VQC | −0.026 | −0.052 |
| A7 norm. QMeL + fidelity | −0.022 | −0.054 |
| LogReg | −0.023 | −0.071 |
| RF | −0.020 | −0.029 |
| matched MLP | −0.022 | −0.031 |

- Removing them costs every model about 0.02–0.04 macro-F1 when other features replace them (F3), and 0.03–0.10 when
  their qubits are blanked (masking).
- **The quantum models lose somewhat more than the classical ones** (best quantum −0.047 vs best classical −0.029
  when masked).
- Web, Recon and BruteForce are affected most; Spoofing least.

## 3. Do E1's conclusions survive?

| Conclusion (E1) | F1 | F3 | Environment masked |
|---|---|---|---|
| P1: trained > fixed encoding, VQC (A12 − A3) | holds (+0.030, 57/60) | holds (+0.027, 53/60) | **weak** (+0.005, 19/30) |
| P2: QMeL-then-frozen < end-to-end (A9 − A12) | holds (−0.053, 5/60) | holds (−0.043, 1/60) | holds (−0.020, 12/30) |
| P3: norm. QMeL helps fidelity (A7 − A1) | holds (+0.009, 53/60) | **stronger** (+0.031, 58/60) | **stronger** (+0.061, 29/30) |
| P3: QMeL hurts QSVM (A8 − A2) | holds (−0.006, 16/60) | smaller (−0.003, 18/60) | gone (+0.004, 20/30, p = 0.12) |
| P7: best quantum > matched MLP | holds (+0.019, 51/60) | holds (+0.015, 47/60) | **gone** (−0.001, 14/30, p = 0.98) |
| P7: best quantum < best classical | holds (−0.021) | **larger gap** (−0.038, 6/60) | **larger gap** (−0.047, 2/30) |

## Reading

1. **Robust across all conditions:**
   - QMeL as a separate step is worse than end-to-end training for a VQC (P2).
   - Normalised QMeL helps the fidelity classifier (P3), and the effect is *larger* without the environment features.
   - The best classical model (RF) is better than the best quantum model, and the gap *widens* without the
     environment features.
2. **Depends on the environment features:**
   - The quantum lead over a parameter-matched MLP disappears when TTL, HTTPS and IAT are blanked.
   - The gain from training the encoding of a VQC shrinks from +0.04 to +0.005 when they are blanked. It still holds
     when other features replace them (F3).
3. **Construction artefacts** matter only for the 8-class task, where they encode the flood/non-flood split.

**Caution.** Masking leaves those qubits with a constant input: with 2–3 informative qubits left, the masked condition
is harsher than F3. F3 is the fairer "without these features" condition; masking shows how much the selected models
relied on them.
