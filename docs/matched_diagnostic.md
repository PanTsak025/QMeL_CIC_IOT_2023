# Diagnostic — new vs repeated test rows (CIC E1 and ToN E3, 2026-12-16)

Script: `analysis/matched.py`, descriptive, no retraining (PROTOCOL v1.4).

**Method.**

- **Rebuild:** each job's 200-per-class training subset and test set are rebuilt exactly as in the runner.
- **Groups:** each test row is put in one of three groups by its angle-encoded vector, which is the input of every
  quantum readout and every classical model except RF-all:
  - **unmatched:** no training row looks the same;
  - **matched:** it equals training rows, all of its own class;
  - **contradicted:** it equals a training row of another class.
- **Metric:** balanced accuracy per group.
- **Alignment check:** predictions rebuilt from the saved test scores reproduce `metrics.csv` exactly (difference 0.0)
  on both datasets.

## How many test rows repeat a training row

| Dataset | Task | Unmatched | Matched | Contradicted |
|---|---|---|---|---|
| CIC | Recon / Spoofing / BruteForce / Web | 89–94% | 6–10% | 0.1–2.8% |
| CIC | all attacks | 84% | 14% | 2.0% |
| CIC | 8-class | 78% | 12% | 9.8% |
| CIC (ceiling) | DDoS / DoS / Mirai | 66% / 35% / 65% | 34% / 61% / 35% | 0 / 5.0% / 0 |
| ToN | DDoS | 99.5% | 0.5% | 0 |
| ToN | XSS / injection | 74% / 67% | 26% / 34% | 0 |
| ToN | all attacks / MITM / backdoor | 47–57% | 42–51% | 0.9–2.2% |
| ToN | scanning / password / DoS | 33–42% | 58–65% | 0–3.0% |
| ToN | Types9 | 41% | 52% | 6.8% |

On ToN, repeated feature vectors are common: 26–65% of the test rows in 8 of 10 tasks. On the CIC comparison tasks
they are rare (6–14%).

## The quantum–classical gap on new vs repeated rows

Balanced accuracy, best quantum − best classical (both chosen on validation), paired by task and seed; ceiling group
excluded.

| | New rows (unmatched) | Repeated rows (matched) |
|---|---|---|
| CIC binary (50 pairs) | −0.017 (10/50), mean −0.033 | −0.026 (4/50), mean −0.040 |
| ToN binary (90 pairs) | −0.018 (20/90), mean −0.033 | −0.018 (5/90), mean −0.047 |
| CIC 8-class (10) | −0.052 (0/10) | **−0.157 (0/10)** |
| ToN Types9 (10) | −0.049 (0/10) | −0.048 (0/10) |

Best quantum − matched MLP:

| | New rows | Repeated rows |
|---|---|---|
| CIC binary | **+0.017 (38/50)** | −0.013 (13/50) |
| ToN binary | −0.001 (41/90) | −0.007 (15/90) |
| CIC 8-class / ToN Types9 | +0.110 / +0.319 (10/10) | +0.287 / +0.415 (10/10) |

## Reading

1. **The classical lead is not an artefact of repeated rows.**
   - On genuinely new inputs, the best classical model is still ahead by a median of 0.017 (CIC) and 0.018 (ToN)
     balanced accuracy.
   - The pair-level wins for the quantum model are 10/50 and 20/90.
   - The conclusion "the best classical model stays ahead" holds on new rows in both datasets.
2. **Part of the lead does come from repeated rows.** The random forest scores 0.99–1.00 on matched rows in almost every
   task: it recognises exact repeats. The quantum readouts score lower there: ToN DoS 0.77 vs 0.999; ToN all attacks
   0.90 vs 1.00; CIC 8-class 0.83 vs 0.98.
   - The kernels and circuits give smooth decision functions, so they cannot single out one exact vector.
   - So on repeated rows the gap is larger (mean −0.047 vs −0.033 on ToN binary; −0.157 vs −0.052 on the CIC 8-class
     task), and the quantum model wins fewer pairs (5/90 vs 20/90).
3. **On new inputs the quantum models generalise at least as well as the parameter-matched MLP.**
   - CIC binary: +0.017 on new rows, 38/50, against −0.013 on repeated rows.
   - ToN binary: equal on new rows (−0.001, 41/90).
   - The matched MLP's small advantage on the P7 comparison comes from repeated rows.
4. **Contradicted rows** are near or below chance for every model (they are ambiguous by construction) and are few
   (0–10%).

**Consequence for the paper.**

- Report the gap on new rows next to the overall gap. This separates "learns the traffic" from "recognises repeated
  feature vectors".
- The overlap arises after selecting 4 features, not in the data: the cleaning removed every record shared between
  training and test.
