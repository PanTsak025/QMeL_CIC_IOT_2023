# E16 — temporal robustness (ToN-IoT; PROTOCOL v1.6, §0.3)

> **NOT RUN (decision of 2026-12-28).** Neither the feasibility audit nor E16 was run. The evaluation was closed with E17.
> The missing temporal test is stated as a limitation in `FINAL_RESULTS.md`; no temporal claim is made. The design below is
> kept as a record.

**Status: feasibility audit implemented and tested on synthetic data; real-data audit not run.** No model is trained
before the audit's eligibility decision. If no type is eligible, or the partitions do not differ in a meaningful way,
E16 stops and this document records the limitation.

## Feasibility audit (`analysis/temporal_audit.py`, data only)

1. **Per type:** clean records, first and last timestamp, span, capture days, raw rows per capture file, and whether
   the pool order (file order) is chronological.
2. **A global chronological split** (cutoffs at the 60% and 80% time quantiles of all records): which types would be
   missing from a partition. The ToN attack types were recorded in separate windows, so this is expected to be
   invalid.
3. **Within-type chronological partitions:** train 60% | gap 1% | validation 19% | gap 1% | test 19% of each type's
   clean records by timestamp, with counts and time ranges.
4. **Contemporaneous normal traffic:** normal records inside each partition's time window.
5. **Repeated records across time** (raw pass). The clean pools keep each record's earliest occurrence. The audit
   checks that this equals its earliest timestamp, and counts training records that recur in the later windows
   (first-occurrence deduplication removes them from the later partition).
6. **Eligibility,** by the pre-registered counts only:
   - attack: ≥ 500 training, ≥ 100 validation, ≥ 200 test records;
   - benign rows are contemporaneous where the attack window holds ≥ 500 / 100 / 2,000 normal records; otherwise the
     normal traffic's own chronological split is used, flagged as non-contemporaneous;
   - lower false-alarm targets only where the benign evaluation half has ≥ 10/f rows;
   - at most 4 types, chosen by the most clean records.
7. **Distribution change** between the training and test partitions (KS per numeric input, total variation distance
   per categorical input), against a random split of the same records. This shows whether time actually changes the
   data.

## Experiment (only if the audit allows it)

- **Models:** A1, A7, A2, A8, A3, A12, A11, RBF-mean, RBF-SVM, RF.
- **Settings:** 4 qubits, 200 rows per class, 5 seeds; E3's optimisation, grids and selection rules.
- **Preprocessing refitted on the training partition only:** constant and redundant columns, one-hot vocabulary,
  log1p, feature ranking, scaling.
- **Reference:** a matched random split of the same eligible records with the same partition sizes.
- **Wording:** descriptive. No claim of deployment generalisation, transfer or zero-day detection.

## Results — none (not run)
