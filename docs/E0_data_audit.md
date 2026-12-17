# E0 — CIC-IoT-2023 data audit (2026-12-15)

Commands: `prepare_cic_pools.py all`, then `build_tasks_cic.py --feature-set F2 F1 F3` and `--feature-set F2 --tasks Labels34`.

## Cleaning (global, stages 1–3)

| | Value | Expected |
|---|---|---|
| CSV files / features / labels | 63 / 39 / 34 | 63 / 39 / 34 |
| Rows in the files | 45,019,243 | — |
| Rows with a label | 45,019,234 | 45,019,234 |
| Rows with NaN/inf features | 1,000 (9 of them also without a label) | 991 among labelled rows |
| Exact duplicates removed | 24,013,003 (53.34%) | 53.3% |
| Label-conflict rows removed | 1,152,528 | 1,152,528 |
| **Clean rows** | **19,852,712** | **19,852,712** |
| Test share (hash % 5 == 0) | 19.94–20.08% per family | ≈ 20% |

Largest label conflicts: DDoS vs DoS floods (TCP 168,771; UDP 118,048; SYN 108,894 and 53,768 vectors).

## Global preprocessing

Rows: the first 50,000 training rows of every family (BruteForce 9,501, Web 15,886: all available), validation rows of
every task excluded; 325,387 rows.

| Feature set | Excluded by the set | Removed as redundant (Spearman \|ρ\| ≥ 0.999) | Eligible features |
|---|---|---|---|
| F1 | — | fin_count, rst_count, IPv, LLC, Tot size, Variance (7 pairs: fin_flag/fin_count, rst_flag/rst_count, ARP/IPv, ARP/LLC, IPv/LLC, AVG/Tot size, Std/Variance) | **33** |
| F2 (primary) | Number, Tot sum | same | **31** |
| F3 | + Time_To_Live, HTTPS, IAT | same | **28** |

The 33 features of F1 and the 7 redundant pairs match the earlier conference pipeline.

## Screening: single-feature stumps (fit on candidates, macro-F1 on validation; flag ≥ 0.90)

- **Non-flood tasks** (Recon, Spoofing, BruteForce, Web, all-attacks, 8-class): **no feature is flagged** in any feature set.
  Highest values: HTTPS 0.791 (all-attacks), 0.755 (Recon); Header_Length 0.758 (all-attacks); Max 0.692 (Spoofing);
  SSH 0.619 (BruteForce); HTTPS 0.697 (Web).
  → By the pre-registered rule, no environment-sensitive feature is removed from F2. Time_To_Live and HTTPS are among the
  top-4 mRMR features of Recon, Spoofing, BruteForce, Web and 8-class, so the F3 sensitivity analysis (E2) matters.
- **Flood tasks** (DDoS, DoS, Mirai): `Number` alone gives 1.000 / 1.000 / 0.999 (F1). **Without it (F2) they remain almost
  separable by one feature:** HTTPS 0.950 / 0.948 / 0.971, Header_Length 0.924 / 0.913 / 0.993, ack_flag_number
  0.903 / 0.966 / 0.991, TCP 0.992 (Mirai).
  → The flood tasks are reported as the **ceiling group** (PROTOCOL 4.1), also in F2 and F3.

## Labels34

Seven rare labels have fewer than 6,000 training rows: RECON-PINGSWEEP, BACKDOOR_MALWARE, BROWSERHIJACKING,
COMMANDINJECTION, SQLINJECTION, UPLOADING_ATTACK (940 training rows), XSS. With the default slices (validation 500,
selection 5,000) they get **no training candidates**. Labels34 is therefore built with validation 100 and selection 500
per label (UPLOADING_ATTACK: 340 candidates). Its test sets are smaller for these labels (UPLOADING_ATTACK 256,
RECON-PINGSWEEP 399, BACKDOOR_MALWARE 616, XSS 723, SQLINJECTION 972).
