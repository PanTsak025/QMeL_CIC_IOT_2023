# E0 (ToN-IoT part 1) — inventory of the full processed network dataset (2026-12-16)

Script: `data/inventory_ton.py` (read-only; raw text, nothing dropped). Reports: `data/prepared/ton/reports/ton_00–05`.

## What the files contain

- **23 files, 22,339,021 rows** (22 × 1,000,000 + 339,021).
- **46 columns**: the 45 documented ones plus `http_referrer`.
- **`uid` in one file only**: `Network_dataset_6.csv` also has `uid`, Zeek's connection id. It is dropped wherever present.
- **Labels are consistent**: label 0 ⇔ `normal` (796,380 rows); label 1 ⇔ one of 9 attack types. No unknown type.
- **Missing values**: the only missing marker is `-` ("not applicable", e.g. no DNS in the connection). Numeric
  quantities are present in all but **869 normal rows (0.004%)**. Those rows have a non-number in a numeric input; the
  inventory rounded this to 100% numeric. As in CIC (NaN/inf), these rows are dropped.

## Time: each attack type was recorded in its own window

| Type | First | Last |
|---|---|---|
| normal | 2019-04-02 09:45 | 2019-04-29 14:45 (whole period) |
| scanning | 04-23 12:10 | 04-24 09:22 |
| dos | 04-24 18:13 | 04-25 02:50 |
| injection | 04-25 05:49 | 04-25 10:14 |
| ddos | 04-25 14:48 | 04-26 07:33 |
| password | 04-26 13:45 | 04-27 03:47 |
| xss | 04-27 04:54 | 04-27 12:40 |
| ransomware | 04-28 03:49 | 04-28 06:05 |
| backdoor | 04-28 07:29 | 04-29 09:45 |
| mitm | 04-29 12:20 | 04-29 14:45 |

- **The windows do not overlap.** The files follow capture time: file 1 has 209 k normal rows from before the first attack.
- **Consequence:** the timestamp alone identifies the attack type, so it must never be an input (protocol 4.2 already
  excludes it).
- **What remains:** normal traffic covers the whole month, while each attack covers about one day. Background conditions of
  that day could still differ. This is a limitation to state. It could be checked later by testing on normal rows from the
  attack's own window.

## Duplicates and conflicts (raw text, three definitions of "the same record")

| Definition | Distinct records | Duplicate rows | Records with >1 type | Rows in such records |
|---|---|---|---|---|
| all columns | 20,547,050 | 1,791,971 | 0 | 0 |
| all but ts | 19,882,947 | 2,456,074 | 41 | 105 |
| all but ts, IPs, ports | 6,803,157 | 15,535,864 | 33,605 | **11,364,367 (51%)** |

- **Most rows differ only in identifiers.** Once ts, IPs and ports are removed (they are not inputs), 70% of the rows are
  copies of another row.
- **Half of all rows belong to a record that also appears with another type.** Many rows of an attack look exactly like
  other traffic: dos 3.21 M of 3.38 M, scanning 5.68 M of 7.14 M, backdoor 0.51 M of 0.51 M, ransomware 69 k of 73 k.
- **Why:** a rejected or unanswered connection with no payload looks the same whatever its intent. Such a record cannot be
  labelled from its inputs.
- **Very few distinct records in some types:** ransomware **322** distinct records (72,805 rows), backdoor 12,901,
  mitm 1,039.

## Decisions taken from this inventory (implemented in `data/prepare_ton_pools.py`)

| Decision | Reason (evidence above) |
|---|---|
| **Inputs exclude ts, src_ip, dst_ip, src_port, dst_port, uid** | identifiers (protocol 4.2); ts identifies the attack window |
| **Inputs exclude dns_query, http_uri, http_user_agent, ssl_subject, ssl_issuer** | free text (protocol 4.2). They also name the lab: user agent "Mozilla/5.0 (Hydra)" is the attack tool; the SSL subject "Security Shepherd / OWASP" is the lab's target server |
| **Inputs exclude http_referrer** | not in the documented columns; 7 non-empty rows, all URLs of the lab's DVWA server with session tokens |
| **10 numeric inputs**: duration, src/dst_bytes, missed_bytes, src/dst_pkts, src/dst_ip_bytes, http_request/response_body_len | every value is a number and the number measures an amount |
| **23 categorical inputs**, including dns_qclass, dns_qtype, dns_rcode, http_status_code, http_trans_depth, weird_addl | codes name a category (DNS type 28 is not "more" than type 1); columns with `-` cannot be numeric without imputation |
| **`-` kept as its own category** | it means "not applicable", not "unknown"; no value is invented |
| **Same cleaning as CIC on the 33 inputs**: copies kept once, records with >1 type removed, test ⇔ hash % 5 = 0 | protocol 4.2 ("same cleaning as CIC"); a copy split across train and test would leak |
| **One-hot encoding later, fitted on training rows only** | protocol 4.2 |

## Cleaning result (`data/prepare_ton_pools.py`, reports 10–12)

| Type | Raw rows | Duplicates removed | Conflict rows removed | Clean records | Train | Test | Clean % |
|---|---|---|---|---|---|---|---|
| normal | 796,380 | 494,428 | 981 | 300,102 | 240,221 | 59,881 | 37.7 |
| backdoor | 508,116 | 495,215 | 11,757 | **1,144** | 906 | 238 | 0.2 |
| ddos | 6,165,008 | 2,953,102 | 14,427 | 3,197,479 | 2,557,858 | 639,621 | 51.9 |
| dos | 3,375,328 | 3,280,362 | 4,815 | 90,151 | 72,281 | 17,870 | 2.7 |
| injection | 452,659 | 7,371 | 6,908 | 438,380 | 350,997 | 87,383 | 96.9 |
| mitm | 1,052 | 13 | 45 | **994** | 790 | 204 | 94.5 |
| password | 1,718,568 | 950,882 | 8,587 | 759,099 | 607,310 | 151,789 | 44.2 |
| ransomware | 72,805 | 72,483 | 231 | **91** | 73 | 18 | 0.1 |
| scanning | 7,140,161 | 6,707,140 | 15,108 | 417,913 | 333,981 | 83,932 | 5.9 |
| xss | 2,108,944 | 542,282 | 7,770 | 1,558,892 | 1,247,209 | 311,683 | 73.9 |
| **Total** | 22,339,021 | 15,503,278 | 70,629 | **6,764,245** | 5,411,626 | 1,352,619 | 30.3 |

(869 invalid normal rows included in the raw count. Accounting as for CIC: copies are first collapsed per (record, type);
each (record, type) pair of a conflicting record is one conflict row; the rest of the removed rows are duplicates.)

- **Only 30% of the rows are distinct, unambiguous records.** Scanning and DoS are mostly repeats (6% and 3% kept).
- **Backdoor traffic looks like scanning.** 11,642 records are shared by backdoor and scanning (1.10 M rows); 99.8% of the
  backdoor rows are in such records.
- **Ransomware traffic looks like normal traffic** (202 shared records, 26,854 rows) and is otherwise highly repetitive:
  91 clean records are left.
- **The largest overlaps** are ddos–scanning (4.07 M rows), ddos–dos (1.99 M), normal–scanning (1.92 M) and normal–xss
  (1.17 M). These are records whose type cannot be read from the inputs.
- **The split works:** test is 19.8–20.8% of every type.

## Task decisions (PROTOCOL v1.3, Section 0)

- **Ransomware is excluded from the predictive benchmark**; its cleaning statistics stay above.
- **Tasks:** 8 binary tasks (vs normal), all attacks vs normal (equal shares of the 8 types), and a 9-class task (`Types9`).
- **Rare classes:**
  - Backdoor and MITM tasks (and `Types9`) use 100 validation and 300 selection rows per class. Backdoor keeps 506
    candidates and MITM 390.
  - 200 training rows per class are drawn independently per seed and shared by all arms of that seed.
  - Their tests use all held-out rows: 238 and 204.
- **No oversampling.** The 9-class learning curve stops at 200 rows per class.
- **Unchanged preprocessing levels:** global rule, per-task mRMR, training-subset scaling.

## Per-label duplicates and conflicts (reports 13–14)

| Label | Valid rows | Distinct records | Within-label duplicate rows (in unambiguous / cross-label records) | Cross-label records | Rows in them | Clean |
|---|---|---|---|---|---|---|
| normal | 795,511 | 301,083 | 494,428 (332,382 / 162,046) | 981 | 163,027 | 300,102 |
| backdoor | 508,116 | 12,901 | 495,215 (130 / 495,085) | 11,757 | 506,842 | 1,144 |
| ddos | 6,165,008 | 3,211,906 | 2,953,102 (1,660,097 / 1,293,005) | 14,427 | 1,307,432 | 3,197,479 |
| dos | 3,375,328 | 94,966 | 3,280,362 (75,164 / 3,205,198) | 4,815 | 3,210,013 | 90,151 |
| injection | 452,659 | 445,288 | 7,371 (1,817 / 5,554) | 6,908 | 12,462 | 438,380 |
| mitm | 1,052 | 1,039 | 13 (11 / 2) | 45 | 47 | 994 |
| password | 1,718,568 | 767,686 | 950,882 (768,288 / 182,594) | 8,587 | 191,181 | 759,099 |
| ransomware | 72,805 | 322 | 72,483 (3,455 / 69,028) | 231 | 69,259 | 91 |
| scanning | 7,140,161 | 433,021 | 6,707,140 (1,042,922 / 5,664,218) | 15,108 | 5,679,326 | 417,913 |
| xss | 2,108,944 | 1,566,662 | 542,282 (311,800 / 230,482) | 7,770 | 238,252 | 1,558,892 |

- **Within-label duplicates are the larger effect overall** (15.5 M rows). For DoS, backdoor, ransomware and scanning
  they sit mostly in cross-label records: the most repeated records are the ambiguous ones.
- **Cross-label conflicts:**
  - 33,671 records carry more than one label (70,629 record–label pairs).
  - Backdoor shares 11,644 of its 12,901 distinct records with scanning.
  - Ransomware shares 227 of its 322 with normal.
- **The label × label matrix** (report 14) is symmetric. Its row sums can exceed the cross-label count, because one
  record can carry three or more labels.

## Verification of the duplicate-detection representation (verify stage, report 15)

- **Column roles:** all 46 raw columns have exactly one role. 33 inputs (10 numeric + 23 categorical) define a record.
- **Fingerprint = exact equality:** 22,338,152 valid rows; 6,797,916 distinct records. An independent second fingerprint
  agrees in every group, so there are **0 collisions**.
- **Canonicalisation changed nothing:** the raw text is already uniform (6,797,916 distinct records before and after).
- **Invalid rows:** all 869 have `src_bytes = "0.0.0.0"`, an IP address in a byte-count column. These are malformed rows
  (shifted fields), which justifies dropping them.
- **Clean files (pools):** 100% of stored fingerprints reproduced; split rule 100%; counts equal report 10. The
  6,764,245 fingerprints are all distinct, so no record is in two pools or in both splits.

## Task building (`build_tasks_ton.py`)

- **Global rule:** 350,696 training rows (backdoor 406 and MITM 290 after the validation rows are excluded). 10 numeric
  + 148 one-hot columns: 0 constant, 14 redundant (|ρ| ≥ 0.999), **144 eligible**. log1p on all 10 numeric inputs. No
  negative values.
- **Slices as decided.** Backdoor has 506 candidates and 238 test rows; MITM 390 and 204. The all-attacks class has
  15,320 candidates. **[corrected v1.6]** The shares are equal only as a target (2,500 per type): backdoor (218) and
  MITM (102) cannot fill theirs, so an unstratified 200-row draw contains about 2.9 backdoor and 1.3 MITM rows.
  Corrected in E14; see `docs/METHODOLOGICAL_REVIEW.md` A.2.
- **No exact matches:** in every task, 0 test rows equal a candidate row in the 144 eligible features. The column drops
  merged no records across the split.
- **Screening: no feature reaches 0.90 alone in any task.** Highest values:
  - duration 0.898 (DDoS);
  - conn_state=REJ 0.883 (backdoor) and 0.778 (scanning);
  - src_bytes 0.865 (XSS) and 0.825 (injection);
  - dst_pkts 0.841 (password);
  - conn_state=S3 0.812 (DDoS);
  - src_bytes 0.791 (DoS).

  These are unweighted stumps. For MITM (390 vs 20,000 candidates) the unweighted stump only predicted the majority
  class (0.333); the class-balanced value is 0.775 (see the ceiling section). By the pre-registered rule no ToN feature
  is flagged, so F2 is all 33 inputs and no ToN sensitivity set is needed.
- **Top-4 mRMR features** are mostly byte counts (src/dst bytes and IP bytes), plus `conn_state=REJ` for backdoor and
  scanning.

## Ceiling group and ToN-4 (PROTOCOL v1.4)

- **Rule:** the best single-feature stump ≥ 0.90 on validation, unrounded, fit with balanced class weights. It is the
  same rule as for CIC, run by `analysis/ceiling.py`.
- **Why balanced weights:** the screening above is unweighted. With 390 MITM against 20,000 normal candidates, MITM
  scored 0.333 ("predict normal everywhere"). With balanced weights MITM scores 0.775. Every balanced task is unchanged,
  and backdoor is unchanged too (0.883).
- **ToN has no ceiling group.** All 10 tasks are comparison tasks.
- **DDoS (0.898) is a near-threshold case.** Aggregate binary comparisons are also reported without it.
- **ToN-4:** DDoS, XSS, Password, Types9.
- **Binary and multiclass are analysed separately.**
