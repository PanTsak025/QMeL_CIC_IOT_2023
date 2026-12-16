"""
ToN-IoT (full processed network dataset, Network_dataset_1..23.csv) -> clean, de-duplicated, leakage-free pools per
attack type. The same cleaning as CIC-IoT-2023 (prepare_cic_pools.py), applied to the ToN model inputs:

  * a record = the values of the INPUT columns below (identifiers, timestamps and free text are not inputs)
  * rows whose numeric inputs are not finite numbers are dropped (the inventory found none)
  * exact duplicates of a record are kept ONCE (the earliest in file order)
  * records that appear with MORE THAN ONE type are removed entirely (their label is not defined by their inputs)
  Accounting as for CIC: copies are first collapsed per (record, type); each remaining (record, type) pair of a
  conflicting record counts as one conflict row, all other removed rows as duplicates. rows_in_conflicting_records
  also gives every raw row that belonged to a conflicting record.
  * split by content: test <=> hash % 5 == 0 (identical records can never sit on both sides; no seed, no file order)

Column decisions (each from the inventory, docs/E0_ton_inventory.md):
  identifiers, never inputs ... ts (kept in the pools for auditing only), src_ip, dst_ip, src_port, dst_port, uid
  free text, never inputs ..... dns_query, http_uri, http_user_agent, ssl_subject, ssl_issuer (protocol 4.2),
                                http_referrer (not in the documented column list; 7 non-empty rows, all URLs with
                                session tokens)
  numeric inputs (10) ......... every value parses as a number and the number is a quantity
  categorical inputs (23) ..... everything else, including numeric CODES (DNS class/type/rcode, HTTP status), whose
                                numbers name a category rather than measure an amount. "-" (= not applicable, e.g. no
                                DNS in this connection) is kept as its own category, so no value is imputed.
One-hot encoding of the categorical inputs is fitted later on training rows only (build_tasks_ton.py).

    python data/prepare_ton_pools.py dedup --data data/raw/Ton_IoT --out data/prepared/ton
    python data/prepare_ton_pools.py write --data data/raw/Ton_IoT --out data/prepared/ton
    python data/prepare_ton_pools.py verify --data data/raw/Ton_IoT --out data/prepared/ton

Outputs under --out: dedup_index.npz, reports/10-15_*.csv, pools/<type>.parquet
(all clean rows of a type: inputs + ts + label + split + hash + order_key).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inventory_ton import RECORD_IDS, list_files  # noqa: E402
from prepare_cic_pools import order_key  # noqa: E402

TYPES = ["normal", "backdoor", "ddos", "dos", "injection", "mitm", "password", "ransomware", "scanning", "xss"]
IDENTIFIERS = ["ts", "src_ip", "dst_ip", "src_port", "dst_port"] + RECORD_IDS
FREE_TEXT = ["dns_query", "http_uri", "http_user_agent", "ssl_subject", "ssl_issuer", "http_referrer"]
NUMERIC = ["duration", "src_bytes", "dst_bytes", "missed_bytes", "src_pkts", "src_ip_bytes", "dst_pkts",
           "dst_ip_bytes", "http_request_body_len", "http_response_body_len"]
CATEGORICAL = ["proto", "service", "conn_state", "dns_qclass", "dns_qtype", "dns_rcode", "dns_AA", "dns_RD", "dns_RA",
               "dns_rejected", "ssl_version", "ssl_cipher", "ssl_resumed", "ssl_established", "http_trans_depth",
               "http_method", "http_version", "http_status_code", "http_orig_mime_types", "http_resp_mime_types",
               "weird_name", "weird_addl", "weird_notice"]
INPUTS = NUMERIC + CATEGORICAL
CHUNK = 500_000


def read_chunks(path):
    """Raw text chunks with identifiers dropped where present; checks that every column is accounted for."""
    for df in pd.read_csv(path, dtype=str, keep_default_na=False, chunksize=CHUNK):
        df.columns = [c.strip() for c in df.columns]
        df = df.drop(columns=[c for c in RECORD_IDS if c in df.columns])
        unknown = set(df.columns) - set(IDENTIFIERS + FREE_TEXT + INPUTS + ["label", "type"])
        missing = set(IDENTIFIERS + FREE_TEXT + INPUTS + ["label", "type"]) - set(df.columns) - set(RECORD_IDS)
        if unknown or missing:
            raise ValueError(f"{os.path.basename(path)}: unexpected columns {sorted(unknown)}, missing {sorted(missing)}")
        yield df


def canonical(df):
    """Inputs in canonical form (numbers as float64, categories as stripped text), type, ts; and a validity mask."""
    X = pd.DataFrame({c: pd.to_numeric(df[c], errors="coerce").astype("float64") + 0.0 for c in NUMERIC})
    for c in CATEGORICAL:
        X[c] = df[c].str.strip()
    ok = np.isfinite(X[NUMERIC].to_numpy()).all(axis=1)
    typ = df["type"].str.strip().str.lower().to_numpy()
    ts = pd.to_numeric(df["ts"], errors="coerce").to_numpy("float64")
    return X, typ, ts, ok


def record_hash(X):
    return pd.util.hash_pandas_object(X[INPUTS], index=False).to_numpy(dtype=np.uint64)


def stage_dedup(a):
    rep = os.path.join(a.out, "reports"); os.makedirs(rep, exist_ok=True)
    files = list_files(a.data)
    code = {t: i for i, t in enumerate(TYPES)}
    H, L, rows_per_file, invalid = [], [], [], np.zeros(len(TYPES), int)
    t0 = time.time()
    print(f"[1/dedup] hashing {len(files)} files on {len(INPUTS)} input columns")
    for i, f in enumerate(files):
        n = 0
        for df in read_chunks(f):
            X, typ, _, ok = canonical(df)
            lab = pd.Series(typ).map(code)
            if lab.isna().any():
                raise ValueError(f"unknown type(s) {set(typ[lab.isna()])} in {f}")
            lab = lab.to_numpy(np.uint8)
            np.add.at(invalid, lab[~ok], 1)
            H.append(record_hash(X[ok])); L.append(lab[ok]); n += len(df)
        rows_per_file.append(n)
        print(f"  [{i + 1:2d}/{len(files)}] {os.path.basename(f)} ({time.time() - t0:.0f}s)")
    H, L = np.concatenate(H), np.concatenate(L)
    n = len(H)

    order = np.lexsort((L, H))                    # by record, then type; stable -> earliest occurrence first in a type
    hs, ls = H[order], L[order]
    starts = np.flatnonzero(np.r_[True, hs[1:] != hs[:-1]])
    sizes = np.diff(np.r_[starts, n])
    conflict_group = np.minimum.reduceat(ls, starts) != np.maximum.reduceat(ls, starts)
    first_in_group = order[starts]                # for a non-conflicting record: its earliest row
    keep = np.zeros(n, dtype=bool)
    keep[first_in_group[~conflict_group]] = True
    pair_first = np.r_[True, (hs[1:] != hs[:-1]) | (ls[1:] != ls[:-1])]
    conflict_unique = np.zeros(n, dtype=bool)     # one row per (record, type) inside a conflicting record
    conflict_unique[order[np.repeat(conflict_group, sizes) & pair_first]] = True

    k = len(TYPES)
    valid = np.bincount(L, minlength=k)
    kept = np.bincount(L[keep], minlength=k)
    in_conflict = np.zeros(n, dtype=bool)
    in_conflict[order] = np.repeat(conflict_group, sizes)
    conf_rows = np.bincount(L[in_conflict], minlength=k)
    conf_records = np.bincount(L[conflict_unique], minlength=k)
    test = np.bincount(L[keep & (H % np.uint64(5) == 0)], minlength=k)
    T = pd.DataFrame({"type": TYPES, "rows": valid + invalid, "invalid_rows": invalid,
                      "duplicate_rows_removed": valid - kept - conf_records, "conflict_rows_removed": conf_records,
                      "rows_in_conflicting_records": conf_rows, "clean_records": kept,
                      "clean_train": kept - test, "clean_test": test})
    T["clean_%_of_rows"] = (100 * T.clean_records / T.rows).round(2)
    T.loc[len(T)] = ["Total"] + T.drop(columns=["type", "clean_%_of_rows"]).sum().tolist() + [
        round(100 * kept.sum() / (valid.sum() + invalid.sum()), 2)]
    T.to_csv(os.path.join(rep, "10_clean_per_type.csv"), index=False)

    g_lo = np.minimum.reduceat(ls, starts)[conflict_group]
    g_hi = np.maximum.reduceat(ls, starts)[conflict_group]
    g_rows = sizes[conflict_group]
    P = pd.DataFrame({"type_a": [TYPES[i] for i in g_lo], "type_b": [TYPES[i] for i in g_hi], "rows": g_rows})
    P = P.groupby(["type_a", "type_b"]).agg(records=("rows", "size"), rows=("rows", "sum")).reset_index()
    P = P.sort_values("rows", ascending=False)
    P.to_csv(os.path.join(rep, "11_conflict_pairs.csv"), index=False)
    # (a record with 3+ types is listed under its lowest and highest type code)

    # ---- per original label: within-label duplicates and cross-label conflicts, reported SEPARATELY
    ps = np.flatnonzero(pair_first)                       # one entry per distinct (record, label) pair
    psz = np.diff(np.r_[ps, n])                           # rows of that pair (1 + its within-label copies)
    ptype = ls[ps].astype(np.int64)
    pgid = (np.cumsum(np.r_[True, hs[1:] != hs[:-1]]) - 1)[ps]          # record id of each pair
    gstart = np.flatnonzero(np.r_[True, pgid[1:] != pgid[:-1]])
    gmask = np.bitwise_or.reduceat(np.left_shift(1, ptype), gstart)      # labels present in each record (bit mask)
    pmask = gmask[pgid]                                   # record ids are 0..G-1 and every record has >= 1 pair
    cross = pmask != np.left_shift(1, ptype)                             # the record also carries another label
    cnt = lambda m, w=None: np.bincount(ptype[m], weights=None if w is None else psz[m], minlength=k).astype(int)
    allp = np.ones(len(ps), bool)
    rows_l, distinct_l = cnt(allp, 1), cnt(allp)
    D = pd.DataFrame({"label": TYPES, "valid_rows": rows_l, "distinct_records": distinct_l,
                      "within_label_duplicate_rows": rows_l - distinct_l,
                      "  of which in unambiguous records": cnt(~cross, 1) - cnt(~cross),
                      "  of which in cross-label records": cnt(cross, 1) - cnt(cross),
                      "cross_label_records": cnt(cross), "rows_in_cross_label_records": cnt(cross, 1),
                      "clean_records": cnt(~cross)})
    assert (D.clean_records.to_numpy() == kept).all() and (D.valid_rows.to_numpy() == valid).all()
    D.to_csv(os.path.join(rep, "13_per_label_duplicates_and_conflicts.csv"), index=False)
    M = pd.DataFrame(0, index=TYPES, columns=TYPES); R = M.copy()
    for u in range(k):                                    # records of label t that also occur with label u
        has_u = cross & (((pmask >> u) & 1) == 1) & (ptype != u)
        M.iloc[:, u] = cnt(has_u); R.iloc[:, u] = cnt(has_u, 1)
    M.to_csv(os.path.join(rep, "14_cross_label_records_matrix.csv"))
    R.to_csv(os.path.join(rep, "14_cross_label_rows_matrix.csv"))

    np.savez_compressed(os.path.join(a.out, "dedup_index.npz"), keep=np.packbits(keep), n=n,
                        rows_per_file=np.array(rows_per_file))
    json.dump({"files": [os.path.basename(f) for f in files], "inputs": INPUTS, "numeric": NUMERIC,
               "categorical": CATEGORICAL, "identifiers": IDENTIFIERS, "free_text": FREE_TEXT, "types": TYPES},
              open(os.path.join(a.out, "pools_meta.json"), "w"), indent=1)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(f"\n=== clean records per type (record = the {len(INPUTS)} input columns) ===\n{T.to_string(index=False)}")
    print(f"\n=== which types share records (top 15 of {len(P)} pairs) ===\n{P.head(15).to_string(index=False)}")
    print(f"\n=== per original label: within-label duplicates vs cross-label conflicts ===\n{D.to_string(index=False)}")
    print("\n=== cross-label records: row = label, column = the other label the same record also carries ===")
    print(M.to_string())
    print(f"\n({time.time() - t0:.0f}s)")


def stage_write(a):
    import pyarrow as pa
    import pyarrow.parquet as pq
    pools = os.path.join(a.out, "pools"); os.makedirs(pools, exist_ok=True)
    rep = os.path.join(a.out, "reports")
    idx = np.load(os.path.join(a.out, "dedup_index.npz"))
    keep = np.unpackbits(idx["keep"])[: int(idx["n"])].astype(bool)
    files = list_files(a.data)
    writers, counts, offset = {}, {}, 0
    t0 = time.time()
    print(f"[2/write] clean records per type -> {pools}")
    for i, f in enumerate(files):
        n_file, n_kept = 0, 0
        for df in read_chunks(f):
            X, typ, ts, ok = canonical(df)
            n_file += len(df)
            X, typ, ts = X[ok].reset_index(drop=True), typ[ok], ts[ok]
            m = keep[offset: offset + len(X)]
            offset += len(X)
            X, typ, ts = X[m].reset_index(drop=True), typ[m], ts[m]
            n_kept += len(X)
            h = record_hash(X)
            X["ts"] = ts
            X["label"] = typ
            X["split"] = np.where(h % np.uint64(5) == 0, "test", "train")
            X["hash"] = h
            X["order_key"] = order_key(h)
            for t, sub in X.groupby("label"):
                table = pa.Table.from_pandas(sub, preserve_index=False)
                if t not in writers:
                    writers[t] = pq.ParquetWriter(os.path.join(pools, f"{t}.parquet"), table.schema)
                writers[t].write_table(table.cast(writers[t].schema))
                for sp, c in sub["split"].value_counts().items():
                    counts[(t, sp)] = counts.get((t, sp), 0) + int(c)
        if n_file != idx["rows_per_file"][i]:
            raise RuntimeError(f"{f} changed since the dedup stage")
        print(f"  [{i + 1:2d}/{len(files)}] {os.path.basename(f)}: kept {n_kept:,}/{n_file:,} ({time.time() - t0:.0f}s)")
    for w in writers.values():
        w.close()
    R = pd.Series(counts).unstack().reindex(TYPES).fillna(0).astype(int)
    R["test_%"] = (100 * R["test"] / (R["train"] + R["test"])).round(2)
    R.to_csv(os.path.join(rep, "12_pools_per_type.csv"))
    print("\n" + R.to_string())


def stage_verify(a):
    """Checks that duplicate detection used exactly the intended representation (and nothing else):
    1. every raw column has exactly one role (identifier / free text / numeric input / categorical input / target)
    2. the 64-bit record hash behaves as exact equality: a second hash with an independent key must be constant
       within every group of equal first hashes (a collision would show as two second hashes in one group)
    3. what canonicalisation changes: records that differ in raw text but are equal after numbers are parsed and
       text is stripped (e.g. "0" and "0.0"), with examples; and the raw values that made rows invalid
    4. the pools: re-hashing the stored input columns gives the stored hash for every row; every hash occurs once
       across all pools and splits; test <=> hash % 5 == 0; counts equal report 10."""
    import pyarrow.parquet as pq
    from collections import Counter
    rep = os.path.join(a.out, "reports")
    files = list_files(a.data)
    roles = {**{c: "identifier (not an input)" for c in IDENTIFIERS}, **{c: "free text (not an input)" for c in FREE_TEXT},
             **{c: "numeric input" for c in NUMERIC}, **{c: "categorical input" for c in CATEGORICAL},
             "label": "target (binary)", "type": "target (attack type)"}
    raw_cols = [c.strip() for c in pd.read_csv(files[0], nrows=0).columns]
    unassigned = [c for c in raw_cols if c not in roles]
    print("[verify 1] column roles:")
    print(pd.Series({c: roles.get(c, "UNASSIGNED") for c in raw_cols}).to_string())
    print(f"  inputs used for duplicate detection: {len(INPUTS)} ({len(NUMERIC)} numeric + {len(CATEGORICAL)} "
          f"categorical); unassigned raw columns: {unassigned or 'none'}")
    if unassigned:
        raise ValueError(f"columns without a role: {unassigned}")

    print("[verify 2-3] re-reading all files ...")
    H1, H2, HR, bad = [], [], [], Counter()
    t0 = time.time()
    for f in files:
        for df in read_chunks(f):
            X, _, _, ok = canonical(df)
            for c in NUMERIC:
                x = pd.to_numeric(df[c], errors="coerce").to_numpy("float64")
                m = ~np.isfinite(x)
                if m.any():
                    bad.update({(c, v): n for v, n in df.loc[m, c].value_counts().items()})
            H1.append(record_hash(X[ok]))
            H2.append(pd.util.hash_pandas_object(X.loc[ok, INPUTS], index=False, hash_key="ToN-verify-k2-16")
                      .to_numpy(np.uint64))
            HR.append(pd.util.hash_pandas_object(df.loc[ok, INPUTS], index=False).to_numpy(np.uint64))
    H1, H2, HR = np.concatenate(H1), np.concatenate(H2), np.concatenate(HR)
    o = np.lexsort((H2, H1)); h1, h2 = H1[o], H2[o]
    st = np.flatnonzero(np.r_[True, h1[1:] != h1[:-1]])
    collisions = int((np.minimum.reduceat(h2, st) != np.maximum.reduceat(h2, st)).sum())
    print(f"  rows {len(H1):,}; distinct records (hash 1) {len(st):,}; groups whose independent second hash differs "
          f"(= collisions): {collisions}  ({time.time() - t0:.0f}s)")
    o = np.lexsort((H1, HR)); hr, h1r = HR[o], H1[o]
    st = np.flatnonzero(np.r_[True, hr[1:] != hr[:-1]])
    split_raw = int((np.minimum.reduceat(h1r, st) != np.maximum.reduceat(h1r, st)).sum())
    merged = len(st) - len(np.unique(H1))
    print(f"  distinct records in RAW text {len(st):,}; after canonicalisation {len(np.unique(H1)):,}; raw-distinct "
          f"records merged by canonicalisation: {merged:,}; raw-identical records split by it (must be 0): {split_raw}")
    if merged > 0:                                       # show what canonicalisation merged (up to 5 records)
        g = pd.DataFrame({"h1": H1, "hr": HR}).drop_duplicates()
        ex = set(g.h1[g.h1.duplicated()].head(5))
        rows = []
        for f in files:
            for df in read_chunks(f):
                X, _, _, ok = canonical(df)
                m = np.isin(record_hash(X[ok]), list(ex))
                if m.any():
                    rows.append(df.loc[ok, INPUTS][m].drop_duplicates())
            if len(rows) and len(pd.concat(rows).drop_duplicates()) >= 2 * len(ex):
                break
        E = pd.concat(rows).drop_duplicates()
        diff = [c for c in INPUTS if E[c].nunique() > 1]
        print(f"  examples of merged raw values (columns that differ: {diff}):\n{E[diff].head(10).to_string(index=False)}")
    B = pd.Series(bad).rename_axis(["column", "raw value"]).rename("rows").reset_index() if bad else pd.DataFrame()
    print(f"  raw values that made rows invalid:\n{B.to_string(index=False) if len(B) else '  none'}")

    print("[verify 4] pools ...")
    T = pd.read_csv(os.path.join(rep, "10_clean_per_type.csv")).set_index("type")
    allh, out = [], []
    for t in TYPES:
        path = os.path.join(a.out, "pools", f"{t}.parquet")
        if not os.path.exists(path):
            out.append({"type": t, "rows": 0}); continue
        d = pq.read_table(path).to_pandas()
        same = record_hash(d) == d["hash"].to_numpy(np.uint64)
        split_ok = (d["split"] == "test").to_numpy() == (d["hash"].to_numpy(np.uint64) % np.uint64(5) == 0)
        out.append({"type": t, "rows": len(d), "stored_hash_reproduced_%": round(100 * same.mean(), 4),
                    "split_rule_ok_%": round(100 * split_ok.mean(), 4), "label_ok": bool((d["label"] == t).all()),
                    "columns_ok": list(d.columns[:len(INPUTS)]) == INPUTS,
                    "matches_report_10": int(T.loc[t, "clean_records"]) == len(d)})
        allh.append(d["hash"].to_numpy(np.uint64))
    allh = np.concatenate(allh)
    V = pd.DataFrame(out)
    V.to_csv(os.path.join(rep, "15_verify_pools.csv"), index=False)
    print(V.to_string(index=False))
    print(f"  hashes across all pools: {len(allh):,}, distinct {len(np.unique(allh)):,} (must be equal: no record "
          f"in two pools or in both splits)")
    print("  one-hot encoding (task building) maps each category to its own column, so records that differ here also "
          "differ in the model input; the task builder reports any exact train/test matches that remain after global "
          "column drops.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["dedup", "write", "verify", "all"])
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="data/prepared/ton")
    a = p.parse_args()
    for f in {"dedup": [stage_dedup], "write": [stage_write], "verify": [stage_verify],
              "all": [stage_dedup, stage_write, stage_verify]}[a.stage]:
        f(a)
        print()


if __name__ == "__main__":
    main()
