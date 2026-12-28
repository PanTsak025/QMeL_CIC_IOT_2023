"""
ToN-IoT, step 1: a read-only inventory of the full processed NETWORK dataset (Network_dataset_*.csv).

Nothing is cleaned, dropped or decided here. The script only measures, so that every later cleaning and
feature decision for ToN-IoT is taken from evidence (as E0 did for CIC-IoT-2023), not assumed.

Every value is read as raw text, so placeholders such as "-" or "" are counted exactly as they appear in the files.

What it reports (printed, and saved under --out/reports/):
  ton_00_files.csv          rows per file and the attack types each file contains (the files follow capture time)
  ton_01_columns.csv        per column: missing markers ("-", "", NaN-like text), distinct values (counted up to
                            --max-distinct), share of values that parse as numbers, min / max of the numeric ones
  ton_02_top_values.csv     the 15 most frequent values of every column with at most 200 distinct values
  ton_03_types.csv          rows per (label, type); label 0 should mean type "normal" and 1 an attack
  ton_04_time.csv           first and last timestamp (ts) of each type: attacks recorded in separate time windows
                            would let time-related features act as shortcuts
  ton_05_duplicates.csv     exact duplicates and label conflicts under three definitions of "the same record":
                              all_columns      every column identical (true copies)
                              no_ts            every column except ts
                              no_ts_ip_port    every column except ts, src_ip, dst_ip, src_port, dst_port
                                               (the protocol already excludes these from the model inputs)
                            a "conflict" is a record that appears with more than one type
  meta.json                 the column list, the expected-column check and the totals

    python data/inventory_ton.py --data <folder with Network_dataset_*.csv> --out data/prepared/ton

Memory: about 3 x 8 bytes per row for the hashes (~0.6 GB for 22 M rows). Duplicates are found with 64-bit
content hashes; with ~2e7 rows the chance of any accidental collision is about 1e-5.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import time
from collections import Counter

import numpy as np
import pandas as pd

# Column names as given in the ToN-IoT network dataset description. They are NOT assumed: the script compares them
# with the files and reports any difference.
EXPECTED_COLUMNS = [
    "ts", "src_ip", "src_port", "dst_ip", "dst_port", "proto", "service", "duration", "src_bytes", "dst_bytes",
    "conn_state", "missed_bytes", "src_pkts", "src_ip_bytes", "dst_pkts", "dst_ip_bytes", "dns_query", "dns_qclass",
    "dns_qtype", "dns_rcode", "dns_AA", "dns_RD", "dns_RA", "dns_rejected", "ssl_version", "ssl_cipher",
    "ssl_resumed", "ssl_established", "ssl_subject", "ssl_issuer", "http_trans_depth", "http_method", "http_uri",
    "http_version", "http_request_body_len", "http_response_body_len", "http_status_code", "http_user_agent",
    "http_orig_mime_types", "http_resp_mime_types", "weird_name", "weird_addl", "weird_notice", "label", "type"]
EXPECTED_TYPES = ["normal", "backdoor", "ddos", "dos", "injection", "mitm", "password", "ransomware", "scanning",
                  "xss"]
ID_COLUMNS = ["ts", "src_ip", "dst_ip", "src_port", "dst_port"]
# Per-connection identifiers that only some files carry (found in the first run: Network_dataset_6 has "uid", the
# connection id Zeek gives every record). They identify a record, never describe it, so they are never a model input,
# and they would make every row look distinct in the duplicate check. They are dropped wherever present, and the
# files that had them are reported.
RECORD_IDS = ["uid"]
MISSING_MARKERS = ["-", "", "nan", "NaN", "null", "NULL", "none", "None", "?"]


def list_files(folder):
    files = glob.glob(os.path.join(folder, "*.csv"))
    if not files:
        raise FileNotFoundError(f"no CSV files in {folder}")
    num = lambda p: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", os.path.basename(p))]
    return sorted(files, key=num)            # Network_dataset_2 before Network_dataset_10


def row_hash(df):
    return pd.util.hash_pandas_object(df, index=False).to_numpy(dtype=np.uint64)


def duplicate_report(h, t, type_names):
    """h: row hashes, t: type codes. Returns totals and per-type counts of copies and conflicts."""
    order = np.lexsort((t, h))
    hs, ts_ = h[order], t[order]
    new_rec = np.r_[True, hs[1:] != hs[:-1]]                       # first row of each distinct record
    rec_id = np.cumsum(new_rec) - 1
    new_pair = np.r_[True, (hs[1:] != hs[:-1]) | (ts_[1:] != ts_[:-1])]
    types_per_rec = np.bincount(rec_id[new_pair])                   # distinct types per record
    conflict_row = types_per_rec[rec_id] > 1
    out = {"rows": len(h), "distinct_records": int(new_rec.sum()),
           "duplicate_rows": int(len(h) - new_rec.sum()),
           "conflict_records": int((types_per_rec > 1).sum()), "rows_in_conflict_records": int(conflict_row.sum())}
    per_type = {}
    for k, name in enumerate(type_names):
        m = ts_ == k
        per_type[name] = {"rows": int(m.sum()), "distinct": int((new_pair & m).sum()),
                          "rows_in_conflicts": int((conflict_row & m).sum())}
    return out, per_type


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with the Network_dataset_*.csv files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=int, default=500_000)
    ap.add_argument("--max-distinct", type=int, default=100_000,
                    help="stop counting a column's distinct values beyond this (reported as '>N')")
    a = ap.parse_args()
    rep = os.path.join(a.out, "reports"); os.makedirs(rep, exist_ok=True)
    files = list_files(a.data)
    print(f"[ToN inventory] {len(files)} CSV files in {a.data}")

    columns, counters, capped = None, {}, set()
    n_missing, n_numeric, vmin, vmax = Counter(), Counter(), {}, {}
    per_file, type_label, tmin, tmax = [], Counter(), {}, {}
    H = {"all_columns": [], "no_ts": [], "no_ts_ip_port": []}
    T, type_code = [], {}
    t0 = time.time()
    for fi, f in enumerate(files):
        rows_file, types_file, dropped_file, order_differs = 0, Counter(), set(), False
        for df in pd.read_csv(f, dtype=str, keep_default_na=False, chunksize=a.chunk):
            df.columns = [c.strip() for c in df.columns]
            ids = [c for c in RECORD_IDS if c in df.columns]
            if ids:
                df = df.drop(columns=ids)
                dropped_file.update(ids)
            if columns is None:
                columns = list(df.columns)
            elif set(df.columns) != set(columns):            # any OTHER difference still stops the run
                raise ValueError(f"{os.path.basename(f)} has different columns from the first file: "
                                 f"{sorted(set(df.columns) ^ set(columns))}")
            elif list(df.columns) != columns:
                order_differs = True
                df = df[columns]                              # same columns in another order: align them
            rows_file += len(df)
            typ = df["type"].str.strip().str.lower()
            types_file.update(typ.value_counts().to_dict())
            type_label.update(zip(df["label"].str.strip(), typ))
            for c in columns:                                       # per-column statistics on the raw text
                s = df[c]
                n_missing[c] += int(s.str.strip().isin(MISSING_MARKERS).sum())
                x = pd.to_numeric(s, errors="coerce")
                ok = x.notna() & np.isfinite(x)
                n_numeric[c] += int(ok.sum())
                if ok.any():
                    vmin[c] = min(vmin.get(c, np.inf), float(x[ok].min()))
                    vmax[c] = max(vmax.get(c, -np.inf), float(x[ok].max()))
                if c not in capped:
                    counters.setdefault(c, Counter()).update(s.value_counts().to_dict())
                    if len(counters[c]) > a.max_distinct:
                        capped.add(c); counters[c] = Counter()      # too many values: stop tracking this column
            ts = pd.to_numeric(df["ts"], errors="coerce")
            for name, g in ts.groupby(typ):
                if g.notna().any():
                    tmin[name] = min(tmin.get(name, np.inf), float(g.min()))
                    tmax[name] = max(tmax.get(name, -np.inf), float(g.max()))
            for name in typ.unique():
                type_code.setdefault(name, len(type_code))
            T.append(typ.map(type_code).to_numpy(np.int16))
            H["all_columns"].append(row_hash(df.drop(columns=["label", "type"])))
            H["no_ts"].append(row_hash(df.drop(columns=["label", "type", "ts"])))
            H["no_ts_ip_port"].append(row_hash(df.drop(columns=["label", "type"] + ID_COLUMNS)))
        per_file.append({"file": os.path.basename(f), "rows": rows_file,
                         "dropped_ids": "+".join(sorted(dropped_file)) or "-",
                         "column_order_differs": order_differs,
                         **{k: types_file.get(k, 0) for k in sorted(types_file)}})
        print(f"  {fi + 1}/{len(files)} {os.path.basename(f)}: {rows_file:,} rows  ({time.time() - t0:.0f} s)")

    total = sum(p["rows"] for p in per_file)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)

    F = pd.DataFrame(per_file).fillna(0)
    counts = [c for c in F.columns if c not in ("file", "dropped_ids", "column_order_differs")]
    F[counts] = F[counts].astype("int64")
    F.to_csv(os.path.join(rep, "ton_00_files.csv"), index=False)
    print(f"\n=== rows per file and type (total {total:,}) ===\n{F.to_string(index=False)}")

    missing_cols = [c for c in EXPECTED_COLUMNS if c not in columns]
    extra_cols = [c for c in columns if c not in EXPECTED_COLUMNS]
    print(f"\n=== columns: {len(columns)} found; missing vs expected: {missing_cols or 'none'}; "
          f"not in the expected list: {extra_cols or 'none'}")
    C = pd.DataFrame([{"column": c,
                       "distinct": f">{a.max_distinct}" if c in capped else len(counters[c]),
                       "missing_%": round(100 * n_missing[c] / total, 2),
                       "numeric_%": round(100 * n_numeric[c] / total, 2),
                       "min": vmin.get(c), "max": vmax.get(c)} for c in columns])
    C.to_csv(os.path.join(rep, "ton_01_columns.csv"), index=False)
    print(f"\n=== per column (missing = {MISSING_MARKERS}) ===\n{C.to_string(index=False)}")

    top = []
    for c in columns:
        if c not in capped and len(counters[c]) <= 200:
            for v, n in counters[c].most_common(15):
                top.append({"column": c, "value": v, "rows": n, "%": round(100 * n / total, 3)})
    P = pd.DataFrame(top)
    P.to_csv(os.path.join(rep, "ton_02_top_values.csv"), index=False)
    print("\n=== most frequent values of low-cardinality columns (top 5 shown; 15 in the file) ===")
    print(P.groupby("column").head(5).to_string(index=False))

    L = pd.Series(type_label).rename_axis(["label", "type"]).rename("rows").reset_index()
    L.to_csv(os.path.join(rep, "ton_03_types.csv"), index=False)
    unexpected = sorted(set(L.type) - set(EXPECTED_TYPES))
    print(f"\n=== rows per (label, type); types not in the expected list: {unexpected or 'none'} ===")
    print(L.sort_values(["label", "type"]).to_string(index=False))

    tm = pd.DataFrame({"first_ts": tmin, "last_ts": tmax})
    tm["first_utc"] = pd.to_datetime(tm.first_ts, unit="s", errors="coerce")
    tm["last_utc"] = pd.to_datetime(tm.last_ts, unit="s", errors="coerce")
    tm.to_csv(os.path.join(rep, "ton_04_time.csv"))
    print(f"\n=== time range of each type (ts read as Unix seconds) ===\n{tm.to_string()}")

    names = sorted(type_code, key=type_code.get)
    T = np.concatenate(T)
    rows, summary = [], {}
    for k in H:
        tot, per = duplicate_report(np.concatenate(H[k]), T, names)
        summary[k] = tot
        rows += [{"definition": k, "type": n, **v} for n, v in per.items()]
        H[k] = None
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(rep, "ton_05_duplicates.csv"), index=False)
    print("\n=== duplicates and label conflicts ===")
    print(pd.DataFrame(summary).T.to_string())
    print("\nper type (distinct = distinct records of that type; rows_in_conflicts = rows whose record also "
          "appears with another type):")
    print(D.pivot_table(index="type", columns="definition", values=["rows", "distinct", "rows_in_conflicts"],
                        aggfunc="first").to_string())

    meta = {"files": [os.path.basename(f) for f in files], "rows": total, "columns": columns,
            "missing_vs_expected": missing_cols, "not_in_expected": extra_cols, "types": names,
            "duplicates": summary, "seconds": round(time.time() - t0)}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(f"\nsaved in {rep} and {os.path.join(a.out, 'meta.json')} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
