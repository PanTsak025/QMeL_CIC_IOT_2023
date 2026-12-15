"""
CIC-IoT-2023 (merged CSV release, 63 files) -> clean, de-duplicated, leakage-free pools per family.

Stages 1-3 of the Study 1 pilot pipeline, unchanged. On the merged CSV release they give
(45,019,234 raw rows; 53.3% duplicates; 1,152,528 label-conflict rows; 19,852,712 clean rows):
  * drop rows with NaN / +-inf
  * hash every row's features (cast to float64) with a 64-bit hash; exact duplicates are kept ONCE
  * feature vectors that appear with MORE THAN ONE label are removed entirely
  * split by content: test <=> hash % 5 == 0 (identical rows can never sit on both sides; no seed, no file order)
Task building (feature sets, selection pool, test sets) is in build_tasks_cic.py.

    python data/prepare_cic_pools.py inventory --data <folder with the 63 CSVs> --out data/prepared/cic
    python data/prepare_cic_pools.py dedup     --data <...> --out data/prepared/cic
    python data/prepare_cic_pools.py write     --data <...> --out data/prepared/cic

Outputs under --out: meta.json, dedup_index.npz, reports/01-03_*.csv, pools/<Family>.parquet
(all clean rows of a family + label, split, hash, order_key).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import time

import numpy as np
import pandas as pd

FAMILIES = ["Benign", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "BruteForce", "Web"]
WINDOW_ARTEFACTS = ["Number", "Tot sum"]          # encode the 10- vs 100-packet window, not behaviour
EXPECTED = {   # counts this cleaning gives on the merged CSV release (checked in the pilot)
    "raw": 45_019_234, "duplicate_share": 0.533, "conflicts": 1_152_528, "clean": 19_852_712}


# ----------------------------------------------------------------------------------- helpers
def family_of(label: str) -> str | None:
    """Map one of the 34 original labels to one of 8 families (robust to case / separators)."""
    s = re.sub(r"[^a-z]", "", str(label).lower())
    if "benign" in s:
        return "Benign"
    if s.startswith("ddos"):
        return "DDoS"
    if s.startswith("dos"):
        return "DoS"
    if s.startswith("mirai"):
        return "Mirai"
    if s.startswith("recon") or "vulnerabilityscan" in s:
        return "Recon"
    if "spoofing" in s:
        return "Spoofing"
    if "bruteforce" in s:
        return "BruteForce"
    if any(k in s for k in ("sqlinjection", "xss", "uploadingattack", "commandinjection",
                            "backdoormalware", "browserhijacking")):
        return "Web"
    return None


def list_files(data_dir: str) -> list[str]:
    files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not files:
        raise FileNotFoundError(f"no CSV files in {data_dir}")
    return files


def read_csv(path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path, engine="pyarrow")
    except Exception:
        return pd.read_csv(path, low_memory=False)


def label_column(df: pd.DataFrame) -> str:
    for c in df.columns:
        if c.strip().lower() == "label":
            return c
    raise KeyError(f"no label column in {list(df.columns)[:5]}...")


def split_valid(df: pd.DataFrame, feats: list[str]):
    """Return (float64 feature matrix, label array) for rows without NaN/inf, plus #invalid."""
    X = df[feats].to_numpy(dtype="float64", copy=True)
    ok = np.isfinite(X).all(axis=1)
    lab = df[label_column(df)].astype(str).to_numpy()
    return X[ok], lab[ok], int((~ok).sum())


def row_hash(X: np.ndarray) -> np.ndarray:
    """64-bit content hash of each float64 row (identical rows -> identical hash)."""
    X = X + 0.0  # turns -0.0 into 0.0 so they hash identically
    return pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy(dtype=np.uint64)


def order_key(h: np.ndarray) -> np.ndarray:
    """Second, decorrelated hash used to draw rows in a content-defined order (splitmix64 finaliser)."""
    with np.errstate(over="ignore"):
        k = h ^ (h >> np.uint64(33))
        k = k * np.uint64(0xFF51AFD7ED558CCD)
        k = k ^ (k >> np.uint64(33))
        k = k * np.uint64(0xC4CEB9FE1A85EC53)
        k = k ^ (k >> np.uint64(33))
    return k


def out_paths(out: str):
    p = {k: os.path.join(out, k) for k in ("reports", "pools", "tasks")}
    for d in p.values():
        os.makedirs(d, exist_ok=True)
    return p


def load_meta(out: str) -> dict:
    path = os.path.join(out, "meta.json")
    if not os.path.exists(path):
        raise FileNotFoundError("run the `inventory` stage first")
    return json.load(open(path))


# ----------------------------------------------------------------------------------- stage 1
def stage_inventory(args):
    P = out_paths(args.out)
    files = list_files(args.data)
    print(f"[1/inventory] {len(files)} CSV files in {args.data}")
    feats, label_counts, per_file, invalid_total = None, {}, [], 0
    t0 = time.time()
    for i, f in enumerate(files):
        df = read_csv(f)
        lc = label_column(df)
        cols = [c for c in df.columns if c != lc]
        if feats is None:
            feats = cols
            non_numeric = [c for c in feats if not pd.api.types.is_numeric_dtype(df[c])]
            if non_numeric:
                raise ValueError(f"non-numeric feature columns: {non_numeric}")
        elif cols != feats:
            raise ValueError(f"{os.path.basename(f)}: columns differ from the first file")
        X = df[feats].to_numpy(dtype="float64")
        n_bad = int((~np.isfinite(X).all(axis=1)).sum())
        invalid_total += n_bad
        for lab, n in df[lc].astype(str).value_counts().items():
            label_counts[lab] = label_counts.get(lab, 0) + int(n)
        per_file.append({"file": os.path.basename(f), "rows": len(df), "nan_or_inf_rows": n_bad})
        print(f"  [{i + 1:2d}/{len(files)}] {os.path.basename(f)}: {len(df):,} rows, {n_bad} NaN/inf "
              f"({time.time() - t0:.0f}s)")

    labels = sorted(label_counts)
    fam = {lab: family_of(lab) for lab in labels}
    unmapped = [lab for lab, f in fam.items() if f is None]
    if unmapped:
        raise ValueError(f"labels I cannot map to a family, add them to family_of(): {unmapped}")

    rep = pd.DataFrame({"label": labels, "family": [fam[l] for l in labels],
                        "rows": [label_counts[l] for l in labels]}).sort_values(["family", "label"])
    rep.to_csv(os.path.join(P["reports"], "01_inventory_labels.csv"), index=False)
    pd.DataFrame(per_file).to_csv(os.path.join(P["reports"], "01_inventory_files.csv"), index=False)
    json.dump({"files": [os.path.basename(f) for f in files], "features": feats, "labels": labels,
               "family_of_label": fam}, open(os.path.join(args.out, "meta.json"), "w"), indent=2)

    print(f"\n{len(feats)} features, {len(labels)} labels (expected: 39 features, 34 labels), "
          f"{sum(label_counts.values()):,} rows (expected: {EXPECTED['raw']:,}), {invalid_total} NaN/inf rows")
    print(rep.groupby("family")["rows"].agg(["count", "sum"]).rename(columns={"count": "labels"})
          .reindex(FAMILIES).to_string())


# ----------------------------------------------------------------------------------- stage 2
def stage_dedup(args):
    P = out_paths(args.out)
    meta = load_meta(args.out)
    feats, labels = meta["features"], meta["labels"]
    code = {l: i for i, l in enumerate(labels)}
    files = [os.path.join(args.data, f) for f in meta["files"]]

    print(f"[2/dedup] hashing {len(files)} files")
    H, L, counts = [], [], []
    t0 = time.time()
    for i, f in enumerate(files):
        X, lab, _ = split_valid(read_csv(f), feats)
        H.append(row_hash(X))
        L.append(np.array([code[l] for l in lab], dtype=np.uint8) if len(lab) < 1000 else
                 pd.Series(lab).map(code).to_numpy(dtype=np.uint8))
        counts.append(len(X))
        print(f"  [{i + 1:2d}/{len(files)}] {os.path.basename(f)} ({time.time() - t0:.0f}s)")
    H, L = np.concatenate(H), np.concatenate(L)
    n = len(H)

    print("  sorting hashes ...")
    order = np.lexsort((L, H))                    # by hash, then label; stable -> earliest occurrence first
    hs, ls = H[order], L[order]
    starts = np.flatnonzero(np.r_[True, hs[1:] != hs[:-1]])
    sizes = np.diff(np.r_[starts, n])
    conflict_group = np.minimum.reduceat(ls, starts) != np.maximum.reduceat(ls, starts)

    keep = np.zeros(n, dtype=bool)
    keep[order[starts[~conflict_group]]] = True
    # Accounting: exact duplicates are first collapsed per (feature vector, label);
    # each remaining (vector, label) pair whose vector carries >1 label counts as ONE conflict row.
    pair_first = np.r_[True, (hs[1:] != hs[:-1]) | (ls[1:] != ls[:-1])]
    conflict_unique = np.zeros(n, dtype=bool)
    conflict_unique[order[np.repeat(conflict_group, sizes) & pair_first]] = True

    nl = len(labels)
    valid = np.bincount(L, minlength=nl)
    kept = np.bincount(L[keep], minlength=nl)
    conf = np.bincount(L[conflict_unique], minlength=nl)
    dup = valid - kept - conf
    per_label = pd.DataFrame({"label": labels, "family": [meta["family_of_label"][l] for l in labels],
                              "rows_valid": valid, "duplicates_removed": dup,
                              "label_conflict_rows_removed": conf, "clean_rows": kept})
    per_label.to_csv(os.path.join(P["reports"], "02_dedup_per_label.csv"), index=False)

    fam = per_label.groupby("family")[["rows_valid", "duplicates_removed", "label_conflict_rows_removed",
                                       "clean_rows"]].sum().reindex(FAMILIES)
    fam["duplicate_%"] = 100 * fam.duplicates_removed / fam.rows_valid
    fam["leak_bound_naive_80_20_%"] = 0.8 * fam["duplicate_%"]   # a copy lands in training with probability 0.8
    fam.loc["Total"] = fam.sum(numeric_only=True)
    fam.loc["Total", "duplicate_%"] = 100 * fam.loc["Total", "duplicates_removed"] / fam.loc["Total", "rows_valid"]
    fam.loc["Total", "leak_bound_naive_80_20_%"] = 0.8 * fam.loc["Total", "duplicate_%"]
    fam.round(2).to_csv(os.path.join(P["reports"], "02_dedup_per_family.csv"))

    # which labels collide? (min, max) label code per conflicting group
    g_lo = np.minimum.reduceat(ls, starts)[conflict_group]
    g_hi = np.maximum.reduceat(ls, starts)[conflict_group]
    pairs = pd.DataFrame({"label_a": [labels[i] for i in g_lo], "label_b": [labels[i] for i in g_hi]})
    pairs = pairs.value_counts().rename("conflicting_feature_vectors").reset_index()
    pairs.to_csv(os.path.join(P["reports"], "02_conflict_pairs.csv"), index=False)

    np.savez_compressed(os.path.join(args.out, "dedup_index.npz"), keep=np.packbits(keep),
                        n=n, rows_per_file=np.array(counts))
    pd.set_option("display.width", 200)
    print("\n" + fam.round(2).to_string())
    print(f"\nclean rows {kept.sum():,} (expected {EXPECTED['clean']:,}); "
          f"conflict rows {conf.sum():,} (expected {EXPECTED['conflicts']:,})")
    print("\ntop label conflicts:\n" + pairs.head(10).to_string(index=False))


# ----------------------------------------------------------------------------------- stage 3
def stage_write(args):
    import pyarrow as pa
    import pyarrow.parquet as pq

    P = out_paths(args.out)
    meta = load_meta(args.out)
    feats, fam_of = meta["features"], meta["family_of_label"]
    idx = np.load(os.path.join(args.out, "dedup_index.npz"))
    keep = np.unpackbits(idx["keep"])[: int(idx["n"])].astype(bool)
    files = [os.path.join(args.data, f) for f in meta["files"]]

    writers, counts, offset = {}, {}, 0
    t0 = time.time()
    print(f"[3/write] writing clean rows per family to {P['pools']}")
    for i, f in enumerate(files):
        X, lab, _ = split_valid(read_csv(f), feats)
        if len(X) != idx["rows_per_file"][i]:
            raise RuntimeError(f"{f} changed since the dedup stage")
        m = keep[offset: offset + len(X)]
        offset += len(X)
        X, lab = X[m], lab[m]
        h = row_hash(X)
        df = pd.DataFrame(X, columns=feats)
        df["label"] = lab
        df["family"] = pd.Series(lab).map(fam_of).to_numpy()
        df["split"] = np.where(h % np.uint64(5) == 0, "test", "train")
        df["hash"] = h
        df["order_key"] = order_key(h)
        for fam_name, sub in df.groupby("family"):
            table = pa.Table.from_pandas(sub, preserve_index=False)
            if fam_name not in writers:
                writers[fam_name] = pq.ParquetWriter(os.path.join(P["pools"], f"{fam_name}.parquet"), table.schema)
            writers[fam_name].write_table(table.cast(writers[fam_name].schema))
            for sp, n in sub["split"].value_counts().items():
                counts[(fam_name, sp)] = counts.get((fam_name, sp), 0) + int(n)
        print(f"  [{i + 1:2d}/{len(files)}] {os.path.basename(f)}: kept {m.sum():,}/{len(m):,} ({time.time() - t0:.0f}s)")
    for w in writers.values():
        w.close()
    rep = pd.Series(counts).unstack().reindex(FAMILIES).fillna(0).astype(int)
    rep["test_%"] = (100 * rep["test"] / (rep["train"] + rep["test"])).round(2)
    rep.to_csv(os.path.join(P["reports"], "03_pools_per_family.csv"))
    print("\n" + rep.to_string())


# ----------------------------------------------------------------------------------- shared reader (used by build_tasks_cic.py)
def read_pool(pools_dir: str, family: str, split: str, n_first: int, columns: list[str]) -> pd.DataFrame:
    """The first n_first rows of a family/split in content-defined (order_key) order."""
    import pyarrow.dataset as ds
    dset = ds.dataset(os.path.join(pools_dir, f"{family}.parquet"), format="parquet")
    keys = dset.to_table(columns=["order_key"], filter=ds.field("split") == split)["order_key"].to_numpy()
    if len(keys) == 0:
        raise ValueError(f"no {split} rows for {family}")
    n_first = min(n_first, len(keys))
    thr = np.partition(keys, n_first - 1)[n_first - 1]
    t = dset.to_table(columns=columns + ["label", "order_key"],
                      filter=(ds.field("split") == split) & (ds.field("order_key") <= thr))
    return t.to_pandas().sort_values("order_key").head(n_first).reset_index(drop=True)



# ----------------------------------------------------------------------------------- CLI
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="stage", required=True)
    for name in ("inventory", "dedup", "write", "all"):
        s = sp.add_parser(name)
        s.add_argument("--data", required=True, help="folder with the 63 merged CSVs")
        s.add_argument("--out", default="data/prepared/cic")
    args = p.parse_args()
    stages = {"inventory": [stage_inventory], "dedup": [stage_dedup], "write": [stage_write],
              "all": [stage_inventory, stage_dedup, stage_write]}[args.stage]
    for f in stages:
        f(args)
        print()


if __name__ == "__main__":
    main()
