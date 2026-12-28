"""
E16 feasibility audit (PROTOCOL v1.6, section 0.3). DATA ONLY: no model is trained and no performance is computed.
It decides, by the pre-registered rules, whether a temporal evaluation of ToN-IoT is defensible and which types are
eligible.

Inputs: the clean ToN pools (data/prepared/ton/pools/<type>.parquet: 33 inputs, ts, label, hash; deduplicated
keeping the EARLIEST occurrence in file order) and the raw files (for repeated records across time).

Reports
 1. per type: clean records, first / last timestamp, span, capture days, raw rows per file (from the inventory),
    and whether the pool order (file order) is chronological (share of adjacent rows going back in time)
 2. global split check: share of each type's records that would fall before/after global chronological cutoffs
 3. within-type chronological partitions: train 60% | gap 1% | validation 19% | gap 1% | test 19% of the type's clean
    records by timestamp; counts and time ranges per partition
 4. contemporaneous normal traffic: clean normal records inside each attack type's time window, per partition
 5. repeated records across time (raw pass): records whose first occurrence falls in a type's training window and that
    occur again in its validation or test window (removed from the later partition by first-occurrence dedup)
 6. eligibility by the pre-registered rule (>= 500 training records per class, >= 100 validation, >= 200 test
    attacks, >= 2,000 contemporaneous benign test records; lower-FPR targets only where the benign evaluation half has
    >= 10/f records), and the selection (at most 4, by the most clean records)
 7. distribution change between the training and test partitions of each eligible type (KS statistic per numeric
    input, total variation distance per categorical input), next to the same statistics for a random split of the
    same records: evidence that the partitions differ in time, not just by chance

    python analysis/temporal_audit.py --prepared data/prepared/ton --data data/raw/Ton_IoT --out results/E16_audit
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "data"))
from prepare_ton_pools import CATEGORICAL, NUMERIC, canonical, list_files, read_chunks, record_hash  # noqa: E402

TYPES = ["backdoor", "ddos", "dos", "injection", "mitm", "password", "ransomware", "scanning", "xss"]
CUTS = (0.60, 0.61, 0.80, 0.81)      # train [0, .60) | gap | validation [.61, .80) | gap | test [.81, 1]
RULE = {"train": 500, "val": 100, "test_attack": 200, "test_benign": 2000}


def part_of(rank):
    q = rank
    return np.where(q < CUTS[0], "train", np.where(q < CUTS[1], "gap", np.where(q < CUTS[2], "val",
                    np.where(q < CUTS[3], "gap", "test"))))


def tvd(a, b):
    pa = pd.Series(a).value_counts(normalize=True); pb = pd.Series(b).value_counts(normalize=True)
    idx = pa.index.union(pb.index)
    return 0.5 * float((pa.reindex(idx, fill_value=0) - pb.reindex(idx, fill_value=0)).abs().sum())


def main():
    from scipy.stats import ks_2samp
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepared", default="data/prepared/ton")
    ap.add_argument("--data", default="data/raw/Ton_IoT", help="raw files (for repeats across time); '' to skip")
    ap.add_argument("--out", default="results/E16_audit")
    for k in ("min-train", "min-val", "min-test", "min-benign"):
        ap.add_argument(f"--{k}", type=int, default=None, help="override the pre-registered rule (TESTING ONLY)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200); pd.set_option("display.max_columns", 30)
    pools = {}
    for t in ["normal"] + TYPES:
        p = os.path.join(a.prepared, "pools", f"{t}.parquet")
        if os.path.exists(p):
            pools[t] = pd.read_parquet(p, columns=NUMERIC + CATEGORICAL + ["ts", "hash"])

    # 1. inventory per type
    rows = []
    for t, d in pools.items():
        ts = d.ts.to_numpy()
        day = pd.to_datetime(ts, unit="s").floor("D")
        rows.append({"type": t, "clean_records": len(d), "first_utc": pd.to_datetime(ts.min(), unit="s"),
                     "last_utc": pd.to_datetime(ts.max(), unit="s"), "span_hours": (ts.max() - ts.min()) / 3600,
                     "capture_days": int(pd.Series(day).nunique()),
                     "pool_order_goes_back_in_time_%": round(100 * float((np.diff(ts) < 0).mean()), 2) if len(ts) > 1 else 0,
                     "records_with_identical_ts_%": round(100 * (1 - d.ts.nunique() / len(d)), 2)})
    I = pd.DataFrame(rows)
    I.to_csv(os.path.join(a.out, "16_1_inventory.csv"), index=False)
    print("=== 1. clean records per type over time ===\n" + I.to_string(index=False))
    inv = os.path.join(a.prepared, "reports", "ton_00_files.csv")
    if os.path.exists(inv):
        F = pd.read_csv(inv)
        print("\nraw rows per capture file (inventory, files in capture order):")
        print(F.drop(columns=[c for c in ("dropped_ids", "column_order_differs") if c in F]).to_string(index=False))

    # 2. global chronological split
    allts = pd.concat([d.ts.rename("ts").to_frame().assign(type=t) for t, d in pools.items()], ignore_index=True)
    q = allts.ts.quantile([0.6, 0.8]).to_numpy()
    G = allts.assign(part=np.where(allts.ts < q[0], "first 60%", np.where(allts.ts < q[1], "next 20%", "last 20%")))
    G = G.groupby(["type", "part"]).size().unstack(fill_value=0)[["first 60%", "next 20%", "last 20%"]]
    G.to_csv(os.path.join(a.out, "16_2_global_split.csv"))
    print(f"\n=== 2. a GLOBAL chronological split (cutoffs at the 60% and 80% time quantiles of all records) ===\n{G.to_string()}")
    missing = [t for t in G.index if t != "normal" and ((G.loc[t] == 0).any())]
    print(f"types absent from at least one global partition: {missing or 'none'}")

    # 3. within-type partitions and 4. contemporaneous normal
    nts = pools["normal"].ts.to_numpy() if "normal" in pools else np.array([])
    P, E = [], []
    bounds = {}
    for t in TYPES:
        if t not in pools:
            continue
        d = pools[t].sort_values("ts", kind="mergesort").reset_index(drop=True)
        rank = (np.arange(len(d)) + 0.5) / len(d)
        part = part_of(rank)
        d["part"] = part
        tb = {p: (d.ts[d.part == p].min(), d.ts[d.part == p].max()) for p in ("train", "val", "test")}
        bounds[t] = (d, tb)
        cnt = d.part.value_counts()
        nb = {p: int(((nts >= tb[p][0]) & (nts <= tb[p][1])).sum()) for p in ("train", "val", "test")}
        P.append({"type": t, **{f"attack_{p}": int(cnt.get(p, 0)) for p in ("train", "val", "test")},
                  **{f"normal_in_window_{p}": nb[p] for p in ("train", "val", "test")},
                  **{f"{p}_from": pd.to_datetime(tb[p][0], unit="s") for p in ("train", "test")},
                  **{f"{p}_to": pd.to_datetime(tb[p][1], unit="s") for p in ("train", "test")}})
    P = pd.DataFrame(P)
    P.to_csv(os.path.join(a.out, "16_3_partitions.csv"), index=False)
    print("\n=== 3-4. within-type chronological partitions (60 | 1 gap | 19 | 1 gap | 19 %) and normal records inside "
          "each partition's time window ===")
    print(P.to_string(index=False))

    # 5. repeated records across time (raw pass)
    R = None
    if a.data:
        print("\n[5] raw pass: first and last time of every record (33 inputs) ...", flush=True)
        H, T = [], []
        for f in list_files(a.data):
            for df in read_chunks(f):
                X, typ, ts, ok = canonical(df)
                H.append(record_hash(X[ok])); T.append(ts[ok])
        H = np.concatenate(H); T = np.concatenate(T)
        o = np.argsort(H, kind="mergesort"); hs, tss = H[o], T[o]
        st = np.r_[0, np.flatnonzero(np.diff(hs) != 0) + 1]
        first = np.minimum.reduceat(tss, st); last = np.maximum.reduceat(tss, st); cnt = np.diff(np.r_[st, len(hs)])
        Rec = pd.DataFrame({"hash": hs[st], "first_ts": first, "last_ts": last, "occurrences": cnt}).set_index("hash")
        rows = []
        for t, (d, tb) in bounds.items():
            tr = d[d.part == "train"]
            r = Rec.reindex(tr.hash.to_numpy())
            rows.append({"type": t, "train_records": len(tr),
                         "first_occurrence_matches_pool_ts_%": round(100 * float(np.isclose(r.first_ts.to_numpy(), tr.ts.to_numpy()).mean()), 2),
                         "train_records_recurring_in_val_or_test_window": int((r.last_ts.to_numpy() >= tb["val"][0]).sum()),
                         "share_%": round(100 * float((r.last_ts.to_numpy() >= tb["val"][0]).mean()), 2)})
        R = pd.DataFrame(rows)
        R.to_csv(os.path.join(a.out, "16_5_repeats_across_time.csv"), index=False)
        print("=== 5. repeated records across time: training records that occur again later (removed from the later "
              "partition by first-occurrence deduplication) ===")
        print(R.to_string(index=False))

    # 6. eligibility (pre-registered rule; counts only)
    RULE.update({k: v for k, v in (("train", a.min_train), ("val", a.min_val), ("test_attack", a.min_test),
                                   ("test_benign", a.min_benign)) if v is not None})
    el = P.assign(eligible=(P.attack_train >= RULE["train"]) & (P.attack_val >= RULE["val"]) &
                  (P.attack_test >= RULE["test_attack"]))
    contemp = (P.normal_in_window_train >= RULE["train"]) & (P.normal_in_window_val >= RULE["val"]) & \
              (P.normal_in_window_test >= RULE["test_benign"])
    el["benign_source"] = np.where(contemp, "contemporaneous (attack time window)",
                                   "normal traffic's own chronological split (NON-contemporaneous, flagged)")
    nn = len(pools["normal"]) if "normal" in pools else 0
    normal_test_own = int(nn * (1 - CUTS[3]))
    el["benign_test_rows"] = np.where(contemp, el.normal_in_window_test, normal_test_own)
    el["benign_eval_half"] = el.benign_test_rows // 2
    for f in (0.01, 0.005, 0.001):
        el[f"lowFPR_{f:g}_supported"] = el.benign_eval_half >= 10 / f
    clean = {t: len(pools[t]) for t in pools}
    el["clean_records"] = el.type.map(clean)
    sel = el[el.eligible].sort_values("clean_records", ascending=False).head(4).type.tolist()
    el["selected"] = el.type.isin(sel)
    el.to_csv(os.path.join(a.out, "16_6_eligibility.csv"), index=False)
    print(f"\n=== 6. eligibility (rule: attack train >= {RULE['train']}, val >= {RULE['val']}, test >= "
          f"{RULE['test_attack']}). Benign rows: contemporaneous when normal records inside the attack's partition "
          f"windows reach train >= {RULE['train']}, val >= {RULE['val']}, test >= {RULE['test_benign']}; otherwise the "
          f"normal traffic's own chronological split, flagged ===")
    print(el[["type", "clean_records", "attack_train", "attack_val", "attack_test", "normal_in_window_train",
              "normal_in_window_val", "normal_in_window_test", "eligible", "benign_source", "lowFPR_0.01_supported",
              "lowFPR_0.005_supported", "lowFPR_0.001_supported", "selected"]].to_string(index=False))
    print(f"selected (at most 4, most clean records): {sel or 'NONE: E16 stops (PROTOCOL v1.6, 0.3)'}")

    # 7. distribution change: temporal vs random split of the same records
    rows = []
    rng = np.random.default_rng(0)
    for t in sel:
        d, tb = bounds[t]
        keep = d[d.part.isin(["train", "test"])]
        perm = rng.permutation(len(keep))
        rnd = np.where(np.isin(np.arange(len(keep)), perm[: int((keep.part == "train").sum())]), "train", "test")
        for split, lab in (("temporal", keep.part.to_numpy()), ("random", rnd)):
            ks = [ks_2samp(keep[c].to_numpy()[lab == "train"], keep[c].to_numpy()[lab == "test"]).statistic for c in NUMERIC]
            tv = [tvd(keep[c].to_numpy()[lab == "train"], keep[c].to_numpy()[lab == "test"]) for c in CATEGORICAL]
            rows.append({"type": t, "split": split, "KS_median": np.median(ks), "KS_max": np.max(ks),
                         "TVD_median": np.median(tv), "TVD_max": np.max(tv)})
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(a.out, "16_7_distribution_change.csv"), index=False)
    if len(D):
        print("\n=== 7. train vs test distribution change, temporal vs random split of the same records ===")
        print(D.round(3).to_string(index=False))
    print(f"\nsaved 16_*.csv in {a.out}")


if __name__ == "__main__":
    main()
