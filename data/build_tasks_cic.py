"""
Build the CIC-IoT-2023 tasks of the protocol from the clean pools (prepare_cic_pools.py), for one feature set.

Tasks (PROTOCOL 4.1):
    <Family>_vs_Benign      7 binary tasks (DDoS, DoS, Mirai, Recon, Spoofing, BruteForce, Web)
    AllAttacks_vs_Benign    attack class drawn in EQUAL shares from the 7 families
    Families8               8 classes (Benign + 7 families)
    Labels34                34 original labels (optional appendix E8). Seven rare labels have fewer than 6,000 training
                            rows, so this task is built with smaller slices: --n-val 100 --n-sel 500 (PROTOCOL 8.3)

Rows per class, in the content-defined order of the pools (order_key), from DISJOINT slices (PROTOCOL 4.4):
    train split:  validation (500) | selection pool (5,000) | [benign only: calibration (10,000)] | candidates (<= 20,000)
    test split:   fixed test (1,000) | [benign only: large benign test (50,000)]
The selection pool is used ONLY for the feature ranking (mRMR), so feature selection never sees the rows that
models are trained, validated or tested on. Calibration and large-benign sets exist for binary tasks only.

Feature sets (PROTOCOL 4.3):
    F1  all eligible features
    F2  without construction-dependent features: Number (packets per record = the window size chosen per family)
        and Tot sum (sum over that window)                                                     <- primary
    F3  F2 without the environment-sensitive features Time_To_Live, HTTPS, IAT                  <- sensitivity
GLOBAL preprocessing, decided once per feature set on the training split and identical for every task (as in the
conference-paper pipeline): negative IAT -> 0; constant columns dropped; Spearman |rho| >= 0.999 duplicates dropped;
log1p where it lowers |skewness|. Rows: equal shares of every family (up to --n-global each), validation rows excluded.
PER TASK: the mRMR ranking on the task's selection pool (features constant in that pool are not candidates).
PER TRAINING SUBSET (in the runner): the angle scaling to [0, pi] from the training rows' 1st/99th percentiles.
Screening (reported, never used to drop): every feature's single-feature stump (fit on candidates, macro-F1 on
validation); flagged if >= --flag-f1 (0.90).

    python data/build_tasks_cic.py --prepared data/prepared/cic --feature-set F2
    python data/build_tasks_cic.py --prepared data/prepared/cic --feature-set F1 F3
Outputs: <prepared>/tasks/<feature set>/<task>.npz / .json, reports/global_preprocessing_<feature set>.json
and reports/screening_<feature set>_<task>.csv
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd

FAMILIES = ["Benign", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "BruteForce", "Web"]
ATTACKS = FAMILIES[1:]
CONSTRUCTION = ["Number", "Tot sum"]
ENVIRONMENT = ["Time_To_Live", "HTTPS", "IAT"]
FEATURE_SETS = {"F1": [], "F2": CONSTRUCTION, "F3": CONSTRUCTION + ENVIRONMENT}


# ----------------------------------------------------------------------------------- reading the pools
def read_first(pools: str, family: str, split: str, n_first: int, columns: list[str], label: str | None = None):
    """The first n_first rows of a family/split (optionally one original label) in order_key order."""
    import pyarrow.dataset as ds
    dset = ds.dataset(os.path.join(pools, f"{family}.parquet"), format="parquet")
    flt = ds.field("split") == split
    if label is not None:
        flt = flt & (ds.field("label") == label)
    keys = dset.to_table(columns=["order_key"], filter=flt)["order_key"].to_numpy()
    if len(keys) == 0:
        return pd.DataFrame(columns=columns + ["label", "order_key"])
    n = min(n_first, len(keys))
    thr = np.partition(keys, n - 1)[n - 1]
    t = dset.to_table(columns=columns + ["label", "order_key"], filter=flt & (ds.field("order_key") <= thr))
    return t.to_pandas().sort_values("order_key").head(n).reset_index(drop=True)


def slices(df, sizes: dict) -> dict:
    """Consecutive, disjoint slices of an ordered frame. sizes: ordered {part: n or None (= the rest)}."""
    out, start = {}, 0
    for part, n in sizes.items():
        stop = len(df) if n is None else min(start + n, len(df))
        out[part] = df.iloc[start:stop]
        start = stop
    return out


def class_rows(pools, source, feats, a, benign: bool):
    """All parts for one class. source: list of (family, label or None) drawn in equal shares."""
    k = len(source)
    tr_sizes = {"val": a.n_val, "sel": a.n_sel}
    if benign:
        tr_sizes["calib"] = a.n_calib
    tr_sizes["cand"] = a.n_cand
    te_sizes = {"test": a.n_test, **({"big": a.n_big} if benign else {})}
    parts = {p: [] for p in list(tr_sizes) + list(te_sizes)}
    for fam, lab in source:
        share = lambda n: None if n is None else math.ceil(n / k)
        tr = read_first(pools, fam, "train", sum(share(n) for n in tr_sizes.values()), feats, lab)
        te = read_first(pools, fam, "test", sum(share(n) for n in te_sizes.values()), feats, lab)
        for p, d in slices(tr, {p: share(n) for p, n in tr_sizes.items()}).items():
            parts[p].append(d)
        for p, d in slices(te, {p: share(n) for p, n in te_sizes.items()}).items():
            parts[p].append(d)
    return {p: pd.concat(v, ignore_index=True) if v else pd.DataFrame() for p, v in parts.items()}


def task_classes(name, labels_of_family):
    """[(class name, [(family, label or None), ...], is_benign)]"""
    if name.endswith("_vs_Benign") and not name.startswith("AllAttacks"):
        fam = name.split("_vs_")[0]
        return [("Benign", [("Benign", None)], True), (fam, [(fam, None)], False)]
    if name == "AllAttacks_vs_Benign":
        return [("Benign", [("Benign", None)], True), ("Attack", [(f, None) for f in ATTACKS], False)]
    if name == "Families8":
        return [(f, [(f, None)], False) for f in FAMILIES]
    if name == "Labels34":
        return [(lab, [(fam, lab)], False) for fam in FAMILIES for lab in labels_of_family[fam]]
    raise ValueError(name)


# ----------------------------------------------------------------------------------- global preprocessing
def global_preprocessing(a, meta, fs):
    """Decided ONCE per feature set on the training split, then applied unchanged to every task (PROTOCOL 4.4):
    negative IAT -> 0, constant columns dropped, Spearman |rho| >= 0.999 duplicates dropped (the first in column order
    is kept), log1p where it lowers |skewness|. Rows: the first --n-global training rows of EVERY family in content
    order (equal shares, so the flood families do not dominate), EXCLUDING every row that any task uses for
    validation (the first --global-val = 500 rows of each family and of each original label, which covers every task's
    validation slice, also when a task is built with a smaller --n-val). Test rows are in the other split. The decisions
    therefore do not depend on the slice sizes of the task being built, and every invocation writes the same report."""
    from scipy.stats import skew, spearmanr
    path = os.path.join(a.prepared, "reports", f"global_preprocessing_{fs}.json")
    feats = list(meta["features"])
    reason = {f: "" for f in feats}
    for f in FEATURE_SETS[fs]:
        if f in reason:
            reason[f] = f"feature set {fs}: " + ("construction-dependent" if f in CONSTRUCTION else "environment-sensitive")
    parts, used = [], {}
    for fam in FAMILIES:
        df = read_first(a.pools, fam, "train", a.n_global + a.global_val * 40, feats)
        fam_rank = np.arange(len(df))
        lab_rank = df.groupby("label").cumcount().to_numpy()
        df = df[(fam_rank >= a.global_val) & (lab_rank >= a.global_val)].head(a.n_global)
        used[fam] = int(len(df))
        parts.append(df[feats].to_numpy("float64"))
    X = np.vstack(parts)
    col = {f: i for i, f in enumerate(feats)}
    if "IAT" in col:
        X[:, col["IAT"]] = np.maximum(X[:, col["IAT"]], 0.0)
    alive = lambda: [f for f in feats if not reason[f]]
    for f in alive():
        if np.nanstd(X[:, col[f]]) == 0:
            reason[f] = "constant (global)"
    al = alive()
    rho = np.abs(np.atleast_2d(spearmanr(X[:, [col[f] for f in al]]).statistic))
    pairs = []
    for i in range(len(al)):
        for j in range(i + 1, len(al)):
            if rho[i, j] >= 0.999:
                pairs.append((al[i], al[j], float(rho[i, j])))
                if not reason[al[i]] and not reason[al[j]]:
                    reason[al[j]] = f"redundant with {al[i]} (|rho|={rho[i, j]:.4f}, global)"
    kept = alive()
    log1p = [f for f in kept if X[:, col[f]].min() >= 0 and abs(skew(np.log1p(X[:, col[f]]))) < abs(skew(X[:, col[f]]))]
    G = {"feature_set": fs, "kept": kept, "log1p": log1p, "dropped": {f: v for f, v in reason.items() if v},
         "redundant_pairs(|rho|>=0.999)": pairs, "rows_per_family": used, "rows_total": int(len(X)),
         "source": f"global, {fs}: first {a.n_global} training rows per family (content order), validation rows excluded"}
    json.dump(G, open(path, "w"), indent=2)
    print(f"  global preprocessing {fs}: {len(kept)} eligible features from {len(X):,} training rows "
          f"({used}); dropped: {G['dropped']}")
    print(f"  redundant pairs: {[(x, y) for x, y, _ in pairs]}; log1p on {len(log1p)} features")
    return G


# ----------------------------------------------------------------------------------- one task
def build(name, fs, a, meta, out_dir, G):
    from scipy.stats import spearmanr
    from sklearn.feature_selection import mutual_info_classif
    from sklearn.metrics import f1_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    feats = list(meta["features"])
    lab_of = {}
    for lab, fam in meta["family_of_label"].items():
        lab_of.setdefault(fam, []).append(lab)
    classes = task_classes(name, {f: sorted(v) for f, v in lab_of.items()})
    binary = len(classes) == 2
    t0 = time.time()
    rows = {}
    for c, (cname, source, is_benign) in enumerate(classes):
        rows[c] = class_rows(a.pools, source, feats, a, benign=is_benign and binary)
    counts = {cname: {p: int(len(rows[c][p])) for p in rows[c]} for c, (cname, _, _) in enumerate(classes)}

    def stack(part):
        frames = [(c, rows[c][part]) for c in rows if part in rows[c] and len(rows[c][part])]
        X = np.vstack([f[feats].to_numpy("float64") for _, f in frames])
        y = np.concatenate([np.full(len(f), c) for c, f in frames])
        lab = np.concatenate([f["label"].astype(str).to_numpy() for _, f in frames])
        return X, y, lab

    S = {p: stack(p) for p in ("cand", "val", "sel", "test")}
    if binary:
        S["calib"], S["big"] = stack("calib"), stack("big")

    # ---- GLOBAL preprocessing of this feature set (decided once, identical for every task)
    col = {f: i for i, f in enumerate(feats)}
    kept, log1p = G["kept"], G["log1p"]
    if "IAT" in col:
        for X, _, _ in S.values():
            X[:, col["IAT"]] = np.maximum(X[:, col["IAT"]], 0.0)
    li = [col[f] for f in log1p]
    for X, _, _ in S.values():
        X[:, li] = np.log1p(X[:, li])
    ki = [col[f] for f in kept]
    Xc, yc, _ = S["cand"]

    # ---- screening: single-feature stumps (fit on candidates, macro-F1 on validation)
    Xv, yv, _ = S["val"]
    stump = {}
    for f in kept:
        st = DecisionTreeClassifier(max_depth=1, random_state=0).fit(Xc[:, [col[f]]], yc)
        stump[f] = float(f1_score(yv, st.predict(Xv[:, [col[f]]]), average="macro"))
    flagged = [f for f in kept if stump[f] >= a.flag_f1]

    # ---- PER-TASK mRMR ranking on the SELECTION pool only; features constant in this task's pool are not candidates
    Xs, ys, _ = S["sel"]
    cand = [f for f in kept if np.nanstd(Xs[:, col[f]]) > 0]
    ci = [col[f] for f in cand]
    Z = StandardScaler().fit_transform(Xs[:, ci])
    mi = mutual_info_classif(Z, ys, random_state=a.seed)
    r = np.abs(np.atleast_2d(spearmanr(Z).statistic)) if len(ci) > 1 else np.ones((1, 1))
    r = np.nan_to_num(r, nan=0.0)
    ranking = []
    for j in np.argsort(mi)[::-1]:
        if all(r[j, c] < 0.95 for c in ranking):
            ranking.append(int(j))
        if len(ranking) == a.rank_top:
            break
    ranking = [cand[j] for j in ranking]

    # ---- save
    os.makedirs(out_dir, exist_ok=True)
    arrays = {"X_cand": S["cand"][0][:, ki], "y_cand": S["cand"][1], "label_cand": S["cand"][2],
              "X_val": S["val"][0][:, ki], "y_val": S["val"][1], "label_val": S["val"][2],
              "X_test": S["test"][0][:, ki], "y_test": S["test"][1], "label_test": S["test"][2],
              "feature_names": np.array(kept)}
    if binary:
        arrays["X_calib"] = S["calib"][0][:, ki].astype(np.float32)
        arrays["X_benign_large"] = S["big"][0][:, ki].astype(np.float32)
    np.savez_compressed(os.path.join(out_dir, f"{name}.npz"), **arrays)
    info = {"task": name, "feature_set": fs, "classes": [c for c, _, _ in classes], "y": "0..K-1 in class order",
            "class_sources": {c: [f"{f}:{l or 'all labels'}" for f, l in src] for c, src, _ in classes},
            "rows_per_class": counts, "features_kept": kept, "dropped_globally": G["dropped"],
            "log1p_applied": log1p, "global_preprocessing": G["source"],
            "excluded_from_ranking(constant in selection pool)": [f for f in kept if f not in cand], "stump_val_macroF1": stump, "flagged_by_stump(>=%.2f)" % a.flag_f1: flagged,
            "mRMR_ranking": ranking, "mRMR_on": "selection pool (disjoint from candidates, validation and test)",
            "MI_selection_pool": {cand[j]: float(mi[j]) for j in range(len(cand))}, "seed": a.seed,
            "note": "X is cleaned and log-transformed but not scaled: scale on the training rows of each run."}
    json.dump(info, open(os.path.join(out_dir, f"{name}.json"), "w"), indent=2)
    small = {c: v for c, v in counts.items() if v.get("cand", 0) < 800 or v.get("test", 0) < a.n_test}
    print(f"  {name} [{fs}]: {len(classes)} classes, {len(kept)} features, flagged {flagged}, "
          f"top-4 {ranking[:4]} ({time.time() - t0:.0f}s)" + (f"\n    [!] small classes: {small}" if small else ""))
    return [{"task": name, "feature_set": fs, "feature": f, "stump_val_macroF1": stump[f], "flagged": f in flagged,
             "mRMR_rank": ranking.index(f) + 1 if f in ranking else None} for f in kept]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prepared", default="data/prepared/cic", help="output folder of prepare_cic_pools.py")
    p.add_argument("--feature-set", nargs="+", default=["F2"], choices=list(FEATURE_SETS))
    p.add_argument("--tasks", nargs="+", default=[f"{f}_vs_Benign" for f in ATTACKS] +
                   ["AllAttacks_vs_Benign", "Families8"])
    p.add_argument("--n-val", type=int, default=500)
    p.add_argument("--n-sel", type=int, default=5000)
    p.add_argument("--n-calib", type=int, default=10000)
    p.add_argument("--n-cand", type=int, default=20000)
    p.add_argument("--n-test", type=int, default=1000)
    p.add_argument("--n-big", type=int, default=50000)
    p.add_argument("--rank-top", type=int, default=12)
    p.add_argument("--flag-f1", type=float, default=0.90)
    p.add_argument("--n-global", type=int, default=50000,
                   help="training rows PER FAMILY for the global preprocessing decisions (equal shares)")
    p.add_argument("--global-val", type=int, default=500,
                   help="validation rows excluded from the global sample, per family and per label (keep at 500)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    a.pools = os.path.join(a.prepared, "pools")
    meta = json.load(open(os.path.join(a.prepared, "meta.json")))
    os.makedirs(os.path.join(a.prepared, "reports"), exist_ok=True)
    for fs in a.feature_set:
        print(f"[tasks] feature set {fs}")
        G = global_preprocessing(a, meta, fs)
        rep = []
        for t in a.tasks:
            rep += build(t, fs, a, meta, os.path.join(a.prepared, "tasks", fs), G)
        R = pd.DataFrame(rep)
        for t, sub in R.groupby("task"):
            sub.to_csv(os.path.join(a.prepared, "reports", f"screening_{fs}_{t}.csv"), index=False)
        piv = R.pivot_table(index="feature", columns="task", values="stump_val_macroF1").round(3)
        print(f"\nsingle-feature stump macro-F1 on validation ({fs}); flagged if >= {a.flag_f1}:")
        print(piv.to_string())


if __name__ == "__main__":
    main()
