"""
Build the ToN-IoT tasks from the clean pools (prepare_ton_pools.py). Same three preprocessing levels as CIC-IoT-2023
(build_tasks_cic.py, unchanged): GLOBAL (decided once on training rows, identical for every task), PER TASK (mRMR
ranking on a disjoint selection pool), PER TRAINING SUBSET (angle scaling, in the runner).

Tasks (PROTOCOL 0, v1.3; ransomware excluded: 91 clean records, 73 for training, fewer than the 200 per class trained on)
    <Type>_vs_Normal        8 binary tasks: Backdoor, DDoS, DoS, Injection, MITM, Password, Scanning, XSS
    AllAttacks_vs_Normal    attack class drawn in EQUAL shares from the 8 types (as for CIC)
    Types9                  9 classes (normal + 8 types)

Rows per class, in the content-defined order of the pools (order_key), from DISJOINT slices:
    train split:  validation | selection pool | [normal, binary only: calibration 10,000] | candidates (<= 20,000)
    test split:   test (<= 1,000) | [normal, binary only: large normal test 50,000]
    validation / selection = 500 / 5,000 per class, EXCEPT in the three tasks that contain backdoor or MITM as a class
    (Backdoor_vs_Normal, MITM_vs_Normal, Types9): 100 / 300 for every class of the task, so validation and selection
    stay balanced. Backdoor then keeps 506 candidates and MITM 390. Their test sets are all held-out rows
    (238 and 204). Classes are never oversampled: the runner stops if a class has fewer candidates than requested.

GLOBAL preprocessing (one feature set, F2 = all 33 inputs: no construction-dependent feature is known for ToN; the
stump screening below is reported for the artefact review):
    rows      the first --n-global training rows of each of the 9 task types (equal shares), excluding the first
              --global-val rows of each type (every task's validation slice lies inside them)
    one-hot   every categorical input -> one 0/1 column per category seen in these rows ("col=value"); a category not
              seen there encodes as all zeros. No category is grouped, so records that differ in a category also differ
              in the model input.
    columns   constant columns dropped; Spearman |rho| >= 0.999 duplicates dropped (the first in column order is kept)
    log1p     on numeric inputs where it lowers |skewness| (a 0/1 column only changes scale under log1p, so its
              skewness cannot change; it is not considered)
PER TASK: single-feature stump screening (fit on candidates, macro-F1 on validation; flagged if >= 0.90) and the mRMR
ranking on the selection pool (identical code to CIC). Also reported: test rows identical to a candidate row in the
eligible features (identical records were removed by the cleaning, but dropped columns could make records coincide).

    python data/build_tasks_ton.py --prepared data/prepared/ton
Outputs: <prepared>/tasks/F2/<task>.npz / .json, reports/global_preprocessing_ton_F2.json,
reports/screening_F2_<task>.csv, reports/20_task_rows.csv
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_tasks_cic import class_rows, read_first  # noqa: E402  (unchanged CIC helpers)
from prepare_ton_pools import CATEGORICAL, NUMERIC  # noqa: E402

TYPES = ["normal", "backdoor", "ddos", "dos", "injection", "mitm", "password", "scanning", "xss"]
ATTACKS = TYPES[1:]
NAME = {"backdoor": "Backdoor", "ddos": "DDoS", "dos": "DoS", "injection": "Injection", "mitm": "MITM",
        "password": "Password", "scanning": "Scanning", "xss": "XSS"}
RARE = {"backdoor", "mitm"}
DEFAULT_TASKS = [f"{NAME[t]}_vs_Normal" for t in ATTACKS] + ["AllAttacks_vs_Normal", "Types9"]


def task_classes(name):
    """[(class name, [(pool, None)], is_normal)]"""
    if name == "AllAttacks_vs_Normal":
        return [("normal", [("normal", None)], True), ("attack", [(t, None) for t in ATTACKS], False)]
    if name == "Types9":
        return [(t, [(t, None)], t == "normal") for t in TYPES]
    if name.endswith("_vs_Normal"):
        t = {v: k for k, v in NAME.items()}[name.split("_vs_")[0]]
        return [("normal", [("normal", None)], True), (t, [(t, None)], False)]
    raise ValueError(name)


def slice_sizes(name, a):
    rare = any(t in RARE for _, src, _ in task_classes(name) if len(src) == 1 for t, _ in src)
    return SimpleNamespace(n_val=a.rare_val if rare else a.n_val, n_sel=a.rare_sel if rare else a.n_sel,
                           n_calib=a.n_calib, n_cand=a.n_cand, n_test=a.n_test, n_big=a.n_big), rare


def encode(df, cats):
    """Numeric inputs as they are + one 0/1 column per (categorical input, category); unseen category -> zeros."""
    parts = [df[NUMERIC].to_numpy("float64")]
    for c in CATEGORICAL:
        v = df[c].astype(str).to_numpy()
        parts.append((v[:, None] == np.array(cats[c], dtype=object)[None, :]).astype("float64"))
    return np.hstack(parts)


def columns_of(cats):
    return list(NUMERIC) + [f"{c}={v}" for c in CATEGORICAL for v in cats[c]]


def global_preprocessing(a):
    from scipy.stats import rankdata, skew
    t0 = time.time()
    parts, used = [], {}
    for t in TYPES:
        df = read_first(a.pools, t, "train", a.n_global + a.global_val, NUMERIC + CATEGORICAL)
        df = df.iloc[a.global_val:].head(a.n_global)
        used[t] = int(len(df))
        parts.append(df)
    D = pd.concat(parts, ignore_index=True)
    cats = {c: sorted(D[c].astype(str).unique()) for c in CATEGORICAL}
    names = columns_of(cats)
    X = encode(D, cats)
    reason = {f: "" for f in names}
    for j, f in enumerate(names):
        if X[:, j].std() == 0:
            reason[f] = "constant (global)"
    al = [f for f in names if not reason[f]]
    idx = [names.index(f) for f in al]
    R = rankdata(X[:, idx], axis=0)
    rho = np.abs(np.corrcoef(R, rowvar=False))
    del R
    pairs = []
    for i in range(len(al)):
        for j in range(i + 1, len(al)):
            if rho[i, j] >= 0.999:
                pairs.append((al[i], al[j], float(rho[i, j])))
                if not reason[al[i]] and not reason[al[j]]:
                    reason[al[j]] = f"redundant with {al[i]} (|rho|={rho[i, j]:.4f}, global)"
    kept = [f for f in names if not reason[f]]
    col = {f: i for i, f in enumerate(names)}
    log1p = [f for f in kept if f in NUMERIC and X[:, col[f]].min() >= 0
             and abs(skew(np.log1p(X[:, col[f]]))) < abs(skew(X[:, col[f]]))]
    G = {"feature_set": "F2", "categories": cats, "columns_before_drops": len(names), "kept": kept, "log1p": log1p,
         "dropped": {f: v for f, v in reason.items() if v}, "redundant_pairs(|rho|>=0.999)": pairs,
         "rows_per_type": used, "rows_total": int(len(X)), "negative_numeric_values": int((D[NUMERIC] < 0).sum().sum()),
         "source": f"global: first {a.n_global} training rows per type after the first {a.global_val} (validation)"}
    json.dump(G, open(os.path.join(a.prepared, "reports", "global_preprocessing_ton_F2.json"), "w"), indent=2)
    n_oh = len(names) - len(NUMERIC)
    print(f"  global preprocessing: {len(X):,} training rows ({used})")
    print(f"  {len(NUMERIC)} numeric + {n_oh} one-hot columns = {len(names)}; constant dropped "
          f"{sum(v.startswith('constant') for v in reason.values())}, redundant dropped "
          f"{sum(v.startswith('redundant') for v in reason.values())}; kept {len(kept)}; log1p on {log1p}; "
          f"negative numeric values: {G['negative_numeric_values']} ({time.time() - t0:.0f}s)")
    return G


def mrmr_ranking(Xs, ys, kept, col, rank_top, seed):
    """Identical to the CIC ranking (build_tasks_cic.py): MI with the class on the standardised selection pool,
    greedy in MI order, skipping a feature whose |Spearman| with an already ranked one is >= 0.95."""
    from scipy.stats import spearmanr
    from sklearn.feature_selection import mutual_info_classif
    from sklearn.preprocessing import StandardScaler
    cand = [f for f in kept if np.nanstd(Xs[:, col[f]]) > 0]
    ci = [col[f] for f in cand]
    Z = StandardScaler().fit_transform(Xs[:, ci])
    mi = mutual_info_classif(Z, ys, random_state=seed)
    r = np.abs(np.atleast_2d(spearmanr(Z).statistic)) if len(ci) > 1 else np.ones((1, 1))
    r = np.nan_to_num(r, nan=0.0)
    ranking = []
    for j in np.argsort(mi)[::-1]:
        if all(r[j, c] < 0.95 for c in ranking):
            ranking.append(int(j))
        if len(ranking) == rank_top:
            break
    return [cand[j] for j in ranking], cand, mi


def build(name, a, G, out_dir):
    from sklearn.metrics import f1_score
    from sklearn.tree import DecisionTreeClassifier
    t0 = time.time()
    classes = task_classes(name)
    binary = len(classes) == 2
    sz, rare = slice_sizes(name, a)
    cats, names, kept, log1p = G["categories"], columns_of(G["categories"]), G["kept"], G["log1p"]
    col = {f: i for i, f in enumerate(names)}
    rows = {c: class_rows(a.pools, src, NUMERIC + CATEGORICAL, sz, benign=is_n and binary)
            for c, (_, src, is_n) in enumerate(classes)}
    counts = {cn: {p: int(len(rows[c][p])) for p in rows[c]} for c, (cn, _, _) in enumerate(classes)}

    unseen = {}

    def stack(part):
        frames = [(c, rows[c][part]) for c in rows if part in rows[c] and len(rows[c][part])]
        df = pd.concat([f for _, f in frames], ignore_index=True)
        unseen[part] = int(sum((~df[c].astype(str).isin(cats[c])).sum() for c in CATEGORICAL))
        X = encode(df, cats)
        li = [col[f] for f in log1p]
        X[:, li] = np.log1p(X[:, li])
        y = np.concatenate([np.full(len(f), c) for c, f in frames])
        lab = df["label"].astype(str).to_numpy()
        return X, y, lab

    S = {p: stack(p) for p in ("cand", "val", "sel", "test")}
    if binary:
        S["calib"], S["big"] = stack("calib"), stack("big")
    ki = [col[f] for f in kept]

    Xc, yc, _ = S["cand"]
    Xv, yv, _ = S["val"]
    stump = {}
    for f in kept:
        st = DecisionTreeClassifier(max_depth=1, random_state=0).fit(Xc[:, [col[f]]], yc)
        stump[f] = float(f1_score(yv, st.predict(Xv[:, [col[f]]]), average="macro"))
    flagged = [f for f in kept if stump[f] >= a.flag_f1]

    Xs, ys, _ = S["sel"]
    ranking, cand, mi = mrmr_ranking(Xs, ys, kept, col, a.rank_top, a.seed)

    # exact matches between test (and validation) rows and candidate rows in the eligible features
    def matches(part):
        key = lambda X: pd.util.hash_pandas_object(pd.DataFrame(X[:, ki]), index=False).to_numpy(np.uint64)
        C = pd.DataFrame({"h": key(S["cand"][0]), "y": S["cand"][1]}).drop_duplicates()
        P = pd.DataFrame({"h": key(S[part][0]), "y": S[part][1]})
        n_lab = P.h.map(C.groupby("h").size()).fillna(0)          # distinct candidate classes with this vector
        same = P.merge(C.assign(s=1), on=["h", "y"], how="left").s.fillna(0).to_numpy()
        return int((n_lab > 0).sum()), int((n_lab.to_numpy() - same > 0).sum())

    m_test, m_test_other = matches("test")
    m_val, _ = matches("val")

    os.makedirs(out_dir, exist_ok=True)
    arrays = {"X_cand": Xc[:, ki], "y_cand": yc, "label_cand": S["cand"][2],
              "X_val": Xv[:, ki], "y_val": yv, "label_val": S["val"][2],
              "X_test": S["test"][0][:, ki], "y_test": S["test"][1], "label_test": S["test"][2],
              "feature_names": np.array(kept)}
    if binary:
        arrays["X_calib"] = S["calib"][0][:, ki].astype(np.float32)
        arrays["X_benign_large"] = S["big"][0][:, ki].astype(np.float32)
    np.savez_compressed(os.path.join(out_dir, f"{name}.npz"), **arrays)
    info = {"task": name, "dataset": "ToN-IoT", "feature_set": "F2", "classes": [c for c, _, _ in classes],
            "y": "0..K-1 in class order", "class_sources": {c: [t for t, _ in src] for c, src, _ in classes},
            "slices": {"val": sz.n_val, "sel": sz.n_sel, "calib": sz.n_calib if binary else None, "cand": sz.n_cand,
                       "test": sz.n_test, "big": sz.n_big if binary else None, "rare_class_slices": rare},
            "rows_per_class": counts, "features_kept": kept, "log1p_applied": log1p,
            "global_preprocessing": G["source"], "unseen_category_values": unseen,
            "excluded_from_ranking(constant in selection pool)": [f for f in kept if f not in cand],
            "stump_val_macroF1": stump, f"flagged_by_stump(>={a.flag_f1:.2f})": flagged,
            "mRMR_ranking": ranking, "mRMR_on": "selection pool (disjoint from candidates, validation and test)",
            "MI_selection_pool": {cand[j]: float(mi[j]) for j in range(len(cand))}, "seed": a.seed,
            "exact_matches_with_candidates": {"test_rows": m_test, "test_rows_matching_another_class": m_test_other,
                                              "val_rows": m_val},
            "note": "X is cleaned, one-hot encoded and log-transformed but not scaled: scale on the training rows of "
                    "each run."}
    json.dump(info, open(os.path.join(out_dir, f"{name}.json"), "w"), indent=2)
    print(f"  {name}: {len(classes)} classes, slices val/sel {sz.n_val}/{sz.n_sel}, flagged {flagged}, top-4 "
          f"{ranking[:4]}, test rows equal to a candidate {m_test} ({m_test_other} of another class) "
          f"({time.time() - t0:.0f}s)")
    rows_rep = [{"task": name, "class": cn, **v} for cn, v in counts.items()]
    screen = [{"task": name, "feature": f, "stump_val_macroF1": stump[f], "flagged": f in flagged,
               "mRMR_rank": ranking.index(f) + 1 if f in ranking else None} for f in kept]
    return rows_rep, screen


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prepared", default="data/prepared/ton")
    p.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    p.add_argument("--n-val", type=int, default=500)
    p.add_argument("--n-sel", type=int, default=5000)
    p.add_argument("--rare-val", type=int, default=100, help="validation rows per class in tasks with backdoor/MITM")
    p.add_argument("--rare-sel", type=int, default=300, help="selection rows per class in tasks with backdoor/MITM")
    p.add_argument("--n-calib", type=int, default=10000)
    p.add_argument("--n-cand", type=int, default=20000)
    p.add_argument("--n-test", type=int, default=1000)
    p.add_argument("--n-big", type=int, default=50000)
    p.add_argument("--rank-top", type=int, default=12)
    p.add_argument("--flag-f1", type=float, default=0.90)
    p.add_argument("--n-global", type=int, default=50000, help="training rows PER TYPE for the global decisions")
    p.add_argument("--global-val", type=int, default=500, help="first rows per type excluded (validation; keep 500)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    a.pools = os.path.join(a.prepared, "pools")
    os.makedirs(os.path.join(a.prepared, "reports"), exist_ok=True)
    print("[ToN tasks] feature set F2 (all 33 inputs)")
    G = global_preprocessing(a)
    R, S = [], []
    for t in a.tasks:
        r, s = build(t, a, G, os.path.join(a.prepared, "tasks", "F2"))
        R += r; S += s
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300); pd.set_option("display.max_columns", 30)
    R = pd.DataFrame(R).fillna(0)
    R[R.columns[2:]] = R[R.columns[2:]].astype(int)
    R.to_csv(os.path.join(a.prepared, "reports", "20_task_rows.csv"), index=False)
    print(f"\nrows per task and class:\n{R.to_string(index=False)}")
    S = pd.DataFrame(S)
    for t, sub in S.groupby("task"):
        sub.to_csv(os.path.join(a.prepared, "reports", f"screening_F2_{t}.csv"), index=False)
    piv = S.pivot_table(index="feature", columns="task", values="stump_val_macroF1")
    top = piv[(piv >= 0.75).any(axis=1)].round(3)
    print(f"\nsingle-feature stump macro-F1 on validation, features reaching >= 0.75 in some task "
          f"({len(top)} of {len(piv)}); flagged if >= {a.flag_f1}:\n{top.to_string()}")


if __name__ == "__main__":
    main()
