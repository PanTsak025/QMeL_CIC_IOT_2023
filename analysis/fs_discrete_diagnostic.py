"""
Feature-selection diagnostic (PROTOCOL v1.6, issue 6.4; no training).

What the task builders implement (both datasets, identical code) is NOT textbook mRMR (which subtracts the mean
mutual information with already chosen features). It is:
    1. mutual information of every eligible feature with the class, on the standardised SELECTION pool
       (scikit-learn mutual_info_classif; every column treated as continuous: discrete_features defaults to False
       for dense input, so the ToN one-hot columns are estimated with the continuous kNN estimator),
    2. greedy ranking by decreasing MI, skipping a feature whose |Spearman rho| with an already ranked feature is
       >= 0.95 (correlation-based redundancy filter).
This script rebuilds every ToN selection pool with the builder's own code, then
    (a) reruns the original ranking and checks it reproduces the stored ranking (verification of the rebuild),
    (b) reruns it with the one-hot columns declared DISCRETE (numeric columns stay continuous),
and reports the top-4 and top-8 features of both, and their overlap.

    python analysis/fs_discrete_diagnostic.py --prepared data/prepared/ton --out results/audit
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "data"))
from build_tasks_ton import (CATEGORICAL, NUMERIC, class_rows, columns_of, encode, slice_sizes,  # noqa: E402
                             task_classes)


def ranking(Xs, ys, kept, col, top, seed, discrete):
    from scipy.stats import spearmanr
    from sklearn.feature_selection import mutual_info_classif
    from sklearn.preprocessing import StandardScaler
    cand = [f for f in kept if np.nanstd(Xs[:, col[f]]) > 0]
    Z = StandardScaler().fit_transform(Xs[:, [col[f] for f in cand]])
    mask = [f not in NUMERIC for f in cand] if discrete else False
    mi = mutual_info_classif(Z, ys, random_state=seed, discrete_features=mask)
    r = np.nan_to_num(np.abs(np.atleast_2d(spearmanr(Z).statistic)), nan=0.0)
    out = []
    for j in np.argsort(mi)[::-1]:
        if all(r[j, c] < 0.95 for c in out):
            out.append(int(j))
        if len(out) == top:
            break
    return [cand[j] for j in out]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepared", default="data/prepared/ton")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--out", default="results/audit")
    for k, v in (("n-val", 500), ("n-sel", 5000), ("rare-val", 100), ("rare-sel", 300), ("n-calib", 10000),
                 ("n-cand", 20000), ("n-test", 1000), ("n-big", 50000)):
        ap.add_argument(f"--{k}", type=int, default=v, help="as given to build_tasks_ton.py (defaults = the real build)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    G = json.load(open(os.path.join(a.prepared, "reports", "global_preprocessing_ton_F2.json")))
    cats, kept, log1p = G["categories"], G["kept"], G["log1p"]
    names = columns_of(cats)
    col = {f: i for i, f in enumerate(names)}
    bargs = type("A", (), {k: getattr(a, k) for k in ("n_val", "n_sel", "rare_val", "rare_sel", "n_calib", "n_cand",
                                                       "n_test", "n_big")})()
    rows = []
    for path in sorted(os.listdir(os.path.join(a.prepared, "tasks", "F2"))):
        if not path.endswith(".json"):
            continue
        info = json.load(open(os.path.join(a.prepared, "tasks", "F2", path)))
        task = info["task"]
        sz, _ = slice_sizes(task, bargs)
        classes = task_classes(task)
        frames = []
        for c, (_, src, is_n) in enumerate(classes):
            sel = class_rows(os.path.join(a.prepared, "pools"), src, NUMERIC + CATEGORICAL, sz,
                             benign=is_n and len(classes) == 2)["sel"]
            frames.append((c, sel))
        X = encode(pd.concat([f for _, f in frames], ignore_index=True), cats)
        li = [col[f] for f in log1p]
        X[:, li] = np.log1p(X[:, li])
        y = np.concatenate([np.full(len(f), c) for c, f in frames])
        seed = info.get("seed", 0)
        cont = ranking(X, y, kept, col, a.top, seed, False)
        disc = ranking(X, y, kept, col, a.top, seed, True)
        stored = info["mRMR_ranking"]
        rows.append({"task": task, "rebuild_reproduces_stored_top12": cont == stored[:len(cont)],
                     "top4_continuous (as used)": ", ".join(cont[:4]), "top4_one-hot_discrete": ", ".join(disc[:4]),
                     "top4_same_set": set(cont[:4]) == set(disc[:4]), "top4_shared": len(set(cont[:4]) & set(disc[:4])),
                     "top8_shared": len(set(cont[:8]) & set(disc[:8])),
                     "top8_continuous": ", ".join(cont[:8]), "top8_discrete": ", ".join(disc[:8])})
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(a.out, "feature_selection_discrete_diagnostic.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 90); pd.set_option("display.max_columns", 20)
    print(R[["task", "rebuild_reproduces_stored_top12", "top4_same_set", "top4_shared", "top8_shared"]].to_string(index=False))
    print()
    print(R[["task", "top4_continuous (as used)", "top4_one-hot_discrete"]].to_string(index=False))
    print(f"\nsaved {a.out}/feature_selection_discrete_diagnostic.csv")


if __name__ == "__main__":
    main()
