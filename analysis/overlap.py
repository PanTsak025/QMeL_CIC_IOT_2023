"""
Diagnostic (PROTOCOL v1.4): how often a held-out row has EXACTLY the representation of a training row, in what the
models actually see. Nothing is changed: the split, the rows and the models stay as they are.

The cleaning guarantees that no record (all inputs) is in both training and test. A job, however, uses only
    reduced     the q selected features (mRMR top-q), and then
    angles      those features mapped to [0, pi] with the training rows' 1st/99th percentiles (clipped).
Different records can coincide there: a coarse feature or clipping at the percentiles can make two rows identical.
For every job (task, qubits, training size, seed) this script rebuilds exactly the training subset and the
held-out sets of the runner (arms.prepare, the same function) and reports, per representation and held-out set:
    match_%            held-out rows equal to at least one training row
    match_other_%      held-out rows equal to a training row of ANOTHER class (contradicting evidence)
    distinct_train_%   distinct training vectors / training rows
No model is trained, so it runs in seconds per job and can be applied to finished runs (CIC and ToN).

    python analysis/overlap.py --config experiments/configs/E3_ton_main.json --out results/E3_ton_main/analysis
    python analysis/overlap.py --config experiments/configs/E1_cic_main.json --out results/E1_cic_main/analysis
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from qmelnids.arms import DEFAULTS, prepare  # noqa: E402


def keys(X):
    return pd.util.hash_pandas_object(pd.DataFrame(np.ascontiguousarray(X)), index=False).to_numpy(np.uint64)


def overlap(X_tr, y_tr, X_ho, y_ho):
    C = pd.DataFrame({"h": keys(X_tr), "y": y_tr})
    labels = C.drop_duplicates().groupby("h").y.apply(set)
    h = keys(X_ho)
    hit = np.isin(h, labels.index.to_numpy())
    other = np.array([bool(labels[k] - {y}) if m else False for k, y, m in zip(h, y_ho, hit)])
    return {"match_%": 100 * hit.mean(), "match_other_%": 100 * other.mean(),
            "distinct_train_%": 100 * C.h.nunique() / len(C)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    s = {**DEFAULTS, **cfg.get("settings", {})}
    grid = [tuple(j) for j in cfg["jobs"]] if "jobs" in cfg else \
        list(itertools.product(cfg["tasks"], cfg["qubits"], cfg["n_train"], cfg["seeds"]))
    rows = []
    for task, q, n, seed in grid:
        P = prepare(os.path.join(cfg["task_dir"], task), q, n, seed, s)
        T, cols = P["T"], P["cols"]
        red_tr = P["X_tr_all"][:, cols]
        sets = {"test": (P["X_te_all"][:, cols], P["A"]["te"], T["yt"]),
                "validation": (P["X_va_all"][:, cols], P["A"]["va"], T["yv"])}
        for part, (red, ang, y) in sets.items():
            for rep, (Xtr, Xho) in {"reduced": (red_tr, red), "angles": (P["A_tr"], ang)}.items():
                rows.append({"task": task, "qubits": q, "n_train": n, "seed": seed, "held_out": part,
                             "representation": rep, "features": "|".join(P["features"]),
                             **overlap(Xtr, P["y_tr"], Xho, y)})
    R = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    R.round(3).to_csv(os.path.join(a.out, "overlap_per_job.csv"), index=False)
    S = R.groupby(["task", "qubits", "n_train", "held_out", "representation"])[
        ["match_%", "match_other_%", "distinct_train_%"]].mean().round(2)
    S.to_csv(os.path.join(a.out, "overlap_summary.csv"))
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 500)
    print(f"[{cfg['name']}] {len(grid)} jobs; mean over seeds (test rows; validation in the csv):")
    print(S.xs("test", level="held_out").unstack("representation").to_string())
    print(f"\nsaved {os.path.join(a.out, 'overlap_per_job.csv')} and overlap_summary.csv")


if __name__ == "__main__":
    main()
