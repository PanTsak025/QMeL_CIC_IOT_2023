"""
Compare runs of the same tasks under different conditions (E2: feature sets and masking), paired by task and seed.

The task builder gives identical row slices in every feature set, and a seed draws the same training rows, so a run
under condition C and its reference R differ only in the features (or in the masked columns).

For every pair "C vs R":
  1. Change per model: test macro-F1 of C minus R (pooled over the comparison tasks: median, mean, wins, Wilcoxon p,
     Holm over all rows of the table) and the mean change per task.
  2. Do E1's conclusions survive? The key comparisons (P1 A12-A3, P2 A9-A12, P3 A7-A1 / A8-A2, P7 best quantum vs
     matched MLP and vs best classical) recomputed inside C and inside R. Best models are chosen on validation, from
     the arms that both runs contain.
  3. Features: which 4 features each condition used per task (from results/<run>/jobs/*.json).

    python analysis/compare_conditions.py \\
        --pair results/E2_F1_original results/E1_cic_main "F1 vs F2" \\
        --pair results/E2_F3_conservative results/E1_cic_main "F3 vs F2" \\
        --pair results/E2m_mask_construction results/E2_F1_original "F1 masked (Number, Tot sum) vs F1" \\
        --pair results/E2m_mask_environment results/E1_cic_main "F2 masked (TTL, HTTPS, IAT) vs F2" \\
        --out results/E2_analysis
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from summarise import CEILING, CLASSICAL, holm

KEY = [("P1", "A12", "A3"), ("P2", "A9", "A12"), ("P3", "A7", "A1"), ("P3", "A8", "A2"),
       ("P7", "best quantum", "MLP-matched"), ("P7", "best quantum", "best classical")]


def load(run, quantum_pool):
    M = pd.read_csv(os.path.join(run, "metrics.csv"))
    if "skipped" in M:
        M = M[M["skipped"].isna()]
    extra = []
    for label, pool in (("best quantum", quantum_pool), ("best classical", CLASSICAL)):
        S = M[M.model.isin(pool) & M.val_macro_f1.notna()]
        if len(S):
            b = S.loc[S.groupby(["task", "seed"]).val_macro_f1.idxmax()].copy()
            b["model"] = label
            extra.append(b)
    return pd.concat([M] + extra, ignore_index=True)


def features(run):
    rows = []
    for p in glob.glob(os.path.join(run, "jobs", "*.json")):
        j = json.load(open(p))
        task = os.path.basename(p).split("__q")[0]
        rows.append({"task": task, "features": ", ".join(j["features"]) +
                     (f"  [masked: {', '.join(j['masked'])}]" if j.get("masked") else "")})
    return pd.DataFrame(rows).drop_duplicates("task").set_index("task")["features"] if rows else pd.Series(dtype=str)


def paired(W, a, b):
    if a not in W or b not in W:
        return None
    d = (W[a] - W[b]).dropna()
    if d.empty:
        return None
    p = wilcoxon(d).pvalue if len(d) > 1 and not np.allclose(d, 0) else 1.0
    return {"median": np.median(d), "mean": d.mean(), "wins": f"{(d > 0).sum()}/{len(d)}", "p": p}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", nargs=3, action="append", metavar=("CONDITION_RUN", "REFERENCE_RUN", "LABEL"), required=True)
    ap.add_argument("--metric", default="macro_f1")
    ap.add_argument("--out", default="results/E2_analysis")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 90)
    change, per_task, concl = [], [], []
    for cond, ref, label in a.pair:
        mc, mr = (pd.read_csv(os.path.join(r, "metrics.csv")) for r in (cond, ref))
        pool = sorted((set(mc.model) & set(mr.model)) - set(CLASSICAL) - {"RF-all"})
        C, R = load(cond, pool), load(ref, pool)
        tasks = sorted((set(C.task) & set(R.task)) - CEILING)
        seeds = sorted(set(C.seed) & set(R.seed))
        key = lambda X: X[X.task.isin(tasks) & X.seed.isin(seeds)].pivot_table(index=["task", "seed"], columns="model",
                                                                                values=a.metric)
        WC, WR = key(C), key(R)
        for m in sorted(set(WC.columns) & set(WR.columns)):
            d = (WC[m] - WR[m]).dropna()
            if d.empty:
                continue
            p = wilcoxon(d).pvalue if len(d) > 1 and not np.allclose(d, 0) else 1.0
            change.append({"pair": label, "model": m, "pairs": len(d), "median_change": np.median(d),
                           "mean_change": d.mean(), "condition_better": f"{(d > 0).sum()}/{len(d)}", "p": p})
            per_task.append({"pair": label, "model": m, **d.groupby(level="task").mean().to_dict()})
        for pid, x, y in KEY:
            for name, W in (("condition", WC), ("reference", WR)):
                r = paired(W, x, y)
                if r:
                    concl.append({"pair": label, "id": pid, "comparison": f"{x} - {y}", "in": name, **r})
        fc, fr = features(cond), features(ref)
        print(f"\n=== {label}: features used (4 qubits) ===")
        print(pd.DataFrame({"condition": fc, "reference": fr}).to_string())

    T = pd.DataFrame(change)
    if len(T):
        T["p_holm"] = holm(T["p"])
    T.round(4).to_csv(os.path.join(a.out, "change_per_model.csv"), index=False)
    P = pd.DataFrame(per_task).round(3)
    P.to_csv(os.path.join(a.out, "change_per_task.csv"), index=False)
    K = pd.DataFrame(concl).round(4)
    K.to_csv(os.path.join(a.out, "conclusions_by_condition.csv"), index=False)
    print(f"\n=== 1. change of test {a.metric} per model (condition minus reference; comparison tasks, paired) ===")
    print(T.round(4).to_string(index=False))
    print("\n=== 1b. mean change per task ===")
    print(P.to_string(index=False))
    print("\n=== 2. do E1's conclusions hold inside each condition? (difference, wins, Wilcoxon p) ===")
    if len(K):
        print(K.pivot_table(index=["pair", "id", "comparison"], columns="in", values=["median", "wins", "p"],
                            aggfunc="first").to_string())
    print(f"\nsaved in {a.out}")


if __name__ == "__main__":
    main()
