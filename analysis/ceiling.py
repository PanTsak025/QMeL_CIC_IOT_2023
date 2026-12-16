"""
The ceiling group, by the frozen rule (PROTOCOL 0, v1.4), identical for both datasets:

    a task is in the ceiling group if ONE feature alone separates it: the best single-feature stump (depth-1 tree fit
    on the task's training candidates WITH BALANCED CLASS WEIGHTS, macro-F1 on its VALIDATION rows) reaches >= 0.90,
    compared UNROUNDED.

Why balanced weights (PROTOCOL v1.4, clarified before E3 ran): the candidates of the rare ToN classes are imbalanced
(MITM 390 vs 20,000 normal; backdoor 506). An unweighted stump then favours the majority class: MITM scored 0.3333,
which is "predict normal everywhere" on balanced validation rows, not the separability of any feature. With equal
class counts (every CIC E1 task, most ToN tasks) the weights are equal, so the result is the same as before.

The stumps are recomputed here from the task data (<prepared>/tasks/<feature set>/<task>.npz: X_cand, y_cand,
X_val, y_val); the unweighted scores stored in the task .json (key "stump_val_macroF1") are printed alongside.
Features reaching >= 0.90 (balanced) are listed too: the protocol's artefact flag.
Tasks less than --near below the threshold are listed as near-threshold cases (reported, not excluded).

    python analysis/ceiling.py --prepared data/prepared/cic --feature-set F2 --tasks <the E1 tasks>
    python analysis/ceiling.py --prepared data/prepared/ton --feature-set F2
Writes <prepared>/reports/ceiling_<feature set>.json, which summarise.py and sweep.py read with --ceiling-json.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

THRESHOLD = 0.90


def balanced_stumps(npz):
    """Validation macro-F1 of a depth-1 tree per feature, fit on the candidates with balanced class weights."""
    from sklearn.metrics import f1_score
    from sklearn.tree import DecisionTreeClassifier
    d = np.load(npz, allow_pickle=False)
    Xc, yc, Xv, yv = d["X_cand"], d["y_cand"].astype(int), d["X_val"], d["y_val"].astype(int)
    out = {}
    for j, name in enumerate(str(n) for n in d["feature_names"]):
        st = DecisionTreeClassifier(max_depth=1, random_state=0, class_weight="balanced").fit(Xc[:, [j]], yc)
        out[name] = float(f1_score(yv, st.predict(Xv[:, [j]]), average="macro"))
    return out


def counts_of(npz):
    y = np.load(npz, allow_pickle=False)["y_cand"].astype(int)
    return "/".join(str(int((y == c).sum())) for c in sorted(set(y)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--feature-set", default="F2")
    ap.add_argument("--tasks", nargs="*", help="restrict to these tasks (default: every screened task)")
    ap.add_argument("--near", type=float, default=0.01)
    a = ap.parse_args()
    rep = os.path.join(a.prepared, "reports")
    os.makedirs(rep, exist_ok=True)
    tdir = os.path.join(a.prepared, "tasks", a.feature_set)
    rows = []
    for p in sorted(glob.glob(os.path.join(tdir, "*.json"))):
        info = json.load(open(p))
        task = info.get("task", os.path.basename(p)[:-5])
        if (a.tasks and task not in a.tasks) or "stump_val_macroF1" not in info:
            continue
        stored = info["stump_val_macroF1"]
        bal = balanced_stumps(p[:-5] + ".npz")
        f = max(bal, key=bal.get)
        v = float(bal[f])
        fs = max(stored, key=stored.get)
        rows.append({"task": task, "best_feature": f, "best_stump_val_macroF1": v, "ceiling": v >= THRESHOLD,
                     "near_threshold": THRESHOLD - a.near <= v < THRESHOLD,
                     "stored_unweighted_best": f"{fs} {float(stored[fs]):.6f}",
                     "flagged_features(>=0.90)": [k for k in sorted(bal, key=bal.get, reverse=True) if bal[k] >= THRESHOLD],
                     "class_counts_cand": counts_of(p[:-5] + ".npz")})
    if not rows:
        raise FileNotFoundError(f"no task files with stump scores in {tdir}")
    missing = sorted(set(a.tasks or []) - {r["task"] for r in rows})
    if missing:
        raise FileNotFoundError(f"no task file for {missing} in {tdir}")
    R = pd.DataFrame(rows).sort_values("best_stump_val_macroF1", ascending=False)
    pd.set_option("display.width", 200); pd.set_option("display.precision", 6)
    print(f"rule: ceiling <=> best single-feature stump (balanced class weights) macro-F1 on validation >= "
          f"{THRESHOLD} (unrounded)\n")
    print(R.to_string(index=False))
    out = {"rule": f"best single-feature stump (fit on candidates, balanced class weights) macro-F1 on validation "
                   f">= {THRESHOLD}, unrounded",
           "feature_set": a.feature_set, "threshold": THRESHOLD,
           "ceiling": R.task[R.ceiling].tolist(), "near_threshold": R.task[R.near_threshold].tolist(),
           "per_task": R.to_dict(orient="records")}
    path = os.path.join(rep, f"ceiling_{a.feature_set}.json")
    json.dump(out, open(path, "w"), indent=2)
    print(f"\nceiling group: {out['ceiling'] or 'none'}; near threshold (reported, not excluded): "
          f"{out['near_threshold'] or 'none'}\nsaved {path}")


if __name__ == "__main__":
    main()
