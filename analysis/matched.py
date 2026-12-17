"""
Diagnostic (PROTOCOL v1.4): performance on test rows that REPEAT a training row vs rows that do not, in what the
models see. No model is retrained: the predictions are rebuilt from the saved test scores (results/<run>/scores).

For each job, the training subset and the test set are rebuilt exactly as in the runner (arms.prepare). Each test row
falls into one of three groups, by its angle-encoded vector (the input of every quantum readout and of the classical
models; RF-all, which sees all features, is a reference only):
    unmatched      no training row has the same vector                        -> a genuinely new input
    matched        some training row has the same vector, all of its class   -> recognisable
    contradicted   some training row with the same vector has another class  -> ambiguous
Per model and group: balanced accuracy (mean recall over the classes present in the group; robust when a group holds
mostly one class) and accuracy. The overall macro-F1 is recomputed from the saved scores and checked against
metrics.csv, which proves that the rows are aligned.
"best quantum" / "best classical" are chosen per (task, seed) on validation macro-F1, as in summarise.py.

    python analysis/matched.py --config experiments/configs/E3_ton_main.json --results results/E3_ton_main \
        --ceiling-json data/prepared/ton/reports/ceiling_F2.json
    python analysis/matched.py --config experiments/configs/E1_cic_main.json --results results/E1_cic_main \
        --ceiling-json data/prepared/cic/reports/ceiling_F2.json
Writes <results>/analysis/matched_per_job.csv, matched_summary.csv, matched_gap.csv.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from qmelnids.arms import DEFAULTS, prepare  # noqa: E402
from summarise import CLASSICAL, QUANTUM  # noqa: E402

GROUPS = ["unmatched", "matched", "contradicted"]


def keys(X):
    return pd.util.hash_pandas_object(pd.DataFrame(np.ascontiguousarray(X)), index=False).to_numpy(np.uint64)


def row_groups(A_tr, y_tr, A_te, y_te):
    lab = pd.DataFrame({"h": keys(A_tr), "y": y_tr}).drop_duplicates().groupby("h").y.apply(set)
    g = []
    for h, y in zip(keys(A_te), y_te):
        if h not in lab.index:
            g.append("unmatched")
        else:
            g.append("contradicted" if lab[h] - {int(y)} else "matched")
    return np.array(g)


def predict(s):
    return s.argmax(axis=1) if s.ndim == 2 else (s >= 0).astype(int)


def balanced_acc(y, p):
    cls = np.unique(y)
    return float(np.mean([(p[y == c] == c).mean() for c in cls])) if len(cls) else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--ceiling-json", help="tasks to leave out of the pooled summary (frozen ceiling rule)")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    s = {**DEFAULTS, **cfg.get("settings", {})}
    grid = [tuple(j) for j in cfg["jobs"]] if "jobs" in cfg else \
        list(itertools.product(cfg["tasks"], cfg["qubits"], cfg["n_train"], cfg["seeds"]))
    M = pd.read_csv(os.path.join(a.results, "metrics.csv"))
    if "skipped" in M:
        M = M[M["skipped"].isna()]
    ceiling = set(json.load(open(a.ceiling_json))["ceiling"]) if a.ceiling_json else set()

    rows, worst_check = [], 0.0
    for task, q, n, seed in grid:
        jid = f"{task}__q{q}__n{n}__s{seed}"
        path = os.path.join(a.results, "scores", jid + ".npz")
        if not os.path.exists(path):
            print(f"  missing scores for {jid}; skipped")
            continue
        P = prepare(os.path.join(cfg["task_dir"], task), q, n, seed, s)
        yt = P["T"]["yt"]
        grp = row_groups(P["A_tr"], P["y_tr"], P["A"]["te"], yt)
        S = np.load(path, allow_pickle=False)
        Mj = M[M.job == jid].set_index("model")
        for k in S.files:
            if not k.startswith("test:"):
                continue
            model = k[5:]
            p = predict(S[k])
            f1 = f1_score(yt, p, average="macro")
            if model in Mj.index:                               # alignment check against metrics.csv
                worst_check = max(worst_check, abs(f1 - float(Mj.loc[model, "macro_f1"])))
            r = {"task": task, "qubits": q, "n_train": n, "seed": seed, "model": model, "binary": S[k].ndim == 1,
                 "macro_f1_all": f1}
            for g in GROUPS:
                m = grp == g
                r[f"share_{g}_%"] = 100 * m.mean()
                r[f"bacc_{g}"] = balanced_acc(yt[m], p[m]) if m.any() else np.nan
                r[f"acc_{g}"] = float((p[m] == yt[m]).mean()) if m.any() else np.nan
            rows.append(r)
    R = pd.DataFrame(rows)
    print(f"alignment check: largest |macro-F1 recomputed - metrics.csv| = {worst_check:.2e} (must be ~0)")
    if worst_check > 1e-9:
        raise RuntimeError("saved scores do not reproduce metrics.csv: rows are not aligned")

    # best quantum / best classical per (task, seed), chosen on validation macro-F1 (as in summarise.py)
    key = ["task", "qubits", "n_train", "seed"]
    for label, pool in (("best quantum", QUANTUM), ("best classical", CLASSICAL)):
        V = M[M.model.isin(pool) & M.val_macro_f1.notna()]
        best = V.loc[V.groupby(key).val_macro_f1.idxmax(), key + ["model"]].rename(columns={"model": "chosen"})
        pick = R.merge(best, on=key)
        pick = pick[pick.model == pick.chosen].drop(columns="chosen").assign(model=label)
        R = pd.concat([R, pick], ignore_index=True)

    out = os.path.join(a.results, "analysis")
    os.makedirs(out, exist_ok=True)
    R.round(4).to_csv(os.path.join(out, "matched_per_job.csv"), index=False)

    cols = [f"share_{g}_%" for g in GROUPS] + [f"bacc_{g}" for g in GROUPS]
    S = R.groupby(["task", "model"])[cols].mean().round(3)
    S.to_csv(os.path.join(out, "matched_summary.csv"))
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400); pd.set_option("display.max_columns", 30)
    shares = R[R.model == "best classical"].groupby("task")[[f"share_{g}_%" for g in GROUPS]].mean().round(1)
    print(f"\n=== share of test rows per group (mean over seeds) ===\n{shares.to_string()}")
    show = ["best quantum", "best classical", "MLP-matched", "RF", "RBF-SVM", "A2", "A7", "A8", "A12"]
    piv = S.reset_index()
    piv = piv[piv.model.isin(show)].set_index(["task", "model"])[[f"bacc_{g}" for g in GROUPS]]
    print(f"\n=== balanced accuracy per group (mean over seeds) ===\n{piv.to_string()}")

    # the quantum-classical gap on new vs repeated rows, paired by (task, seed)
    comp = [t for t in sorted(set(R.task)) if t not in ceiling]
    gaps = []
    for grp_name, tasks in (("binary", [t for t in comp if R[R.task == t].binary.iloc[0]]),
                            ("multiclass", [t for t in comp if not R[R.task == t].binary.iloc[0]])):
        if not tasks:
            continue
        W = R[R.task.isin(tasks)].set_index(key + ["model"])
        for other in ("best classical", "MLP-matched"):
            for g in ("unmatched", "matched"):
                c = f"bacc_{g}"
                a_ = W.xs("best quantum", level="model")[c]
                b_ = W.xs(other, level="model")[c]
                d = (a_ - b_).dropna()
                if len(d):
                    gaps.append({"group": grp_name, "comparison": f"best quantum - {other}", "test rows": g,
                                 "pairs": len(d), "median_diff": round(float(d.median()), 4),
                                 "mean_diff": round(float(d.mean()), 4), "wins": f"{(d > 0).sum()}/{len(d)}"})
    G = pd.DataFrame(gaps)
    G.to_csv(os.path.join(out, "matched_gap.csv"), index=False)
    print(f"\n=== quantum vs classical on NEW (unmatched) vs REPEATED (matched) test rows; balanced accuracy, paired "
          f"by task and seed; tasks without the ceiling group ===\n{G.to_string(index=False)}")
    print(f"\nsaved matched_per_job.csv, matched_summary.csv, matched_gap.csv in {out}")


if __name__ == "__main__":
    main()
