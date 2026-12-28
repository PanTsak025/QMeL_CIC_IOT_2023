"""
E17 — QMeL-FT encodings read by the QSVM and by the fidelity rule (PROTOCOL v1.7). NO encoding is trained here.

What it does. E1, E3 and E14 saved the encoding of every fine-tuned VQC (results/<run>/params/<job>.npz, keys
"finetuned:hs:*" and "finetuned:normalized:*"). For every task and seed this script loads that encoding, throws the
VQC readout away, and fits the same QSVM as arms A2/A5/A8/A14 on it (same training rows, same C grid, C chosen on
validation macro-F1). It is the exact analogue of A14, which does this for the end-to-end encoding.

    A17  HS-QMeL -> fine-tuned with the VQC -> QSVM            A19  the same encoding -> fidelity rule
    A18  normalised QMeL -> fine-tuned with the VQC -> QSVM    A20  the same encoding -> fidelity rule

Safety check. A2, A5, A8 and A14 are recomputed from the saved encodings first; their test macro-F1 must equal
metrics.csv, otherwise the script stops. This shows that rows, angles, parameters and the SVM are the original ones.

Comparisons (fixed before any result was seen):
  VQC family       V1 A11-A9   V2 A10-A6   V3 A11-A3   V4 A11-A12   V5 A11-A10
                   V6 A11-A12x900   V7 A10-A12x900   (equal number of updates; needs the E12 runs)
  QSVM family      Q1 A18-A8   Q2 A17-A5   Q3 A18-A2   Q4 A18-A14   Q5 A18-A17
  Fidelity family  F1 A20-A7   F2 A19-A4   F3 A20-A1   F4 A20-A13   F5 A20-A19
Binary and multiclass tasks are never pooled. Per family: mean difference, tasks won, seed-level Wilcoxon with Holm
over the family's comparisons (task x seed pairs), and the exact task-level Wilcoxon with Holm.
Caveat: A17/A18 used 300 + 600 encoding updates, A14 used 600. Q4 and F4 are therefore not equal-budget.

    python analysis/ft_qsvm.py --main-run results/E1_cic_main --pooled-run results/E14_cic_allattacks \
        --budget-runs results/E12_cic_budget results/E12_cic_budget_pooled --out results/E17_cic
    python analysis/ft_qsvm.py --main-run results/E3_ton_main --pooled-run results/E14_ton_allattacks \
        --budget-runs results/E12_ton_budget --out results/E17_ton
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from qmelnids import encoding as enc  # noqa: E402
from qmelnids.arms import DEFAULTS, prepare  # noqa: E402
from qmelnids.metrics import binary_metrics, multiclass_metrics  # noqa: E402
from qmelnids.training import fidelity_scores, qsvm, reference_states  # noqa: E402

CHECK = {"A2": "fixed", "A5": "hs", "A8": "normalized", "A14": "e2e"}
NEW_QSVM = {"A17": "finetuned:hs", "A18": "finetuned:normalized"}
NEW_FID = {"A19": "finetuned:hs", "A20": "finetuned:normalized"}
FAMILIES = {"VQC": [("V1", "A11", "A9"), ("V2", "A10", "A6"), ("V3", "A11", "A3"), ("V4", "A11", "A12"),
                    ("V5", "A11", "A10"), ("V6", "A11", "A12x900"), ("V7", "A10", "A12x900")],
            "QSVM": [("Q1", "A18", "A8"), ("Q2", "A17", "A5"), ("Q3", "A18", "A2"), ("Q4", "A18", "A14"),
                     ("Q5", "A18", "A17")],
            "Fidelity": [("F1", "A20", "A7"), ("F2", "A19", "A4"), ("F3", "A20", "A1"), ("F4", "A20", "A13"),
                         ("F5", "A20", "A19")]}
LABEL = {"A1": "fixed + fidelity", "A2": "fixed + QSVM", "A3": "fixed + VQC", "A4": "HS-QMeL + fidelity",
         "A5": "HS-QMeL + QSVM", "A6": "HS-QMeL + VQC (frozen)", "A7": "norm. QMeL + fidelity",
         "A8": "norm. QMeL + QSVM", "A9": "norm. QMeL + VQC (frozen)", "A10": "HS-QMeL-FT + VQC",
         "A11": "norm. QMeL-FT + VQC", "A12": "end-to-end + VQC", "A12x900": "end-to-end 900 + VQC", "A13": "end-to-end + fidelity",
         "A14": "end-to-end + QSVM", "A17": "HS-QMeL-FT + QSVM", "A18": "norm. QMeL-FT + QSVM",
         "A19": "HS-QMeL-FT + fidelity", "A20": "norm. QMeL-FT + fidelity", "RBF-SVM": "RBF-SVM", "RF": "random forest"}


def holm(p):
    p = np.asarray(p, float)
    out, run = np.full(len(p), np.nan), 0.0
    idx = [i for i in np.argsort(p) if not np.isnan(p[i])]
    for r, i in enumerate(idx):
        run = max(run, (len(idx) - r) * p[i])
        out[i] = min(1.0, run)
    return out


def wtest(d, **kw):
    d = np.asarray(d, float)
    return np.nan if len(d) < 2 or np.all(d == 0) else float(wilcoxon(d, zero_method="wilcox", **kw).pvalue)


def run_config(run):
    cfg = json.load(open(os.path.join(run, "settings.json")))["config"]
    return cfg, {**DEFAULTS, **cfg.get("settings", {})}


def one_job(prefix, q, n, seed, s, params):
    """Test/validation macro-F1 of the check arms and the new arms for one (task, seed)."""
    P = prepare(prefix, q, n, seed, s)
    K, A, y, yv, yt = P["K"], P["A"], P["y_tr"], P["T"]["yv"], P["T"]["yt"]
    cfg = enc.MapConfig(q, s["layers"])
    f1 = lambda t, z: (binary_metrics(t, z) if K == 2 else multiclass_metrics(t, z, K))["macro_f1"]
    rows = []
    for arm, key in {**CHECK, **NEW_QSVM, **NEW_FID}.items():
        if f"{key}:theta" not in params:
            continue
        prm = {"theta": params[f"{key}:theta"], "scale": params[f"{key}:scale"]}
        C = np.nan
        if arm in NEW_FID:
            refs = reference_states(cfg, prm, P["A_tr"], y, K, s["n_ref"], seed)
            fn = lambda X: fidelity_scores(cfg, prm, refs, X)
        else:
            fn, C = qsvm(cfg, prm, P["A_tr"], y, A["va"], yv, s["qsvm_C"], seed)
        rows.append({"seed": seed, "model": arm, "macro_f1": f1(yt, fn(A["te"])), "val_macro_f1": f1(yv, fn(A["va"])),
                     "C": C, "n_classes": K})
    return rows


def compute(run, tasks, task_dir=None, tol=1e-9):
    """New arms for the given tasks of one run; stops if a recomputed check arm differs from metrics.csv."""
    cfg, s = run_config(run)
    q, n = cfg["qubits"][0], cfg["n_train"][0]
    if len(cfg["qubits"]) != 1 or len(cfg["n_train"]) != 1:
        raise SystemExit(f"[stop] {run}: one qubit count and one training size expected")
    M = pd.read_csv(os.path.join(run, "metrics.csv"))
    out, worst, checked = [], 0.0, 0
    for task in tasks:
        for seed in cfg["seeds"]:
            path = os.path.join(run, "params", f"{task}__q{q}__n{n}__s{seed}.npz")
            if not os.path.exists(path):
                raise SystemExit(f"[stop] missing {path}")
            with np.load(path, allow_pickle=False) as z:
                params = {k: z[k] for k in z.files}
            rows = one_job(os.path.join(task_dir or cfg["task_dir"], task), q, n, seed, s, params)
            if not {"A17", "A18"} <= {r["model"] for r in rows}:
                raise SystemExit(f"[stop] {path} has no fine-tuned encodings (A10/A11 not run?)")
            for r in rows:
                if r["model"] in CHECK:
                    ref = M[(M.task == task) & (M.seed == seed) & (M.model == r["model"])]
                    if len(ref) != 1:
                        continue
                    d = abs(float(ref.macro_f1.iloc[0]) - r["macro_f1"])
                    worst, checked = max(worst, d), checked + 1
                    if d > tol:
                        raise SystemExit(f"[stop] {task} seed {seed} {r['model']}: recomputed macro-F1 {r['macro_f1']:.6f}"
                                         f" but metrics.csv says {float(ref.macro_f1.iloc[0]):.6f}")
                else:
                    out.append({"task": task, **r})
        print(f"  {task}: done", flush=True)
    if not checked:
        raise SystemExit(f"[stop] {run}: no check arm (A2, A5, A8, A14) found, nothing can be verified")
    print(f"[check] {os.path.basename(os.path.normpath(run))}: {checked} original QSVM results recomputed; "
          f"largest difference {worst:.1e}")
    old = M[M.task.isin(tasks) & M.model.isin(LABEL)][["task", "seed", "model", "macro_f1", "val_macro_f1"]].copy()
    k = {r["task"]: r["n_classes"] for r in out}
    old["n_classes"] = old.task.map(k)
    return pd.concat([old, pd.DataFrame(out)], ignore_index=True)


def add_budget(D, run, main_tasks, pooled, s_pooled):
    """Append A12x900. The pooled task is taken only if D lacks it and the run used the corrected E14 sampling."""
    s = run_config(run)[1]
    same = all(s[k] == s_pooled[k] for k in ("val_order", "train_stratify"))
    have = set(D[D.model == "A12x900"].task)
    want = [t for t in main_tasks + (pooled if same else []) if t not in have]
    M = pd.read_csv(os.path.join(run, "metrics.csv"))
    M = M[(M.model == "A12x900") & M.task.isin(want)][["task", "seed", "model", "macro_f1", "val_macro_f1"]].copy()
    k = D.drop_duplicates("task").set_index("task").n_classes
    M["n_classes"] = M.task.map(k)
    print(f"[budget] {os.path.basename(os.path.normpath(run))}: {len(M)} A12x900 results for {M.task.nunique()} tasks")
    return pd.concat([D, M], ignore_index=True)


def compare(D):
    rows = []
    for kind, sub in (("binary", D[D.n_classes == 2]), ("multiclass", D[D.n_classes > 2])):
        if sub.empty:
            continue
        W = sub.pivot(index=["task", "seed"], columns="model", values="macro_f1")
        for fam, comps in FAMILIES.items():
            block = []
            for cid, a, b in comps:
                if a not in W or b not in W:
                    continue
                d = (W[a] - W[b]).dropna()
                t = d.groupby("task").mean()
                block.append({"tasks": kind, "family": fam, "id": cid, "comparison": f"{LABEL[a]}  minus  {LABEL[b]}",
                              "mean_diff": t.mean(), "median_pair_diff": d.median(),
                              "tasks_better": f"{int((t > 0).sum())}/{len(t)}",
                              "pairs_better": f"{int((d > 0).sum())}/{len(d)}",
                              "p_seed": wtest(d), "p_task": wtest(t, method="exact") if len(t) >= 5 else np.nan})
            if block:
                b = pd.DataFrame(block)
                b["p_seed_holm"], b["p_task_holm"] = holm(b.p_seed), holm(b.p_task)
                rows.append(b)
    return pd.concat(rows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--main-run", required=True)
    ap.add_argument("--pooled-run", required=True, help="E14 run: replaces the pooled task of the main run")
    ap.add_argument("--task-dir", default=None, help="default: the task_dir in the run's settings.json")
    ap.add_argument("--budget-runs", nargs="*", default=[],
                    help="E12 runs with A12x900 for the tasks of the main run (pooled task: only if E14 lacks it)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pooled = run_config(a.pooled_run)[0]["tasks"]
    main_tasks = [t for t in run_config(a.main_run)[0]["tasks"] if t not in pooled]
    D = pd.concat([compute(a.main_run, main_tasks, a.task_dir), compute(a.pooled_run, pooled, a.task_dir)],
                  ignore_index=True)
    for run in a.budget_runs:
        D = add_budget(D, run, main_tasks, pooled, run_config(a.pooled_run)[1])
    if D.duplicated(["task", "seed", "model"]).any():
        raise SystemExit("[stop] duplicate task/seed/model rows")
    os.makedirs(a.out, exist_ok=True)
    D.to_csv(os.path.join(a.out, "macro_f1_long.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_columns", 50, "display.max_colwidth", 80)
    T = D.pivot_table(index="model", columns="task", values="macro_f1", aggfunc="mean")
    T = T.reindex([m for m in LABEL if m in T.index])
    T.insert(0, "arm", [LABEL[m] for m in T.index])
    T["MEAN"] = T.drop(columns="arm").mean(axis=1)
    T.to_csv(os.path.join(a.out, "table_macro_f1.csv"))
    print("\n=== Test macro-F1 (mean over seeds; pooled task from E14) ===")
    print(T.round(3).to_string())
    Cmp = compare(D)
    Cmp.to_csv(os.path.join(a.out, "comparisons.csv"), index=False)
    for (kind, fam), g in Cmp.groupby(["tasks", "family"], sort=False):
        print(f"\n=== {fam} readout, {kind} tasks ===")
        print(g.drop(columns=["tasks", "family"]).round(4).to_string(index=False))
    print(f"\n[written] {a.out}/macro_f1_long.csv, table_macro_f1.csv, comparisons.csv")


if __name__ == "__main__":
    main()
