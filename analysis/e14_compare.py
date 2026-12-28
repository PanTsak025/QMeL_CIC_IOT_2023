"""
E14: original vs corrected pooled task (PROTOCOL v1.6). Original results are never modified.

1. Builds a MERGED results folder: the original run's metrics.csv and geometry.csv with the pooled task's rows
   replaced by the corrected run's rows (every other task is unaffected and kept). The validated analysis scripts
   (summarise.py, task_level.py, geometry_within.py, sweep.py, compare_conditions.py) then run on it unchanged.
   --extra-orig adds other original runs (e.g. E12) with their pooled-task rows replaced by the corrected rows of
   the same models (A12x900 in E14_ton_allattacks).
2. Prints and saves, for the pooled task:
   - family composition of the training subset, the QMeL/geometry validation subset and the test set, original
     (rebuilt with the original sampler from the task file) vs corrected (as recorded by every E14 job);
   - per model: macro-F1, validation macro-F1, ROC-AUC, DR@1%FPR, DR@0.1%FPR, original vs corrected, with the
     paired difference over seeds (median, wins);
   - with --valonly: the QMeL arms in the original, validation-only and fully corrected runs (separates the
     validation correction from the training-composition correction);
   - geometry per representation (D_HS, trace distance, normalised overlap, KTA, purity), original vs corrected.

    python analysis/e14_compare.py --orig results/E1_cic_main --corrected results/E14_cic_allattacks \
        --valonly results/E14v_cic_valonly --task AllAttacks_vs_Benign --task-dir data/prepared/cic/tasks/F2 \
        --merged-out results/E1_cic_main_E14corrected
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
METRICS = ["macro_f1", "val_macro_f1", "roc_auc", "DR@1%FPR", "DR@0.1%FPR"]
GEOM = ["D_HS", "trace_distance", "normalised_overlap", "KTA", "purity"]


def read(run, name):
    p = os.path.join(run, name)
    if not os.path.exists(p):
        return None
    D = pd.read_csv(p)
    if name == "metrics.csv" and "skipped" in D:
        D = D[D["skipped"].isna()]
    return D


def merge(orig, corr, task, models=None):
    """orig rows of `task` (for `models` if given) replaced by corr rows."""
    corr = corr[corr.task == task]
    if models is not None:
        corr = corr[corr.model.isin(models)]
        drop = (orig.task == task) & orig.model.isin(set(corr.model))
    else:
        drop = orig.task == task
    return pd.concat([orig[~drop], corr], ignore_index=True)


def paired(A, B, key, col):
    W = A[key + [col]].merge(B[key + [col]], on=key, suffixes=("_orig", "_corr"))
    d = (W[f"{col}_corr"] - W[f"{col}_orig"]).dropna()
    return W, d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--orig", required=True)
    ap.add_argument("--corrected", required=True)
    ap.add_argument("--valonly")
    ap.add_argument("--task", required=True)
    ap.add_argument("--task-dir", help="task folder (to rebuild the original sampling); optional")
    ap.add_argument("--merged-out", required=True)
    ap.add_argument("--extra-orig", nargs="*", default=[], help="other original runs to merge (e.g. E12)")
    a = ap.parse_args()
    out = os.path.join(a.corrected, "analysis"); os.makedirs(out, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300); pd.set_option("display.max_columns", 30)

    Mo, Mc = read(a.orig, "metrics.csv"), read(a.corrected, "metrics.csv")
    Go, Gc = read(a.orig, "geometry.csv"), read(a.corrected, "geometry.csv")
    shared = sorted(set(Mo[Mo.task == a.task].model) & set(Mc.model))
    if set(Mo[Mo.task == a.task].model) - set(Mc.model):
        print(f"[!] models of the original pooled task without corrected rows (kept as original): "
              f"{sorted(set(Mo[Mo.task == a.task].model) - set(Mc.model))}")
    # ---- 1. merged folder
    os.makedirs(a.merged_out, exist_ok=True)
    M = merge(Mo, Mc, a.task, shared)
    for r in a.extra_orig:                                   # e.g. E12: A12x900 rows for every task
        X = read(r, "metrics.csv")
        X = merge(X, Mc, a.task, sorted(set(X.model) & set(Mc.model)))
        M = pd.concat([M, X[~X.model.isin(set(M.model))]], ignore_index=True)
    M.to_csv(os.path.join(a.merged_out, "metrics.csv"), index=False)
    if Go is not None and Gc is not None:
        merge(Go, Gc, a.task).to_csv(os.path.join(a.merged_out, "geometry.csv"), index=False)
    json.dump({"original": a.orig, "corrected": a.corrected, "task_replaced": a.task, "extra_original": a.extra_orig,
               "note": "metrics/geometry of the original run with the pooled task replaced by E14 (PROTOCOL v1.6)"},
              open(os.path.join(a.merged_out, "MERGED_FROM.json"), "w"), indent=2)
    print(f"merged results: {a.merged_out} (pooled task {a.task} replaced; {len(shared)} models)")

    # ---- 2a. family composition
    comp = []
    for p in sorted(glob.glob(os.path.join(a.corrected, "jobs", f"{a.task}__*.json"))):
        j = json.load(open(p)); smp = j.get("sampling") or {}
        seed = int(os.path.basename(p).split("__s")[-1][:-5])
        for sl in ("train", "validation_qmel", "validation_geometry", "test"):
            for cls, fams in (smp.get(sl) or {}).items():
                comp += [{"version": "corrected", "seed": seed, "slice": sl, "class": cls, "family": f, "n": n}
                         for f, n in fams.items()]
    if a.task_dir:
        from qmelnids.arms import DEFAULTS, prepare
        cfg = json.load(open(os.path.join(a.orig, "settings.json")))["config"]
        for seed in cfg["seeds"]:
            P = prepare(os.path.join(a.task_dir, a.task), cfg["qubits"][0], cfg["n_train"][0], seed,
                        {**DEFAULTS, **cfg.get("settings", {})})
            for sl in ("train", "validation_qmel", "validation_geometry", "test"):
                for cls, fams in (P["sampling"] or {}).get(sl, {}).items():
                    comp += [{"version": "original", "seed": seed, "slice": sl, "class": cls, "family": f, "n": n}
                             for f, n in fams.items()]
    if comp:
        C = pd.DataFrame(comp)
        C.to_csv(os.path.join(out, "e14_family_composition.csv"), index=False)
        att = C[C["class"] == "1"]
        # a family absent from a seed's subset has no row: count it as 0 before averaging over seeds
        full = att.pivot_table(index=["version", "slice", "seed"], columns="family", values="n", aggfunc="sum").fillna(0)
        T = full.groupby(level=["version", "slice"]).mean().stack().unstack("version").round(2)
        print("\n=== attack-class family composition (mean over seeds) ===")
        print(T.to_string())

    # ---- 2b. per model, original vs corrected
    key = ["seed"]
    rows = []
    Ao, Ac = Mo[Mo.task == a.task], Mc[Mc.task == a.task]
    for m in shared:
        for col in [c for c in METRICS if c in Ao and c in Ac]:
            W, d = paired(Ao[Ao.model == m], Ac[Ac.model == m], key, col)
            if len(W):
                rows.append({"model": m, "metric": col, "orig_mean": W[f"{col}_orig"].mean(),
                             "orig_sd": W[f"{col}_orig"].std(), "corr_mean": W[f"{col}_corr"].mean(),
                             "corr_sd": W[f"{col}_corr"].std(), "median_change": d.median(),
                             "wins_corrected": f"{(d > 0).sum()}/{len(d)}"})
    R = pd.DataFrame(rows)
    R.round(4).to_csv(os.path.join(out, "e14_models_orig_vs_corrected.csv"), index=False)
    print(f"\n=== {a.task}: original vs corrected, per model (mean over seeds; change = corrected - original) ===")
    for col in ("macro_f1", "DR@1%FPR", "DR@0.1%FPR"):
        S = R[R.metric == col]
        if len(S):
            print(f"\n-- {col} --")
            print(S.drop(columns="metric").round(3).to_string(index=False))

    # ---- 2c. validation-only control
    if a.valonly:
        Mv = read(a.valonly, "metrics.csv")
        Av = Mv[Mv.task == a.task]
        V = []
        for m in sorted(set(Av.model)):
            o = Ao[Ao.model == m].set_index("seed")["macro_f1"]; v = Av[Av.model == m].set_index("seed")["macro_f1"]
            c = Ac[Ac.model == m].set_index("seed")["macro_f1"]
            V.append({"model": m, "original": o.mean(), "validation_only": v.mean(), "fully_corrected": c.mean(),
                      "valonly-orig median": (v - o).median(), "full-valonly median": (c - v).median()})
        V = pd.DataFrame(V)
        V.round(4).to_csv(os.path.join(out, "e14_valonly_decomposition.csv"), index=False)
        print("\n=== QMeL arms: original | validation corrected only | both corrections (macro-F1, mean over seeds) ===")
        print(V.round(3).to_string(index=False))

    # ---- 2d. geometry
    if Go is not None and Gc is not None:
        for G in (Go, Gc):
            G["purity"] = (G["purity_a"] + G["purity_b"]) / 2
        g = [c for c in GEOM if c in Go]
        GO = Go[Go.task == a.task].groupby("representation")[g].mean()
        GC = Gc[Gc.task == a.task].groupby("representation")[g].mean()
        GG = pd.concat({"original": GO, "corrected": GC}, axis=1).round(3)
        GG.to_csv(os.path.join(out, "e14_geometry_orig_vs_corrected.csv"))
        print(f"\n=== geometry per representation (validation rows; mean over seeds) ===\n{GG.to_string()}")
    print(f"\nsaved e14_*.csv in {out}")


if __name__ == "__main__":
    main()
