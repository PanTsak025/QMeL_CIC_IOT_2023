"""
Phase 1 audit (PROTOCOL v1.6): family composition of every slice a job uses, on the REAL task files, under the
original sampling (E1-E12) and the corrected one (E14). Nothing is trained.

For every task file it finds the classes whose rows come from more than one attack family (the pooled AllAttacks
attack class). For those it reports, per family:
    candidates                      training candidates in the task file
    train (original / corrected)    the training subset of each seed (n rows per class), and the mean over seeds,
                                    with the number of seeds in which a family is ABSENT
    selection pool                  rebuilt from the clean pools with the task builder's own slicing (--prepared)
    validation (full)               used by the VQC, the QSVM and the classical models
    validation, QMeL subset         first eval_rows per class (QMeL checkpoint selection), original / corrected
    validation, geometry subset     first geometry_rows per class, original / corrected
    test
It also checks, for every task file: training, validation and test row vectors that are exactly identical
(records are disjoint by construction; identical vectors can only arise after the global column drops).

    python analysis/audit_sampling.py --task-dirs data/prepared/cic/tasks/F2 data/prepared/ton/tasks/F2 \
        --prepared data/prepared/cic data/prepared/ton --out results/audit
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "data"))
from qmelnids.data import interleave_order, load_task, task_families, training_rows  # noqa: E402


def counts(fam, mask):
    f, n = np.unique(fam[mask], return_counts=True)
    return dict(zip(map(str, f), map(int, n)))


def first_per_class(y, c, k):
    return np.flatnonzero(y == c)[:k]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task-dirs", nargs="+", required=True)
    ap.add_argument("--prepared", nargs="*", default=[], help="prepared folders (same order as --task-dirs)")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--eval-rows", type=int, default=200)
    ap.add_argument("--out", default="results/audit")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows, overlap = [], []
    for i, tdir in enumerate(a.task_dirs):
        prepared = a.prepared[i] if i < len(a.prepared) else None
        for path in sorted(glob.glob(os.path.join(tdir, "*.npz"))):
            prefix = path[:-4]
            task = os.path.basename(prefix)
            T = load_task(prefix)
            fam = task_families(prefix)
            if fam is None:
                continue
            # exact-vector overlap between slices (all eligible columns)
            key = lambda X: pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy(np.uint64)
            hc = set(key(T["Xc"]).tolist())
            overlap.append({"task_dir": tdir, "task": task,
                            "val_rows_equal_to_a_candidate": int(sum(h in hc for h in key(T["Xv"]))),
                            "test_rows_equal_to_a_candidate": int(sum(h in hc for h in key(T["Xt"]))),
                            "test_rows_equal_to_a_val_row": int(len(set(key(T["Xt"]).tolist()) & set(key(T["Xv"]).tolist())))})
            for c in sorted(set(T["yc"].tolist())):
                if len(set(fam["cand"][T["yc"] == c].tolist())) < 2:
                    continue                                    # single-family class: not affected
                cls = T["classes"][c]
                rec = lambda slice_, d: rows.append({"task": task, "class": cls, "slice": slice_, **d})
                rec("candidates", counts(fam["cand"], T["yc"] == c))
                for label, strat in (("train original", False), ("train corrected", True)):
                    per_seed = []
                    for seed in range(a.seeds):
                        idx = training_rows(T["yc"], a.n, seed, fam["cand"], strat)
                        sel = np.zeros(len(T["yc"]), bool); sel[idx] = True
                        per_seed.append(counts(fam["cand"], sel & (T["yc"] == c)))
                    P = pd.DataFrame(per_seed).fillna(0)
                    rec(f"{label}: mean over {a.seeds} seeds", P.mean().round(2).to_dict())
                    rec(f"{label}: min over seeds", P.min().astype(int).to_dict())
                    rec(f"{label}: seeds with the family absent", (P == 0).sum().astype(int).to_dict())
                rec("validation (full; VQC, QSVM, classical)", counts(fam["val"], T["yv"] == c))
                o = interleave_order(T["yv"], fam["val"])
                for label, yv, fv in (("original", T["yv"], fam["val"]), ("corrected", T["yv"][o], fam["val"][o])):
                    idx = first_per_class(yv, c, a.eval_rows)
                    m = np.zeros(len(yv), bool); m[idx] = True
                    rec(f"validation, first {a.eval_rows} (QMeL checkpoints and geometry), {label}", counts(fv, m))
                rec("test", counts(fam["test"], T["yt"] == c))
                if prepared:
                    try:
                        info = T["info"]
                        srcs = info.get("class_sources", {}).get(cls) or info.get("class_sources", {}).get("Attack")
                        sources = [(x.split(":")[0], None) for x in srcs]
                        args = SimpleNamespace(n_val=500, n_sel=5000, n_calib=10000, n_cand=20000, n_test=1000,
                                               n_big=50000)
                        sel_counts = {}
                        k = len(sources)
                        import math
                        from build_tasks_cic import read_first, slices
                        for fsrc, _ in sources:
                            share = lambda n: math.ceil(n / k)
                            tr = read_first(os.path.join(prepared, "pools"), fsrc, "train",
                                            share(args.n_val) + share(args.n_sel), [], None)
                            part = slices(tr, {"val": share(args.n_val), "sel": share(args.n_sel)})["sel"]
                            sel_counts[fsrc] = int(len(part))
                        rec("selection pool (rebuilt from the clean pools)", sel_counts)
                    except Exception as e:                       # report, do not fail the audit
                        rec("selection pool (rebuilt from the clean pools)", {"error": str(e)[:80]})
    R = pd.DataFrame(rows).fillna("")
    R.to_csv(os.path.join(a.out, "sampling_composition.csv"), index=False)
    O = pd.DataFrame(overlap)
    O.to_csv(os.path.join(a.out, "slice_vector_overlap.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 30)
    print(f"tasks with a multi-family class: {sorted(set(R.task)) if len(R) else 'none'}\n")
    for (task, cls), G in R.groupby(["task", "class"], sort=False):
        print(f"=== {task}, class '{cls}' ===")
        print(G.drop(columns=["task", "class"]).set_index("slice").to_string(), "\n")
    print("=== exact identical vectors between slices (all eligible columns), every task ===")
    print(O.to_string(index=False))
    print(f"\nsaved {a.out}/sampling_composition.csv and slice_vector_overlap.csv")


if __name__ == "__main__":
    main()
