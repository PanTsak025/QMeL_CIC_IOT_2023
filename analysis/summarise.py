"""
Tables and pre-specified tests for one experiment (PROTOCOL 7), from results/<name>/metrics.csv and geometry.csv.

Outputs (printed and written to results/<name>/analysis/):
    T1_scores.csv        mean +- std test macro-F1 (and AUC) per task x model
    T2_central.csv       the central table: representation (fixed / HS-QMeL / normalised QMeL / end-to-end)
                         x readout (fidelity / QSVM / VQC), per task and pooled over the comparison tasks
    T3_comparisons.csv   pre-specified comparisons P1-P6 and P7: paired by (task, seed); median and mean difference,
                         wins, Wilcoxon signed-rank p, Holm-adjusted p (over all rows of the table), and a 95% bootstrap
                         interval of the mean difference (resampling tasks, then seeds within tasks)
    T4_security.csv      binary tasks: detection rate at 1% / 0.1% false alarms, achieved FPR, precision at 1% / 5%
    T5_geometry.csv      mean geometry per representation and task, and its Spearman correlation with test macro-F1
                         per readout (RQ3)

Comparison tasks: all tasks except the ceiling group. Default: DDoS, DoS, Mirai vs Benign (CIC, PROTOCOL 4.1 / E0);
with --ceiling-json, the group written by analysis/ceiling.py (frozen rule, PROTOCOL v1.4: best single-feature stump
>= 0.90 on validation, unrounded; for CIC it gives the same three tasks).
P7 uses validation macro-F1 only: the best quantum arm and the best classical model are chosen per task on validation.

--groups pooled (default; CIC E1 as pre-registered): one analysis over all comparison tasks.
--groups split (PROTOCOL v1.4): binary and multiclass tasks analysed SEPARATELY (T2 pooled rows, T3 with Holm within
each group, T5 correlations); --sensitivity-exclude adds a binary analysis without the named task(s), e.g. the
near-threshold DDoS task of ToN. With a single task in a group (ToN: Types9) the bootstrap resamples seeds only.
A task is binary if it has detection-rate metrics (DR@1%FPR).

    python analysis/summarise.py --results results/E1_cic_main
    python analysis/summarise.py --results results/E3_ton_main --ceiling-json data/prepared/ton/reports/ceiling_F2.json \
        --groups split --sensitivity-exclude DDoS_vs_Normal
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

CEILING = {"DDoS_vs_Benign", "DoS_vs_Benign", "Mirai_vs_Benign"}
QUANTUM = [f"A{i}" for i in range(1, 17)] + ["K1", "K2", "K3", "A12x900"]
CLASSICAL = ["LogReg", "RF", "RBF-SVM", "MLP-matched", "RBF-mean"]          # same n inputs (RF-all = reference only)
CENTRAL = {"fixed": {"fidelity": "A1", "QSVM": "A2", "VQC": "A3"},
           "HS-QMeL": {"fidelity": "A4", "QSVM": "A5", "VQC": "A6"},
           "normalised QMeL": {"fidelity": "A7", "QSVM": "A8", "VQC": "A9"},
           "end-to-end": {"fidelity": "A13", "QSVM": "A14", "VQC": "A12"}}
COMPARISONS = [  # (id, model a, model b, question) -> difference a - b
    ("P1", "A12", "A3", "trained vs fixed encoding (VQC)"),
    ("P2", "A6", "A12", "HS-QMeL then frozen vs end-to-end"), ("P2", "A9", "A12", "normalised QMeL then frozen vs end-to-end"),
    ("P3", "A4", "A1", "HS-QMeL vs fixed (fidelity)"), ("P3", "A7", "A1", "normalised QMeL vs fixed (fidelity)"),
    ("P3", "A13", "A1", "end-to-end encoding vs fixed (fidelity)"),
    ("P3", "A5", "A2", "HS-QMeL vs fixed (QSVM)"), ("P3", "A8", "A2", "normalised QMeL vs fixed (QSVM)"),
    ("P3", "A14", "A2", "end-to-end encoding vs fixed (QSVM)"),
    ("P4", "A10", "A12", "HS pre-training + fine-tuning vs end-to-end"),
    ("P4", "A11", "A12", "normalised pre-training + fine-tuning vs end-to-end"),
    ("P5", "A15", "A12", "joint metric regularisation vs end-to-end"),
    ("P6", "A16", "A12", "scales only vs full trainable encoding"),
    ("P7", "best quantum", "MLP-matched", "best quantum (validation) vs matched MLP"),
    ("P7", "best quantum", "best classical", "best quantum vs best classical (both by validation)"),
    ("budget", "A12x900", "A12", "end-to-end 900 vs 600 steps"),
]


def holm(p):
    p = np.asarray(p, float)
    out, running = np.full(len(p), np.nan), 0.0
    ok = ~np.isnan(p)
    idx = np.flatnonzero(ok)[np.argsort(p[ok])]
    for r, i in enumerate(idx):
        running = max(running, (len(idx) - r) * p[i])
        out[i] = min(1.0, running)
    return out


def bootstrap_ci(D, n=10000, seed=0):
    """D: DataFrame with columns task, diff. Resample tasks, then seeds within each sampled task."""
    rng = np.random.default_rng(seed)
    groups = [g["diff"].to_numpy() for _, g in D.groupby("task")]
    if len(groups) == 1 and len(groups[0]) > 1:      # one task (e.g. the multiclass group): resample seeds only
        g = groups[0]
        means = [np.mean(rng.choice(g, len(g))) for _ in range(n)]
        return tuple(np.percentile(means, [2.5, 97.5]))
    if len(groups) < 2:
        return np.nan, np.nan
    means = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        means.append(np.mean(np.concatenate([rng.choice(groups[i], len(groups[i])) for i in pick])))
    return tuple(np.percentile(means, [2.5, 97.5]))


def add_selected(M):
    """Rows 'best quantum' and 'best classical': per (task, seed), the model with the highest VALIDATION macro-F1."""
    out = [M]
    for label, pool in (("best quantum", QUANTUM), ("best classical", CLASSICAL)):
        S = M[M.model.isin(pool) & M.val_macro_f1.notna()]
        if S.empty:
            continue
        best = S.loc[S.groupby(["task", "seed"]).val_macro_f1.idxmax()].copy()
        best["selected"] = best["model"]
        best["model"] = label
        out.append(best)
    return pd.concat(out, ignore_index=True)


def comparisons(M, tasks, metric):
    """T3 on the given tasks: paired by (task, seed); Holm over the rows of this table."""
    W = M[M.task.isin(tasks)].pivot_table(index=["task", "seed"], columns="model", values=metric)
    res = []
    for pid, x, y, q in COMPARISONS:
        if x not in W or y not in W:
            continue
        D = (W[x] - W[y]).dropna().rename("diff").reset_index()
        if D.empty:
            continue
        d = D["diff"].to_numpy()
        p = wilcoxon(d).pvalue if len(d) > 1 and not np.allclose(d, 0) else 1.0
        lo, hi = bootstrap_ci(D)
        res.append({"id": pid, "comparison": f"{x} - {y}", "question": q, "pairs": len(d), "tasks": D.task.nunique(),
                    "median_diff": np.median(d), "mean_diff": d.mean(), "CI95_low": lo, "CI95_high": hi,
                    "wins": f"{(d > 0).sum()}/{len(d)}", "p": p})
    T3 = pd.DataFrame(res)
    if len(T3):
        T3["p_holm"] = holm(T3["p"])
        T3 = T3.round(4)
    return T3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--metric", default="macro_f1")
    ap.add_argument("--ceiling-json", help="ceiling group from analysis/ceiling.py (default: the CIC flood tasks)")
    ap.add_argument("--groups", choices=["pooled", "split"], default="pooled")
    ap.add_argument("--sensitivity-exclude", nargs="*", default=[], help="(split) extra binary analysis without these")
    a = ap.parse_args()
    ceiling = set(json.load(open(a.ceiling_json))["ceiling"]) if a.ceiling_json else CEILING
    out = os.path.join(a.results, "analysis")
    os.makedirs(out, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 40)
    M = pd.read_csv(os.path.join(a.results, "metrics.csv"))
    if "skipped" in M:
        M = M[M["skipped"].isna()]
    M = add_selected(M)
    comp_tasks = sorted(set(M.task) - ceiling)
    binary_tasks = set(M.loc[M["DR@1%FPR"].notna(), "task"]) if "DR@1%FPR" in M else set()
    if a.groups == "split":
        groups = {"binary": [t for t in comp_tasks if t in binary_tasks],
                  "multiclass": [t for t in comp_tasks if t not in binary_tasks]}
        for t in a.sensitivity_exclude:
            groups[f"binary_without_{t}"] = [x for x in groups["binary"] if x != t]
        groups = {g: v for g, v in groups.items() if v}
    else:
        groups = {"pooled": comp_tasks}
    print(f"ceiling group: {sorted(ceiling & set(M.task)) or 'none'}; analysis groups: {groups}")

    # ---- T1 scores
    T1 = M.groupby(["task", "model"])[[a.metric] + (["roc_auc"] if "roc_auc" in M else [])].agg(["mean", "std"]).round(3)
    T1.to_csv(os.path.join(out, "T1_scores.csv"))
    print(f"=== T1 test {a.metric} (mean, std over seeds) ===")
    print(M.pivot_table(index="model", columns="task", values=a.metric).round(3).to_string())

    # ---- T2 central table
    rows = []
    pooled_rows = ["POOLED (comparison tasks)"] if a.groups == "pooled" else [f"POOLED {g}" for g in groups]
    for task in sorted(set(M.task)) + pooled_rows:
        if task == "POOLED (comparison tasks)":
            sub = M[M.task.isin(comp_tasks)]
        elif task.startswith("POOLED "):
            sub = M[M.task.isin(groups[task[len("POOLED "):]])]
        else:
            sub = M[M.task == task]
        for rep, readouts in CENTRAL.items():
            rows.append({"task": task, "representation": rep,
                         **{r: sub.loc[sub.model == m, a.metric].mean() for r, m in readouts.items()}})
    T2 = pd.DataFrame(rows).round(3)
    T2.to_csv(os.path.join(out, "T2_central.csv"), index=False)
    print(f"\n=== T2 central table: representation x readout ({a.metric}) ===")
    print(T2.to_string(index=False))

    # ---- T3 comparisons (one table per analysis group; Holm within each)
    if a.groups == "pooled":
        T3 = comparisons(M, comp_tasks, a.metric)
        T3.to_csv(os.path.join(out, "T3_comparisons.csv"), index=False)
        print(f"\n=== T3 pre-specified comparisons on {comp_tasks} (paired by task and seed) ===")
        print(T3.to_string(index=False))
    else:
        allT = []
        for g, tasks in groups.items():
            T3 = comparisons(M, tasks, a.metric)
            T3.to_csv(os.path.join(out, f"T3_comparisons_{g}.csv"), index=False)
            print(f"\n=== T3 [{g}] pre-specified comparisons on {tasks} (paired by task and seed; Holm within "
                  f"this table) ===")
            print(T3.to_string(index=False))
            allT.append(T3.assign(group=g))
        pd.concat(allT, ignore_index=True).to_csv(os.path.join(out, "T3_comparisons.csv"), index=False)
    if "selected" in M:
        sel = M[M.model.isin(["best quantum", "best classical"])].groupby(["model", "selected"]).size()
        print("\nmodels chosen on validation (count over task x seed):\n" + sel.to_string())

    # ---- T4 security (binary tasks)
    sec = [c for c in M.columns if c.startswith(("DR@", "achievedFPR@", "precision@"))]
    if sec:
        T4 = M[M[sec[0]].notna()].groupby(["task", "model"])[sec].mean().round(3)
        T4.to_csv(os.path.join(out, "T4_security.csv"))
        print("\n=== T4 security metrics (binary tasks, mean over seeds) ===")
        print(T4[[c for c in sec if "prev" not in c or "1%FPR" in c]].to_string())

    # ---- T5 geometry vs performance
    gpath = os.path.join(a.results, "geometry.csv")
    if os.path.exists(gpath):
        G = pd.read_csv(gpath)
        cols = [c for c in ("purity_a", "purity_b", "overlap", "normalised_overlap", "D_HS", "trace_distance", "KTA",
                            "kernel_offdiag_mean") if c in G]
        T5a = G.groupby(["task", "representation"])[cols].mean().round(3)
        print("\n=== T5a geometry per representation (validation rows, mean over seeds) ===")
        print(T5a.to_string())
        rep_of = {"fixed": "fixed", "hs": "HS-QMeL", "normalized": "normalised QMeL", "e2e": "end-to-end"}
        corr = []
        for grp, tasks in groups.items():
            for gkey, rep in rep_of.items():
                for readout, model in CENTRAL[rep].items():
                    J = G[G.representation == gkey].merge(M[M.model == model][["task", "seed", a.metric]],
                                                          on=["task", "seed"])
                    J = J[J.task.isin(tasks)]
                    for c in cols:
                        if len(J) > 5 and J[c].nunique() > 1:
                            corr.append({**({} if a.groups == "pooled" else {"group": grp}),
                                         "representation": rep, "readout": readout, "geometry": c, "n": len(J),
                                         "spearman_rho": spearmanr(J[c], J[a.metric]).statistic})
        T5 = pd.DataFrame(corr)
        T5a.to_csv(os.path.join(out, "T5_geometry.csv"))
        T5.to_csv(os.path.join(out, "T5_geometry_vs_performance.csv"), index=False)
        if len(T5):
            print("\n=== T5b Spearman correlation of geometry with test performance, per readout (comparison tasks) ===")
            idx = ["representation", "readout"] if a.groups == "pooled" else ["group", "representation", "readout"]
            print(T5.pivot_table(index=idx, columns="geometry", values="spearman_rho").round(2).to_string())
    print(f"\nsaved tables in {out}")


if __name__ == "__main__":
    main()
