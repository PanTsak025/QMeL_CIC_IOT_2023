"""
Dependence-aware sensitivity analysis and objective x readout interactions (PROTOCOL v1.5, post-hoc; no new training).

The registered analysis (summarise.py) pools task x seed pairs in one Wilcoxon test. The seeds of a task share its test
rows, so these pairs are not independent: a comparison can be "significant" over pooled pairs while the attack tasks
disagree. This script keeps the registered seed-level numbers and adds the task level, side by side:

    seed level (registered)  pairs = task x seed; median, wins, Wilcoxon p, Holm within the table
    task level (added)       one value per task = its mean difference over seeds; tasks with a positive mean;
                             exact Wilcoxon signed-rank p over tasks; Holm within the table; 95% bootstrap interval
                             of the mean over tasks. With n tasks the smallest possible two-sided p is 2/2^n
                             (5 tasks: 0.0625; 8: 0.0078; 9: 0.0039), so few tasks cannot reach significance.

Analysis groups as in PROTOCOL v1.4: binary and multiclass tasks separately (a single multiclass task has no task
level), ceiling group excluded, optional binary sensitivity groups without named tasks.

Objective x readout interactions (the central hypothesis: the effect of an objective depends on the readout). For each
learned objective o and task x seed, the effect of o on readout r is d(o, r) = F1(o, r) - F1(fixed, r), with
    HS-QMeL: A4, A5, A6; normalised QMeL: A7, A8, A9; end-to-end: A13, A14, A12; fixed: A1, A2, A3
(fidelity, QSVM, VQC). The interaction contrasts d(o, r1) - d(o, r2) for the three readout pairs ask whether the
objective helps one readout more than another. They are tested like the comparisons (own table, own Holm).

--extra-runs adds models from other runs on the same tasks and seeds (e.g. the E12 budget control, A12x900) and the
equal-budget comparisons A10/A11 - A12x900 and A12x900 - A12.

    python analysis/task_level.py --results results/E1_cic_main --ceiling-json data/prepared/cic/reports/ceiling_F2.json
    python analysis/task_level.py --results results/E3_ton_main --ceiling-json data/prepared/ton/reports/ceiling_F2.json \
        --sensitivity-exclude DDoS_vs_Normal [--extra-runs results/E12_ton_budget]
Writes <results>/analysis/task_level_<group>.csv and interactions_<group>.csv.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarise import COMPARISONS, add_selected, bootstrap_ci, holm  # noqa: E402

OBJECTIVES = {"HS-QMeL": ("A4", "A5", "A6"), "normalised QMeL": ("A7", "A8", "A9"), "end-to-end": ("A13", "A14", "A12")}
FIXED = ("A1", "A2", "A3")
READOUTS = ("fidelity", "QSVM", "VQC")
BUDGET = [("E12", "A11", "A12x900", "normalised pre-training + fine-tuning vs end-to-end, both 900 steps"),
          ("E12", "A10", "A12x900", "HS pre-training + fine-tuning vs end-to-end, both 900 steps")]   # A12x900 - A12 is already in the registered list (id 'budget')


def two_levels(D):
    """D: task, seed, diff. Seed-level (registered) and task-level statistics."""
    d = D["diff"].to_numpy()
    p_seed = wilcoxon(d).pvalue if len(d) > 1 and not np.allclose(d, 0) else 1.0
    lo, hi = bootstrap_ci(D)
    T = D.groupby("task")["diff"].mean()
    out = {"pairs": len(d), "median": np.median(d), "wins": f"{(d > 0).sum()}/{len(d)}", "p_seed": p_seed,
           "CI_seed_low": lo, "CI_seed_high": hi, "tasks": len(T)}
    if len(T) >= 2:
        p_task = wilcoxon(T.to_numpy(), method="exact").pvalue if not np.allclose(T, 0) else 1.0
        rng = np.random.default_rng(0)
        means = [rng.choice(T.to_numpy(), len(T)).mean() for _ in range(10000)]
        out.update({"task_mean": T.mean(), "tasks_pos": f"{(T > 0).sum()}/{len(T)}", "p_task": p_task,
                    "CI_task_low": np.percentile(means, 2.5), "CI_task_high": np.percentile(means, 97.5),
                    "min_possible_p_task": 2 / 2 ** len(T)})
    return out


def table(rows):
    T = pd.DataFrame(rows)
    if T.empty:
        return T
    T["p_seed_holm"] = holm(T["p_seed"])
    if "p_task" in T:
        T["p_task_holm"] = holm(T["p_task"])
    return T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--ceiling-json")
    ap.add_argument("--sensitivity-exclude", nargs="*", default=[])
    ap.add_argument("--extra-runs", nargs="*", default=[])
    ap.add_argument("--metric", default="macro_f1")
    a = ap.parse_args()
    M = pd.read_csv(os.path.join(a.results, "metrics.csv"))
    for r in a.extra_runs:
        X = pd.read_csv(os.path.join(r, "metrics.csv"))
        M = pd.concat([M, X[~X.model.isin(set(M.model))]], ignore_index=True)
    if "skipped" in M:
        M = M[M["skipped"].isna()]
    M = add_selected(M)
    ceiling = set(json.load(open(a.ceiling_json))["ceiling"]) if a.ceiling_json else set()
    binary = set(M.loc[M["DR@1%FPR"].notna(), "task"]) if "DR@1%FPR" in M else set()
    comp = sorted(set(M.task) - ceiling)
    groups = {"binary": [t for t in comp if t in binary], "multiclass": [t for t in comp if t not in binary]}
    for t in a.sensitivity_exclude:
        groups[f"binary_without_{t}"] = [x for x in groups["binary"] if x != t]
    groups = {g: v for g, v in groups.items() if v}
    out = os.path.join(a.results, "analysis"); os.makedirs(out, exist_ok=True)
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 300); pd.set_option("display.max_columns", 30)
    print(f"ceiling (excluded): {sorted(ceiling) or 'none'}; groups: {groups}")

    for g, tasks in groups.items():
        W = M[M.task.isin(tasks)].pivot_table(index=["task", "seed"], columns="model", values=a.metric)
        rows = []
        for pid, x, y, q in COMPARISONS + (BUDGET if "A12x900" in W else []):
            if x in W and y in W:
                D = (W[x] - W[y]).dropna().rename("diff").reset_index()
                if len(D):
                    rows.append({"id": pid, "comparison": f"{x} - {y}", "question": q, **two_levels(D)})
        T = table(rows)
        T.round(4).to_csv(os.path.join(out, f"task_level_{g}.csv"), index=False)
        cols = [c for c in ["id", "comparison", "pairs", "median", "wins", "p_seed_holm", "tasks", "task_mean",
                            "tasks_pos", "CI_task_low", "CI_task_high", "p_task", "p_task_holm"] if c in T]
        print(f"\n=== [{g}] {tasks}\n    comparisons: seed level (registered) | task level (added) ===")
        print(T[cols].round(4).to_string(index=False))

        rows = []
        for o, models in OBJECTIVES.items():
            eff = {}
            for r, m, m0 in zip(READOUTS, models, FIXED):
                if m in W and m0 in W:
                    eff[r] = W[m] - W[m0]
            for r1, r2 in (("fidelity", "QSVM"), ("fidelity", "VQC"), ("QSVM", "VQC")):
                if r1 in eff and r2 in eff:
                    D = (eff[r1] - eff[r2]).dropna().rename("diff").reset_index()
                    if len(D):
                        rows.append({"objective": o, "contrast": f"effect on {r1} - effect on {r2}",
                                     "effect_r1_median": float(eff[r1].median()),
                                     "effect_r2_median": float(eff[r2].median()), **two_levels(D)})
        I = table(rows)
        if len(I):
            I.round(4).to_csv(os.path.join(out, f"interactions_{g}.csv"), index=False)
            cols = [c for c in ["objective", "contrast", "effect_r1_median", "effect_r2_median", "median", "wins",
                                "p_seed_holm", "task_mean", "tasks_pos", "CI_task_low", "CI_task_high", "p_task_holm"]
                    if c in I]
            print(f"\n--- [{g}] objective x readout interactions (difference of the objective's effect between "
                  f"readouts) ---")
            print(I[cols].round(4).to_string(index=False))
    print(f"\nsaved task_level_<group>.csv and interactions_<group>.csv in {out}")


if __name__ == "__main__":
    main()
