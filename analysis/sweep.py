"""
Scale sweeps (E4 qubits, E5 training sizes): how each model and each E1 conclusion changes with the number of
qubits or of training rows per class.

The anchor point (4 qubits, 200 rows) comes from E1, restricted to the sweep's seeds, so no configuration is run twice.
Only the comparison tasks are used (the ceiling group is excluded), and only models present in every run.

Outputs (printed and in --out):
    curve_<axis>.csv          mean test macro-F1 per model and value of the axis (pooled over the tasks the model has at
                              every value; std over task means; n = number of tasks)
    curve_<axis>_per_task.csv the same per task
    conclusions_<axis>.csv    E1's key comparisons at every value: median difference, wins, Wilcoxon p
    plateau_sizes.csv         (sizes only) smallest size whose mean is within 0.02 of the 800-row mean, per model
    seconds_<axis>.csv        median training time per job

    python analysis/sweep.py --axis qubits  --runs results/E4_cic_qubits results/E1_cic_main --out results/E4_analysis
    python analysis/sweep.py --axis n_train --runs results/E5_cic_sizes  results/E1_cic_main --out results/E5_analysis

ToN (PROTOCOL v1.4): binary and multiclass tasks analysed separately (--groups split; outputs get a _binary /
_multiclass suffix); ceiling group from analysis/ceiling.py:
    python analysis/sweep.py --axis qubits  --runs results/E6_ton_qubits results/E3_ton_main --out results/E6_analysis \
        --ceiling-json data/prepared/ton/reports/ceiling_F2.json --groups split --sensitivity-exclude DDoS_vs_Normal
    python analysis/sweep.py --axis n_train --runs results/E7_ton_sizes  results/E3_ton_main --out results/E7_analysis \
        --ceiling-json data/prepared/ton/reports/ceiling_F2.json --groups split --sensitivity-exclude DDoS_vs_Normal
"""
from __future__ import annotations

import argparse
import glob
import json
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from summarise import CEILING, CLASSICAL

KEY = [("P1", "A12", "A3"), ("P2", "A9", "A12"), ("P3", "A7", "A1"), ("P3", "A8", "A2"),
       ("P7", "best quantum", "MLP-matched"), ("P7", "best quantum", "best classical")]


def analyse(M, a, sfx):
    """Curves, E1's key comparisons and (sizes) the plateau, for one group of tasks."""
    per_task = M.groupby(["model", a.axis, "task"])[a.metric].mean()
    # each model's curve uses only the tasks it has at EVERY value of the axis (e.g. no VQC readout for 8 classes at
    # 2 qubits), so the points of one curve are always averages over the same tasks
    n_vals = M[a.axis].nunique()
    full = per_task.groupby(["model", "task"]).transform("size") == n_vals
    per_task_c = per_task[full]
    curve = per_task_c.groupby(["model", a.axis]).agg(["mean", "std"]).unstack(a.axis).round(3)
    curve[("tasks", "n")] = per_task_c.groupby("model").apply(lambda x: x.index.get_level_values("task").nunique())
    curve.to_csv(os.path.join(a.out, f"curve_{a.axis}{sfx}.csv"))
    per_task.unstack("task").round(3).to_csv(os.path.join(a.out, f"curve_{a.axis}_per_task{sfx}.csv"))
    print(f"=== test {a.metric} vs {a.axis} (mean over the comparison tasks; std over task means) ===")
    print(pd.concat([curve["mean"], curve["tasks"]], axis=1).to_string())
    print("(n = tasks in the average: a model missing at some value is averaged over the tasks it has everywhere)")
    print("\nstd over task means:\n" + curve["std"].to_string())

    rows = []
    for v in sorted(M[a.axis].unique()):
        W = M[M[a.axis] == v].pivot_table(index=["task", "seed"], columns="model", values=a.metric)
        for pid, x, y in KEY:
            if x in W and y in W:
                d = (W[x] - W[y]).dropna()
                if len(d):
                    p = wilcoxon(d).pvalue if len(d) > 1 and not np.allclose(d, 0) else 1.0
                    rows.append({a.axis: v, "id": pid, "comparison": f"{x} - {y}", "pairs": len(d),
                                 "median": round(float(np.median(d)), 4), "wins": f"{(d > 0).sum()}/{len(d)}",
                                 "p": round(float(p), 4)})
    C = pd.DataFrame(rows)
    C.to_csv(os.path.join(a.out, f"conclusions_{a.axis}{sfx}.csv"), index=False)
    print(f"\n=== E1's key comparisons at every {a.axis} (pairs = tasks x seeds; VQC arms skipped where impossible) ===")
    print(C.pivot_table(index=["id", "comparison"], columns=a.axis, values=["median", "wins"], aggfunc="first").to_string())

    if a.axis == "n_train":
        mean = per_task.groupby(["model", "n_train"]).mean().unstack("n_train")
        top = mean.columns.max()
        plat = {m: min(n for n in mean.columns if all(mean.loc[m, k] >= mean.loc[m, top] - 0.02 for k in mean.columns
                                                      if k >= n)) for m in mean.index}
        P = pd.Series(plat, name=f"plateau (within 0.02 of n={top})")
        P.to_csv(os.path.join(a.out, f"plateau_sizes{sfx}.csv"))
        print("\n=== plateau size per model ===\n" + P.to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--axis", choices=["qubits", "n_train"], required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="the sweep run(s) and the anchor run (E1)")
    ap.add_argument("--metric", default="macro_f1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ceiling-json", help="ceiling group from analysis/ceiling.py (default: the CIC flood tasks)")
    ap.add_argument("--groups", choices=["pooled", "split"], default="pooled")
    ap.add_argument("--sensitivity-exclude", nargs="*", default=[])
    a = ap.parse_args()
    ceiling = set(json.load(open(a.ceiling_json))["ceiling"]) if a.ceiling_json else CEILING
    os.makedirs(a.out, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 40)
    frames = []
    for r in a.runs:
        m = pd.read_csv(os.path.join(r, "metrics.csv"))
        m["run"] = os.path.basename(r.rstrip("/"))
        frames.append(m[m["skipped"].isna()] if "skipped" in m else m)
    sweep = frames[0]
    M = pd.concat(frames, ignore_index=True)
    M = M[M.seed.isin(set(sweep.seed)) & ~M.task.isin(ceiling) & M.task.isin(set(sweep.task))]
    other = "n_train" if a.axis == "qubits" else "qubits"
    M = M[M[other].isin(set(sweep[other]))]
    models = set(sweep.model)
    M = M[M.model.isin(models)]
    M = M.drop_duplicates(["task", a.axis, "seed", "model"], keep="first")      # sweep run listed first wins
    extra = []                                                                   # best models chosen on validation
    for label, pool in (("best quantum", sorted(models - set(CLASSICAL) - {"RF-all"})), ("best classical", CLASSICAL)):
        S = M[M.model.isin(pool) & M.val_macro_f1.notna()]
        b = S.loc[S.groupby(["task", a.axis, "seed"]).val_macro_f1.idxmax()].copy()
        b["model"] = label
        extra.append(b)
    M = pd.concat([M] + extra, ignore_index=True)

    binary = set(M.loc[M["DR@1%FPR"].notna(), "task"]) if "DR@1%FPR" in M else set()
    if a.groups == "split":
        groups = {"binary": sorted(t for t in set(M.task) if t in binary),
                  "multiclass": sorted(t for t in set(M.task) if t not in binary)}
        for t in a.sensitivity_exclude:
            groups[f"binary_without_{t}"] = [x for x in groups["binary"] if x != t]
        groups = {g: v for g, v in groups.items() if v}
    else:
        groups = {"": sorted(set(M.task))}
    for g, tasks in groups.items():
        if g:
            print(f"\n################ group: {g} {tasks} ################")
        analyse(M[M.task.isin(tasks)], a, f"_{g}" if g else "")

    times = []
    for r in a.runs:
        for p in glob.glob(os.path.join(r, "jobs", "*.json")):
            j = json.load(open(p))
            name = os.path.basename(p)[:-5]
            q = int(name.split("__q")[1].split("__")[0]); n = int(name.split("__n")[1].split("__")[0])
            times.append({"qubits": q, "n_train": n, "seconds": j.get("seconds_total")})
    if times:
        T = pd.DataFrame(times).groupby(a.axis)["seconds"].median().round(0)
        T.to_csv(os.path.join(a.out, f"seconds_{a.axis}.csv"))
        print(f"\n=== median seconds per job vs {a.axis} (E1 jobs have more arms) ===\n" + T.to_string())
    print(f"\nsaved in {a.out}")


if __name__ == "__main__":
    main()
