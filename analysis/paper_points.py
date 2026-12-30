"""
Exports the small per-seed and per-task tables that the paper figures need. NOTHING is trained or changed; it only reads
results/ and writes new files (it refuses to overwrite an existing one).

1. Geometry (RQ3, exploratory extension of analysis/geometry_within.py). The original analysis uses three learned
   encodings (HS-QMeL, normalised QMeL, end-to-end). Here the two fine-tuned encodings are added. Their F1 comes from
   metrics.csv (VQC: A10, A11) and from E17 (QSVM: A17, A18; fidelity: A19, A20). The original three-encoding analysis is
   recomputed first with the same function, seed and number of resamples, so it can be compared with 16_*/19_*.
2. Sweeps: macro-F1 per model, task and value, copied from the analysis folders of E4-E7.

    python analysis/paper_points.py --out posthoc_outputs
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geometry_within as gw  # noqa: E402

RUNS = {"cic": ("results/E1_cic_main_E14corrected", "results/E17_cic/macro_f1_long.csv", "data/prepared/cic/reports/ceiling_F2.json"),
        "ton": ("results/E3_ton_main_E14corrected", "results/E17_ton/macro_f1_long.csv", "data/prepared/ton/reports/ceiling_F2.json")}
THREE = gw.LEARNED
FIVE = {**THREE, "finetuned:hs": {"fidelity": "A19", "QSVM": "A17", "VQC": "A10"},
        "finetuned:normalized": {"fidelity": "A20", "QSVM": "A18", "VQC": "A11"}}
CURVES = {"cic_qubits": ["results/E4_analysis_E14corrected/curve_qubits_per_task.csv"],
          "cic_sizes": ["results/E5_analysis_E14corrected/curve_n_train_per_task.csv"],
          "ton_qubits": ["results/E6_analysis/curve_qubits_per_task_binary.csv", "results/E6_analysis/curve_qubits_per_task_multiclass.csv"],
          "ton_sizes": ["results/E7_analysis/curve_n_train_per_task_binary.csv", "results/E7_analysis/curve_n_train_per_task_multiclass.csv"]}


def save(D, path):
    if os.path.exists(path):
        raise SystemExit(f"{path} already exists; nothing was overwritten. Delete it yourself to export again.")
    D.to_csv(path, index=False)
    print(f"[written] {path} ({len(D)} rows)")


def points(run, e17):
    """one row per task, seed, learned encoding and readout: change in geometry and in F1 against the fixed encoding"""
    M = pd.read_csv(os.path.join(run, "metrics.csv"))
    if "skipped" in M:
        M = M[M["skipped"].isna()]
    F = M.pivot_table(index=["task", "seed"], columns="model", values="macro_f1")
    N = pd.read_csv(e17).pivot_table(index=["task", "seed"], columns="model", values="macro_f1")
    both = [m for m in N if m in F]
    gap = (N[both] - F[both]).abs().max().max()
    if not gap < 1e-6:
        raise SystemExit(f"E17 and {run} disagree by {gap} for models {both}: are these the matching runs?")
    F = F.join(N[["A17", "A18", "A19", "A20"]])
    G = pd.read_csv(os.path.join(run, "geometry.csv"))
    G["purity"] = (G.purity_a + G.purity_b) / 2
    G = G.set_index(["task", "seed", "representation"])
    if G.index.duplicated().any():
        raise SystemExit(f"{run}/geometry.csv has repeated task/seed/representation rows")
    rows = []
    for (t, s), f in F.iterrows():
        g0 = G.loc[(t, s, "fixed")]
        for rep, models in FIVE.items():
            g1 = G.loc[(t, s, rep)]
            for ro, m in models.items():
                if np.isfinite(f[m]) and np.isfinite(f[gw.FIXED[ro]]):
                    rows.append(dict(task=t, seed=s, representation=rep, readout=ro, dF1=f[m] - f[gw.FIXED[ro]], lvl_F1=f[m],
                                     **{f"d_{g}": g1[g] - g0[g] for g in gw.GEOM}, **{f"lvl_{g}": g1[g] for g in gw.GEOM}))
    return pd.DataFrame(rows), set(M.loc[M["DR@1%FPR"].notna(), "task"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="posthoc_outputs")
    a = ap.parse_args()
    pd.set_option("display.width", 220)
    for d, (run, e17, cj) in RUNS.items():
        D, binary = points(run, e17)
        ceiling = set(json.load(open(cj))["ceiling"])
        comp = [t for t in sorted(set(D.task)) if t in binary and t not in ceiling]
        S = []
        for n, reps in (("three encodings (original)", THREE), ("five encodings (with fine-tuned)", FIVE)):
            r = gw.summarise_group(D[D.representation.isin(reps)], comp, 2000, np.random.default_rng(0))
            S.append(r.assign(analysis=n))
        S = pd.concat(S, ignore_index=True)
        cols = ["analysis", "readout", "geometry", "tasks", "points", "within_task_rho_fz", "rho_CI_low", "rho_CI_high", "tasks_rho_pos"]
        print(f"\n=== {d}: binary comparison tasks {comp} ===\n" + S[S.geometry.isin(["normalised_overlap", "trace_distance", "D_HS", "purity"])][cols].round(2).to_string(index=False))
        save(D.round(6), os.path.join(a.out, f"28_geometry_points_{d}.csv"))
        save(S.round(4), os.path.join(a.out, f"28_geometry_summary_{d}.csv"))
    for n, files in CURVES.items():
        save(pd.concat([pd.read_csv(f).assign(source=os.path.basename(f)) for f in files], ignore_index=True), os.path.join(a.out, f"29_curve_{n}.csv"))


if __name__ == "__main__":
    main()
