"""
Computational cost of the training strategies from the saved job timings (PROTOCOL v1.6, issue 6.7; no training).

The budget control (E12) matches OPTIMISATION STEPS (A11 = 300 QMeL + 600 fine-tuning; A12x900 = 900), not compute:
a full-batch QMeL step and a 32-row VQC mini-batch step cost different amounts. Each job saved wall-clock seconds
per component (jobs/<id>.json "timing"): encoding:<objective> (the QMeL/KTA training, shared by every arm on that
encoding), and one entry per readout/arm (VQC training, QSVM fit, ...). Totals per arm:
    A10 = encoding:hs + A10            A11 = encoding:normalized + A11
    A6  = encoding:hs + A6             A9  = encoding:normalized + A9
    A12, A12x900, A3: their own entry  (fidelity arms A1/A4/A7/A13 train nothing beyond their encoding)
Medians over jobs (robust to the laptop suspensions that inflated some timings). Wall-clock times of parallel
workers on one machine: comparable within a run, approximate across runs.

    python analysis/costs.py --runs results/E3_ton_main results/E12_ton_budget results/E1_cic_main
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import pandas as pd

TOTALS = {"A6": ["encoding:hs", "A6"], "A9": ["encoding:normalized", "A9"], "A10": ["encoding:hs", "A10"],
          "A11": ["encoding:normalized", "A11"], "A3": ["A3"], "A12": ["A12"], "A12x900": ["A12x900"],
          "A15": ["A15"], "A16": ["A16"], "QMeL HS (encoding only)": ["encoding:hs"],
          "QMeL normalised (encoding only)": ["encoding:normalized"], "A2 (QSVM fit)": ["A2"], "A8 (QSVM fit)": ["A8"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="results/audit")
    a = ap.parse_args()
    rows = []
    for r in a.runs:
        for p in glob.glob(os.path.join(r, "jobs", "*.json")):
            j = json.load(open(p))
            t = j.get("timing", {})
            jid = os.path.basename(p)[:-5]
            task = jid.split("__q")[0]
            for arm, parts in TOTALS.items():
                if all(x in t and t[x] is not None for x in parts):
                    rows.append({"run": os.path.basename(r.rstrip("/")), "task": task, "job": jid, "arm": arm,
                                 "seconds": sum(t[x] for x in parts)})
    R = pd.DataFrame(rows)
    if R.empty:
        print("no timings found"); return
    S = R.groupby(["run", "arm"])["seconds"].agg(["median", "count"]).round(1)
    os.makedirs(a.out, exist_ok=True)
    R.to_csv(os.path.join(a.out, "costs_per_job.csv"), index=False)
    S.to_csv(os.path.join(a.out, "costs_summary.csv"))
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
    print("median wall-clock seconds per job (count = jobs):")
    print(S.to_string())
    # paired ratio A11 / A12x900 where both exist for the same task and seed (E3 + E12)
    W = R.pivot_table(index=["task", "job"], columns="arm", values="seconds")
    if {"A11", "A12x900"} <= set(W.columns):
        rr = (W["A11"] / W["A12x900"]).dropna()
        print(f"\nA11 / A12x900 time ratio over {len(rr)} jobs: median {rr.median():.2f} "
              f"(IQR {rr.quantile(.25):.2f}-{rr.quantile(.75):.2f})")
    print(f"\nsaved {a.out}/costs_per_job.csv and costs_summary.csv")


if __name__ == "__main__":
    main()
