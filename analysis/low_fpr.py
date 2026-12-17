"""
Verification of the low false-alarm findings (PROTOCOL v1.5, post-hoc; no new training).

The registered operating points (T4) put the threshold at a quantile of the benign CALIBRATION scores. Those scores
were not saved, so this check rebuilds the operating points from what was saved:
    test:<model>  scores of the fixed test set (attacks + 1,000 benign)
    big:<model>   scores of the 50,000-row large benign test set
The large benign set is split into two disjoint halves by position (even rows | odd rows):
    calibration half  -> threshold = (1 - target FPR) quantile of its scores (the same rule as metrics.py)
    evaluation half   -> the ACHIEVED false-positive rate
so the threshold is never evaluated on the rows that set it. Recall = test attacks scoring above the threshold.
Numbers therefore differ slightly from T4 (different calibration rows) but are honest in the same way.

Per task, model and target FPR (default 0.1%, 0.5%, 1%):
    recall, achieved FPR                   mean over seeds, with a 95% bootstrap interval that resamples the test
                                           attacks and both benign halves (shared by all seeds, which use the same
                                           rows) and re-derives every threshold inside each replicate
    recall_unseen / recall_repeated        recall on test attacks whose angle-encoded vector does / does not match a
                                           training row of that seed (as in analysis/matched.py)
    pAUC                                   standardised partial ROC-AUC over FPR in [0, --max-fpr] (McClish, as in
                                           scikit-learn), test attacks vs the evaluation half; 0.5 = chance
Thresholds are calibrated on benign rows only, so a 0.1% target on 25,000 calibration rows rests on 25 benign
exceedances; the achieved FPR on the other 25,000 rows shows how well that holds. A simulation at these sizes
(25,000 benign, 1,000 attacks) gave 91-95% coverage of the true recall for the 95% intervals; the script warns when
fewer than 10 calibration rows lie above a target quantile, where the interval is unreliable.

    python analysis/low_fpr.py --config experiments/configs/E1_cic_main.json --results results/E1_cic_main \
        --tasks AllAttacks_vs_Benign
    python analysis/low_fpr.py --config experiments/configs/E3_ton_main.json --results results/E3_ton_main \
        --tasks Backdoor_vs_Normal AllAttacks_vs_Normal Scanning_vs_Normal
Writes <results>/analysis/low_fpr_per_seed.csv and low_fpr_summary.csv.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from matched import row_groups  # noqa: E402
from qmelnids.arms import DEFAULTS, prepare  # noqa: E402

MODELS = ["A7", "A8", "A12", "RBF-mean", "RF", "RBF-SVM"]


def op_points(att, cal, ev, fprs, groups=None):
    out = {}
    for f in fprs:
        thr = float(np.quantile(cal, 1 - f))
        hit = att > thr
        out[f"recall@{f:g}"] = hit.mean()
        out[f"fpr@{f:g}"] = (ev > thr).mean()
        if groups is not None:
            for g, name in (("unmatched", "unseen"), ("matched", "repeated")):
                m = groups == g
                out[f"recall_{name}@{f:g}"] = hit[m].mean() if m.any() else np.nan
    return out


def pauc(att, ev, max_fpr):
    y = np.r_[np.ones(len(att)), np.zeros(len(ev))]
    return roc_auc_score(y, np.r_[att, ev], max_fpr=max_fpr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--fprs", nargs="+", type=float, default=[0.001, 0.005, 0.01])
    ap.add_argument("--max-fpr", type=float, default=0.01)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--boot-pauc", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    s = {**DEFAULTS, **cfg.get("settings", {})}
    q, n = cfg["qubits"][0], cfg["n_train"][0]
    rng = np.random.default_rng(a.seed)
    per_seed, summ = [], []
    for task in a.tasks:
        data = {}                                     # model -> list over seeds of (att, cal, ev, groups)
        for seed in cfg["seeds"]:
            path = os.path.join(a.results, "scores", f"{task}__q{q}__n{n}__s{seed}.npz")
            if not os.path.exists(path):
                print(f"  missing {path}; skipped"); continue
            S = np.load(path, allow_pickle=False)
            P = prepare(os.path.join(cfg["task_dir"], task), q, n, seed, s)
            yt = P["T"]["yt"]
            grp = row_groups(P["A_tr"], P["y_tr"], P["A"]["te"], yt)[yt == 1]
            for m in a.models:
                if f"test:{m}" not in S.files or f"big:{m}" not in S.files:
                    continue
                att = S[f"test:{m}"][yt == 1]
                big = S[f"big:{m}"]
                cal, ev = big[0::2], big[1::2]
                data.setdefault(m, []).append((att, cal, ev, grp))
                r = {"task": task, "model": m, "seed": seed, "n_attacks": len(att), "n_cal": len(cal), "n_eval": len(ev),
                     "share_attacks_unseen_%": 100 * (grp == "unmatched").mean(),
                     **op_points(att, cal, ev, a.fprs, grp), "pAUC": pauc(att, ev, a.max_fpr)}
                per_seed.append(r)
        if not data:
            continue
        n_att = len(next(iter(data.values()))[0][0]); n_cal = len(next(iter(data.values()))[0][1])
        n_ev = len(next(iter(data.values()))[0][2])
        for f in a.fprs:      # the bootstrap of an extreme quantile needs enough benign exceedances
            if n_cal * f < 10:
                print(f"  [!] {task}: only {n_cal * f:.1f} calibration rows above the {f:g} quantile; its interval is "
                      f"unreliable")
        idx = [(rng.integers(0, n_att, n_att), rng.integers(0, n_cal, n_cal), rng.integers(0, n_ev, n_ev))
               for _ in range(a.boot)]
        for m, runs in data.items():
            B = []
            for b, (ia, ic, ie) in enumerate(idx):          # same resample for every seed (they share the rows)
                vals = [op_points(att[ia], cal[ic], ev[ie], a.fprs) for att, cal, ev, _ in runs]
                rec = {k: np.mean([v[k] for v in vals]) for k in vals[0]}
                if b < a.boot_pauc:
                    rec["pAUC"] = np.mean([pauc(att[ia], ev[ie], a.max_fpr) for att, _, ev, _ in runs])
                B.append(rec)
            B = pd.DataFrame(B)
            mine = pd.DataFrame([r for r in per_seed if r["task"] == task and r["model"] == m])
            for col in [c for c in mine.columns if c.startswith(("recall", "fpr")) or c == "pAUC"]:
                row = {"task": task, "model": m, "metric": col, "mean_over_seeds": mine[col].mean(), "seeds": len(mine)}
                if col in B and B[col].notna().any():
                    row["CI_low"], row["CI_high"] = np.nanpercentile(B[col], [2.5, 97.5])
                summ.append(row)
    out = os.path.join(a.results, "analysis"); os.makedirs(out, exist_ok=True)
    P = pd.DataFrame(per_seed); S = pd.DataFrame(summ)
    P.round(5).to_csv(os.path.join(out, "low_fpr_per_seed.csv"), index=False)
    S.round(5).to_csv(os.path.join(out, "low_fpr_summary.csv"), index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 400); pd.set_option("display.max_columns", 30)
    fmt = lambda r: (f"{r.mean_over_seeds:.3f} [{r.CI_low:.3f}, {r.CI_high:.3f}]" if "CI_low" in r and pd.notna(r.CI_low)
                     else f"{r.mean_over_seeds:.3f}")
    S["value [95% CI]"] = S.apply(fmt, axis=1)
    for task in a.tasks:
        T = S[S.task == task]
        if T.empty:
            continue
        sh = P[P.task == task]["share_attacks_unseen_%"].mean()
        print(f"\n=== {task}: attacks {int(P[P.task == task].n_attacks.iloc[0])}, benign calibration/evaluation "
              f"{int(P[P.task == task].n_cal.iloc[0])}/{int(P[P.task == task].n_eval.iloc[0])}; unseen attacks {sh:.1f}% ===")
        main_cols = [f"recall@{f:g}" for f in a.fprs] + [f"fpr@{f:g}" for f in a.fprs] + ["pAUC"]
        print(T[T.metric.isin(main_cols)].pivot(index="model", columns="metric", values="value [95% CI]")
              .reindex(columns=main_cols).reindex(a.models).to_string())
        split_cols = [f"recall_{g}@{f:g}" for f in a.fprs for g in ("unseen", "repeated")]
        print("recall on unseen vs repeated attack rows (mean over seeds):")
        print(T[T.metric.isin(split_cols)].pivot(index="model", columns="metric", values="mean_over_seeds")
              .reindex(columns=split_cols).reindex(a.models).round(3).to_string())
    print(f"\nsaved low_fpr_per_seed.csv and low_fpr_summary.csv in {out}")


if __name__ == "__main__":
    main()
