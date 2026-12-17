"""
RQ3, within-task geometry analysis (PROTOCOL v1.5, post-hoc; no new training).

Question: when the SAME task's representation becomes more separated, does its detection improve? Pooled correlations
over tasks (T5 in summarise.py) can be inflated by task difficulty: an easy task gives both strong separation and high
F1. Here every quantity is a CHANGE against the fixed encoding of the same task and seed:

    dG  = G(learned) - G(fixed)        G in {D_HS, trace distance, normalised overlap, KTA, purity}
    dF1 = F1(learned, readout) - F1(fixed, readout)

learned in {HS-QMeL, normalised QMeL, end-to-end}; readout in {fidelity, QSVM, VQC}; models as in the central table:
    fidelity A4/A7/A13 vs A1, QSVM A5/A8/A14 vs A2, VQC A6/A9/A12 vs A3.
Geometry is measured on validation rows (200 per class); F1 is test macro-F1. purity = (Tr rho^2 + Tr sigma^2) / 2
(multiclass: averaged over class pairs, as in geometry.py). KTA is not defined for multiclass tasks.

Reported per readout and geometry quantity, separately for binary and multiclass tasks:
    within_task_rho   Spearman rho of dG with dF1 inside each task (seeds x 3 learned representations), then the
                      median over tasks, the number of tasks with rho > 0, and the mean Fisher-z rho with a 95%
                      bootstrap interval that resamples TASKS (task grouping respected)
    fe_slope          fixed-effects slope: dF1 on dG (in SD units) after removing each task's mean from both, i.e.
                      change in F1 per 1-SD more change in geometry, within tasks; 95% interval by task bootstrap
    within_rep_rho    the stricter version: inside each (task, representation) pair, over seeds only (median)
    pooled_level_rho  for comparison: the old pooled correlation of geometry LEVELS with F1 over tasks, seeds and the
                      4 representations (affected by task difficulty)
Expected signs if separation drives detection: D_HS, trace distance, KTA positive; normalised overlap negative.
With one multiclass task the task bootstrap is not possible; its interval resamples seeds.

    python analysis/geometry_within.py --results results/E3_ton_main --ceiling-json data/prepared/ton/reports/ceiling_F2.json
    python analysis/geometry_within.py --results results/E1_cic_main --ceiling-json data/prepared/cic/reports/ceiling_F2.json
Writes <results>/analysis/geometry_within_points.csv and geometry_within_summary.csv.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

FIXED = {"fidelity": "A1", "QSVM": "A2", "VQC": "A3"}
LEARNED = {"hs": {"fidelity": "A4", "QSVM": "A5", "VQC": "A6"},
           "normalized": {"fidelity": "A7", "QSVM": "A8", "VQC": "A9"},
           "e2e": {"fidelity": "A13", "QSVM": "A14", "VQC": "A12"}}
GEOM = ["D_HS", "trace_distance", "normalised_overlap", "KTA", "purity"]


def rho(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return np.nan
    return float(spearmanr(x[ok], y[ok]).statistic)


def fz_mean(r):
    r = np.clip(np.asarray(r, float)[np.isfinite(r)], -0.999, 0.999)
    return float(np.tanh(np.mean(np.arctanh(r)))) if len(r) else np.nan


def fe_slope(D, g):
    """Slope of dF1 on standardised dG after removing task means from both."""
    x = D[f"d_{g}"].to_numpy(float); y = D["dF1"].to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4:
        return np.nan
    t = D["task"].to_numpy()[ok]; x = x[ok]; y = y[ok]
    xm = pd.Series(x).groupby(t).transform("mean").to_numpy(); ym = pd.Series(y).groupby(t).transform("mean").to_numpy()
    xc, yc = x - xm, y - ym
    sd = xc.std()
    if sd == 0:
        return np.nan
    xs = xc / sd
    return float((xs * yc).sum() / (xs * xs).sum())


def summarise_group(D, tasks, boot, rng):
    rows = []
    for readout in ["fidelity", "QSVM", "VQC"]:
        R = D[(D.readout == readout) & D.task.isin(tasks)]
        if R.empty:
            continue
        for g in GEOM:
            if R[f"d_{g}"].notna().sum() < 4:
                continue
            per_task = {t: rho(S[f"d_{g}"].to_numpy(float), S["dF1"].to_numpy(float)) for t, S in R.groupby("task")}
            per_rep = [rho(S[f"d_{g}"].to_numpy(float), S["dF1"].to_numpy(float))
                       for _, S in R.groupby(["task", "representation"])]
            vals = np.array([v for v in per_task.values() if np.isfinite(v)])
            slope = fe_slope(R, g)
            # bootstrap: resample TASKS (seeds when there is a single task). The fixed-effects slope only needs per-task
            # sums of the task-demeaned values, so a resampled task contributes its sums again.
            tl = sorted(per_task)
            sums = {}
            for t, S in R.groupby("task"):
                x = S[f"d_{g}"].to_numpy(float); y = S["dF1"].to_numpy(float); ok = np.isfinite(x) & np.isfinite(y)
                xc = x[ok] - x[ok].mean() if ok.any() else x[ok]; yc = y[ok] - y[ok].mean() if ok.any() else y[ok]
                sums[t] = ((xc * yc).sum(), (xc * xc).sum(), ok.sum())
            def slope_from(pick):
                sxy = sum(sums[t][0] for t in pick); sxx = sum(sums[t][1] for t in pick); n = sum(sums[t][2] for t in pick)
                return sxy / sxx * np.sqrt(sxx / n) if sxx > 0 and n > 0 else np.nan
            bz, bs = [], []
            for _ in range(boot):
                if len(tl) > 1:
                    pick = rng.choice(tl, len(tl))
                    bz.append(fz_mean([per_task[t] for t in pick]))
                    bs.append(slope_from(pick))
                else:
                    seeds = R.seed.unique()
                    Rb = pd.concat([R[R.seed == s_] for s_ in rng.choice(seeds, len(seeds))])
                    bz.append(rho(Rb[f"d_{g}"].to_numpy(float), Rb["dF1"].to_numpy(float)))
                    bs.append(fe_slope(Rb, g))
            ci = lambda v: tuple(np.nanpercentile(v, [2.5, 97.5])) if np.isfinite(v).any() else (np.nan, np.nan)
            zlo, zhi = ci(np.array(bz, float)); slo, shi = ci(np.array(bs, float))
            L = R.dropna(subset=[f"lvl_{g}"])
            rows.append({"readout": readout, "geometry": g, "tasks": len(tl), "points": int(R[f"d_{g}"].notna().sum()),
                         "within_task_rho_median": float(np.median(vals)) if len(vals) else np.nan,
                         "tasks_rho_pos": f"{int((vals > 0).sum())}/{len(vals)}",
                         "within_task_rho_fz": fz_mean(vals) if len(vals) > 1 else (vals[0] if len(vals) else np.nan),
                         "rho_CI_low": zlo, "rho_CI_high": zhi,
                         "fe_slope_per_SD": slope, "slope_CI_low": slo, "slope_CI_high": shi,
                         "within_rep_rho_median": float(np.nanmedian(per_rep)) if np.isfinite(per_rep).any() else np.nan,
                         "pooled_level_rho": rho(L[f"lvl_{g}"].to_numpy(float), L["lvl_F1"].to_numpy(float))})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--ceiling-json")
    ap.add_argument("--sensitivity-exclude", nargs="*", default=[])
    ap.add_argument("--metric", default="macro_f1")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    M = pd.read_csv(os.path.join(a.results, "metrics.csv"))
    if "skipped" in M:
        M = M[M["skipped"].isna()]
    G = pd.read_csv(os.path.join(a.results, "geometry.csv"))
    G["purity"] = (G["purity_a"] + G["purity_b"]) / 2
    ceiling = set(json.load(open(a.ceiling_json))["ceiling"]) if a.ceiling_json else set()
    key = ["task", "qubits", "n_train", "seed"]
    F = M.pivot_table(index=key, columns="model", values=a.metric)
    Gi = G.set_index(key + ["representation"])
    pts = []
    for idx in F.index:
        if (*idx, "fixed") not in Gi.index:
            continue
        g0 = Gi.loc[(*idx, "fixed")]
        for rep, models in LEARNED.items():
            if (*idx, rep) not in Gi.index:
                continue
            g1 = Gi.loc[(*idx, rep)]
            for readout, m in models.items():
                m0 = FIXED[readout]
                if m not in F.columns or m0 not in F.columns or not np.isfinite(F.loc[idx, m]) or not np.isfinite(F.loc[idx, m0]):
                    continue
                r = dict(zip(key, idx), representation=rep, readout=readout,
                         dF1=F.loc[idx, m] - F.loc[idx, m0], lvl_F1=F.loc[idx, m])
                for g in GEOM:
                    r[f"d_{g}"] = g1[g] - g0[g]
                    r[f"lvl_{g}"] = g1[g]
                pts.append(r)
        for readout, m0 in FIXED.items():           # the fixed representation's level, for the pooled comparison
            if m0 in F.columns and np.isfinite(F.loc[idx, m0]):
                pts.append(dict(zip(key, idx), representation="fixed", readout=readout, dF1=np.nan,
                                lvl_F1=F.loc[idx, m0], **{f"d_{g}": np.nan for g in GEOM},
                                **{f"lvl_{g}": g0[g] for g in GEOM}))
    D = pd.DataFrame(pts)
    out = os.path.join(a.results, "analysis"); os.makedirs(out, exist_ok=True)
    D.to_csv(os.path.join(out, "geometry_within_points.csv"), index=False)

    binary = set(M.loc[M["DR@1%FPR"].notna(), "task"]) if "DR@1%FPR" in M else set()
    comp = [t for t in sorted(set(D.task)) if t not in ceiling]
    groups = {"binary": [t for t in comp if t in binary], "multiclass": [t for t in comp if t not in binary]}
    for t in a.sensitivity_exclude:
        groups[f"binary_without_{t}"] = [x for x in groups["binary"] if x != t]
    res = []
    for gname, tasks in groups.items():
        if tasks:
            S = summarise_group(D, tasks, a.boot, rng)
            if len(S):
                res.append(S.assign(group=gname))
    S = pd.concat(res, ignore_index=True)
    S = S[["group"] + [c for c in S.columns if c != "group"]]
    S.round(4).to_csv(os.path.join(out, "geometry_within_summary.csv"), index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 300); pd.set_option("display.max_columns", 30)
    show = S.copy()
    show["within-task rho [95% CI]"] = show.apply(lambda r: f"{r.within_task_rho_fz:+.2f} [{r.rho_CI_low:+.2f}, {r.rho_CI_high:+.2f}]", axis=1)
    show["FE slope per SD [95% CI]"] = show.apply(lambda r: f"{r.fe_slope_per_SD:+.4f} [{r.slope_CI_low:+.4f}, {r.slope_CI_high:+.4f}]", axis=1)
    cols = ["group", "readout", "geometry", "tasks", "points", "within-task rho [95% CI]", "tasks_rho_pos",
            "FE slope per SD [95% CI]", "within_rep_rho_median", "pooled_level_rho"]
    print(f"ceiling (excluded): {sorted(ceiling) or 'none'}; groups: {groups}")
    print("\n=== within-task association of geometry change with F1 change (vs the fixed encoding of the same task and "
          "seed) ===")
    print(show[cols].round(3).to_string(index=False))
    print(f"\nsaved geometry_within_points.csv and geometry_within_summary.csv in {out}")


if __name__ == "__main__":
    main()
