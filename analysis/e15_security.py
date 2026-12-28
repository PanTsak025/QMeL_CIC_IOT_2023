"""
E15 — extended low-false-alarm evaluation (PROTOCOL v1.6, section 0.2). No training: saved scores only.

Per dataset, every binary task. Pooled task from the corrected run (E14); also from the original run as a sensitivity
analysis. Task groups are reported separately (CIC: ceiling, non-ceiling families, pooled; ToN: individual types,
pooled).

Steps
0. Alignment and orientation check: macro-F1 rebuilt from the saved test scores (attack if score >= 0) must equal
   metrics.csv for every model and seed, or the script stops.
1. Benign calibration / evaluation: the 50,000-row large benign set split by position (even | odd), the same rows
   for every model, seed and task of the dataset.
2. Operational threshold (qmelnids.oppoints.SortedScores.threshold): from calibration scores only; alarm if score > t.
   Per task, model, seed and target FPR: threshold, achieved FPR (evaluation half), FP / TP counts, numbers of rows,
   recall, FNR, distinct scores, calibration and evaluation scores tied at t; retrospective matched-FPR recall (the
   same rule applied to the evaluation half: labelled retrospective); partial AUC (FPR <= 1%) and full AUC.
3. Bootstrap (2,000 replicates; partial AUC on the first --boot-pauc): test attacks, calibration half and evaluation
   half resampled with the SAME indices for every model and seed (and the same benign indices for every task of the
   dataset); thresholds recalibrated in every replicate; seeds averaged inside a replicate.
4. Primary comparisons L1-L8 (A7-A1, A7-A4, A7-RBF-mean, A7-RF, A7-RF-all, A8-A2, A12-A3, A11-A12): primary endpoint
   partial AUC, secondary recall at each target. Per task and per task group (mean over the group's tasks):
   mean difference, 95% interval, bootstrap p, Holm over L1-L8 within the group (primary endpoint), and directional
   consistency (tasks and task x seed pairs with a positive difference).
5. Pooled detectors: recall per attack family at one common threshold per model, seed and target; macro-average and
   minimum family recall; missed rows; share of detected rows from volumetric families; paired differences.
6. Previously unmatched input representations: recall per group (unmatched / matched same class / matched
   contradictory) with group sizes that must sum to the attack rows.
7. Prevalence sensitivity (calculation, not a measurement): precision at 0.1%, 1%, 5% from recall and achieved FPR.

    python analysis/e15_security.py --dataset cic --main-run results/E1_cic_main --pooled-run results/E14_cic_allattacks \
        --task-dir data/prepared/cic/tasks/F2 --ceiling-json data/prepared/cic/reports/ceiling_F2.json --out results/E15_cic
    python analysis/e15_security.py --dataset ton --main-run results/E3_ton_main --pooled-run results/E14_ton_allattacks \
        --task-dir data/prepared/ton/tasks/F2 --ceiling-json data/prepared/ton/reports/ceiling_F2.json --out results/E15_ton
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from matched import row_groups  # noqa: E402
from qmelnids.arms import DEFAULTS, prepare  # noqa: E402
from qmelnids.data import task_families  # noqa: E402
from qmelnids.oppoints import ROCData, SortedScores, precision_at_prevalence, rate_above, ties_at  # noqa: E402

MAIN = ["A1", "A4", "A7", "A2", "A8", "A3", "A12", "A11", "RBF-mean", "RBF-SVM", "RF", "RF-all"]
PRIMARY = [("L1", "A7", "A1"), ("L2", "A7", "A4"), ("L3", "A7", "RBF-mean"), ("L4", "A7", "RF"),
           ("L5", "A7", "RF-all"), ("L6", "A8", "A2"), ("L7", "A12", "A3"), ("L8", "A11", "A12")]
FAMILY_CONTROLS = [("A7", "A1"), ("A7", "A4"), ("A7", "RBF-mean"), ("A7", "RF"), ("A7", "RF-all"), ("A8", "A2")]
VOLUMETRIC = {"cic": {"DDoS", "DoS", "Mirai"}, "ton": {"ddos", "dos", "scanning"}}
POOLED = {"cic": "AllAttacks_vs_Benign", "ton": "AllAttacks_vs_Normal"}
PREVALENCES = (0.001, 0.01, 0.05)
GROUP_NAMES = ("unmatched", "matched", "contradicted")


def holm(p):
    p = np.asarray(p, float); out = np.full(len(p), np.nan); ok = ~np.isnan(p)
    idx = np.flatnonzero(ok)[np.argsort(p[ok])]; run = 0.0
    for r, i in enumerate(idx):
        run = max(run, (len(idx) - r) * p[i]); out[i] = min(1.0, run)
    return out


def boot_p(d):
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    if len(d) == 0:
        return np.nan
    return min(1.0, 2 * min((1 + (d <= 0).sum()) / (len(d) + 1), (1 + (d >= 0).sum()) / (len(d) + 1)))


def load_run(run, tasks, task_dir, models_all):
    """{task: {seed: {"yt", "fam", "grp", model: (att, cal, ev)}}} for the binary tasks of a run."""
    cfg = json.load(open(os.path.join(run, "settings.json")))["config"]
    s = {**DEFAULTS, **cfg.get("settings", {})}
    q, n = cfg["qubits"][0], cfg["n_train"][0]
    M = pd.read_csv(os.path.join(run, "metrics.csv"))
    worst, out = 0.0, {}
    for task in tasks:
        fam = task_families(os.path.join(task_dir, task))
        for seed in cfg["seeds"]:
            path = os.path.join(run, "scores", f"{task}__q{q}__n{n}__s{seed}.npz")
            if not os.path.exists(path):
                continue
            S = np.load(path, allow_pickle=False)
            P = prepare(os.path.join(task_dir, task), q, n, seed, s)
            yt = P["T"]["yt"]
            grp = row_groups(P["A_tr"], P["y_tr"], P["A"]["te"], yt)
            rec = {"yt": yt, "fam": fam["test"], "grp": grp}
            for k in S.files:
                if not k.startswith("test:"):
                    continue
                m = k[5:]
                st = S[k]
                if st.ndim != 1 or f"big:{m}" not in S.files:
                    continue
                f1 = f1_score(yt, (st >= 0).astype(int), average="macro")
                ref = M[(M.task == task) & (M.seed == seed) & (M.model == m)]
                if len(ref):
                    worst = max(worst, abs(f1 - float(ref.macro_f1.iloc[0])))
                big = S[f"big:{m}"]
                rec[m] = (st[yt == 1], big[0::2], big[1::2])
                models_all.add(m)
            out.setdefault(task, {})[seed] = rec
    return out, worst


def point_rows(data, group_of, fprs, max_fpr):
    rows, fam_rows, grp_rows = [], [], []
    for task, seeds in data.items():
        for seed, rec in seeds.items():
            att_mask_fam = rec["fam"][rec["yt"] == 1]
            att_grp = rec["grp"][rec["yt"] == 1]
            for m, v in rec.items():
                if not isinstance(v, tuple):
                    continue
                att, cal, ev = v
                Sc = SortedScores(cal); Se = SortedScores(ev); R = ROCData(att, ev)
                distinct = len(np.unique(np.r_[att, cal, ev]))
                base = {"task": task, "group": group_of[task], "model": m, "seed": seed, "n_attack": len(att),
                        "n_cal": len(cal), "n_eval": len(ev), "distinct_scores": distinct,
                        "pAUC_1pct": R.pauc(max_fpr), "AUC": R.auc()}
                for f in fprs:
                    t = Sc.threshold(f)
                    fpr, fp = rate_above(ev, t)
                    rec_, tp = rate_above(att, t)
                    tr = Se.threshold(f)
                    rows.append({**base, "target_fpr": f, "threshold": t, "achieved_fpr": fpr, "FP": int(fp),
                                 "TP": int(tp), "recall": rec_, "FNR": 1 - rec_,
                                 "ties_cal_at_t": ties_at(cal, t), "ties_eval_at_t": ties_at(ev, t),
                                 "retro_recall_at_matched_fpr": rate_above(att, tr)[0],
                                 "retro_fpr": rate_above(ev, tr)[0],
                                 **{f"precision@prev{p * 100:g}%": precision_at_prevalence(rec_, fpr, p)
                                    for p in PREVALENCES}})
                    hit = att > t
                    for fam in np.unique(att_mask_fam):
                        mk = att_mask_fam == fam
                        fam_rows.append({"task": task, "model": m, "seed": seed, "target_fpr": f, "family": fam,
                                         "n": int(mk.sum()), "detected": int(hit[mk].sum()),
                                         "missed": int((~hit[mk]).sum()), "recall": float(hit[mk].mean())})
                    for g in GROUP_NAMES:
                        mk = att_grp == g
                        grp_rows.append({"task": task, "model": m, "seed": seed, "target_fpr": f, "input_group": g,
                                         "n_attack_rows": int(mk.sum()),
                                         "recall": float(hit[mk].mean()) if mk.any() else np.nan})
    return pd.DataFrame(rows), pd.DataFrame(fam_rows), pd.DataFrame(grp_rows)


def bootstrap(data, models, fprs, B, Bp, max_fpr, rng, pooled_tasks):
    """Replicate x task x model arrays of seed-averaged recall@f (and pAUC for b < Bp); family recall for pooled."""
    tasks = list(data)
    any_rec = next(iter(next(iter(data.values())).values()))
    n_cal = len(any_rec[next(m for m in any_rec if isinstance(any_rec[m], tuple))][1])
    n_ev = len(any_rec[next(m for m in any_rec if isinstance(any_rec[m], tuple))][2])
    pre = {}                                                     # sorted structures, built once
    for t in tasks:
        for seed, rec in data[t].items():
            for m in models:
                if m in rec:
                    att, cal, ev = rec[m]
                    pre[(t, seed, m)] = (SortedScores(cal), ROCData(att, ev), att, ev)
    rec_arr = {f: np.full((B, len(tasks), len(models)), np.nan) for f in fprs}
    pauc = np.full((Bp, len(tasks), len(models)), np.nan)
    fam = {}
    t0 = time.time()
    for b in range(B):
        wc = np.bincount(rng.integers(0, n_cal, n_cal), minlength=n_cal)
        we = np.bincount(rng.integers(0, n_ev, n_ev), minlength=n_ev)
        for i, t in enumerate(tasks):
            seeds = data[t]
            n_att = len(next(iter(seeds.values()))["yt"][next(iter(seeds.values()))["yt"] == 1])
            wa = np.bincount(rng.integers(0, n_att, n_att), minlength=n_att)
            famv = next(iter(seeds.values()))["fam"][next(iter(seeds.values()))["yt"] == 1]
            for j, m in enumerate(models):
                vals = {f: [] for f in fprs}; pv = []; fr = {}
                for seed in seeds:
                    key = (t, seed, m)
                    if key not in pre:
                        continue
                    Sc, R, att, ev = pre[key]
                    for f, th in zip(fprs, Sc.thresholds(fprs, wc)):
                        vals[f].append(rate_above(att, th, wa)[0])
                        if t in pooled_tasks:
                            hit = (att > th) * wa
                            for fname in np.unique(famv):
                                mk = famv == fname
                                fr.setdefault((f, fname), []).append(hit[mk].sum() / max(wa[mk].sum(), 1))
                    if b < Bp:
                        pv.append(R.pauc(max_fpr, wa, we))
                for f in fprs:
                    if vals[f]:
                        rec_arr[f][b, i, j] = np.mean(vals[f])
                if b < Bp and pv:
                    pauc[b, i, j] = np.mean(pv)
                for k_, v in fr.items():
                    fam.setdefault((t, m) + k_, []).append(np.mean(v))
        if b in (0, 9, 99) or (b + 1) % 500 == 0:
            print(f"  bootstrap {b + 1}/{B} ({time.time() - t0:.0f}s)", flush=True)
    return tasks, rec_arr, pauc, fam


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["cic", "ton"], required=True)
    ap.add_argument("--main-run", required=True, help="E1 or E3 (every binary task except the pooled one)")
    ap.add_argument("--pooled-run", required=True, help="E14 corrected pooled run")
    ap.add_argument("--task-dir", required=True)
    ap.add_argument("--ceiling-json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fprs", nargs="+", type=float, default=[0.001, 0.005, 0.01])
    ap.add_argument("--max-fpr", type=float, default=0.01)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--boot-pauc", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400); pd.set_option("display.max_columns", 30)
    pooled = POOLED[a.dataset]
    ceiling = set(json.load(open(a.ceiling_json))["ceiling"])
    allt = sorted(os.path.basename(p)[:-5] for p in os.listdir(a.task_dir) if p.endswith(".json"))
    binary = [t for t in allt if len(json.load(open(os.path.join(a.task_dir, t + ".json")))["classes"]) == 2]
    singles = [t for t in binary if t != pooled]
    group_of = {t: ("ceiling" if t in ceiling else ("families" if a.dataset == "cic" else "types")) for t in singles}
    group_of[pooled] = "pooled"
    models_all = set()
    D1, w1 = load_run(a.main_run, singles, a.task_dir, models_all)
    D2, w2 = load_run(a.pooled_run, [pooled], a.task_dir, models_all)
    D3, w3 = load_run(a.main_run, [pooled], a.task_dir, models_all)
    worst = max(w1, w2, w3)
    print(f"[0] alignment and orientation: largest |macro-F1 rebuilt (score >= 0 = attack) - metrics.csv| = {worst:.2e}")
    if worst > 1e-9:
        raise RuntimeError("saved scores do not reproduce metrics.csv")
    data = {**D1, **D2}
    any_rec = next(iter(next(iter(data.values())).values()))
    n_cal = len(next(v for v in any_rec.values() if isinstance(v, tuple))[1])
    for f in a.fprs:
        if n_cal * f < 10:
            print(f"  [!] only {n_cal * f:.1f} calibration rows above the {f:g} quantile: thresholds and intervals at "
                  f"this target are unreliable")
    groups_sens = {pooled + " (original sampling)": D3[pooled]} if pooled in D3 else {}
    for k, v in groups_sens.items():
        group_of[k] = "pooled_original"
    data_all = {**data, **groups_sens}

    # ---- point estimates (all models)
    P, F, G = point_rows(data_all, group_of, a.fprs, a.max_fpr)
    P.to_csv(os.path.join(a.out, "e15_operating_points_per_seed.csv"), index=False)
    F.to_csv(os.path.join(a.out, "e15_family_recall_per_seed.csv"), index=False)
    G.to_csv(os.path.join(a.out, "e15_input_groups_per_seed.csv"), index=False)
    chk = G.groupby(["task", "model", "seed", "target_fpr"]).n_attack_rows.sum().reset_index()
    nat = P.groupby(["task", "model", "seed", "target_fpr"]).n_attack.first().reset_index()
    ok = (chk.merge(nat, on=["task", "model", "seed", "target_fpr"]).eval("n_attack_rows == n_attack")).all()
    print(f"[6] input groups sum to the evaluated attack rows in every case: {bool(ok)}")

    # ---- bootstrap (main models) on the primary data, then on the original pooled task (sensitivity)
    models = [m for m in MAIN if m in models_all]
    rng = np.random.default_rng(a.seed)
    print(f"[3] bootstrap: {a.boot} replicates ({a.boot_pauc} for partial AUC), {len(data_all)} task sets, "
          f"{len(models)} models")
    tasks, REC, PA, FAM = bootstrap(data_all, models, a.fprs, a.boot, a.boot_pauc, a.max_fpr, rng,
                                    {pooled, *groups_sens})
    ti = {t: i for i, t in enumerate(tasks)}; mi = {m: j for j, m in enumerate(models)}

    # ---- summaries with intervals
    S = []
    pm = P.groupby(["task", "group", "model", "target_fpr"]).agg(
        recall=("recall", "mean"), achieved_fpr=("achieved_fpr", "mean"), FP=("FP", "mean"), TP=("TP", "mean"),
        n_eval=("n_eval", "first"), n_attack=("n_attack", "first"), distinct_scores=("distinct_scores", "median"),
        ties_cal_at_t=("ties_cal_at_t", "median"), retro_recall=("retro_recall_at_matched_fpr", "mean"),
        pAUC_1pct=("pAUC_1pct", "mean"), AUC=("AUC", "mean"),
        **{f"precision@prev{p * 100:g}%": (f"precision@prev{p * 100:g}%", "mean") for p in PREVALENCES}).reset_index()
    for _, r in pm.iterrows():
        d = r.to_dict()
        if r.model in mi and r.task in ti:
            d["recall_CI_low"], d["recall_CI_high"] = np.nanpercentile(REC[r.target_fpr][:, ti[r.task], mi[r.model]], [2.5, 97.5])
            d["pAUC_CI_low"], d["pAUC_CI_high"] = np.nanpercentile(PA[:, ti[r.task], mi[r.model]], [2.5, 97.5])
        S.append(d)
    S = pd.DataFrame(S)
    S.round(6).to_csv(os.path.join(a.out, "e15_operating_points_summary.csv"), index=False)

    # ---- paired comparisons per task and per group
    rows = []
    groups = sorted(set(group_of[t] for t in tasks))
    for gname in groups:
        gt = [t for t in tasks if group_of[t] == gname]
        for cid, x, y in PRIMARY:
            if x not in mi or y not in mi:
                continue
            ends = [("pAUC_1pct", PA)] + [(f"recall@{f:g}", REC[f]) for f in a.fprs]
            for ename, arr in ends:
                dtask = arr[:, [ti[t] for t in gt], mi[x]] - arr[:, [ti[t] for t in gt], mi[y]]
                dg = np.nanmean(dtask, axis=1)
                col = "pAUC_1pct" if ename == "pAUC_1pct" else "recall"
                pt = P[P.task.isin(gt) & P.model.isin([x, y])]
                if ename != "pAUC_1pct":
                    pt = pt[pt.target_fpr == float(ename.split("@")[1])]
                else:
                    pt = pt[pt.target_fpr == a.fprs[0]]
                W = pt.pivot_table(index=["task", "seed"], columns="model", values=col)
                dd = (W[x] - W[y]).dropna() if x in W and y in W else pd.Series(dtype=float)
                tmeans = dd.groupby(level="task").mean() if len(dd) else pd.Series(dtype=float)
                rows.append({"group": gname, "tasks": len(gt), "id": cid, "comparison": f"{x} - {y}", "endpoint": ename,
                             "primary_endpoint": ename == "pAUC_1pct", "mean_diff": float(dd.mean()) if len(dd) else np.nan,
                             "CI_low": np.nanpercentile(dg, 2.5), "CI_high": np.nanpercentile(dg, 97.5), "p_boot": boot_p(dg),
                             "tasks_pos": f"{int((tmeans > 0).sum())}/{len(tmeans)}",
                             "task_seed_pairs_pos": f"{int((dd > 0).sum())}/{len(dd)}"})
    C = pd.DataFrame(rows)
    C["p_holm_primary"] = np.nan
    for gname in groups:
        mk = (C.group == gname) & C.primary_endpoint
        C.loc[mk, "p_holm_primary"] = holm(C.loc[mk, "p_boot"])
    C.round(5).to_csv(os.path.join(a.out, "e15_paired_comparisons.csv"), index=False)

    # ---- family recall from the pooled detectors (point + intervals) and volumetric share
    fr = []
    for task in [t for t in tasks if group_of[t] in ("pooled", "pooled_original")]:
        Ft = F[F.task == task]
        for m in models:
            for f in a.fprs:
                sub = Ft[(Ft.model == m) & (Ft.target_fpr == f)]
                if sub.empty:
                    continue
                per = sub.groupby("family").agg(recall=("recall", "mean"), missed=("missed", "mean"), n=("n", "first"))
                det = sub.groupby("family").detected.mean()
                vol = det[[x for x in det.index if x in VOLUMETRIC[a.dataset]]].sum() / max(det.sum(), 1e-12)
                for fam, r in per.iterrows():
                    arr = FAM.get((task, m, f, fam))
                    lo, hi = (np.percentile(arr, [2.5, 97.5]) if arr else (np.nan, np.nan))
                    fr.append({"task": task, "model": m, "target_fpr": f, "family": fam, "recall": r.recall,
                               "CI_low": lo, "CI_high": hi, "missed_mean": r.missed, "n": r.n})
                fr.append({"task": task, "model": m, "target_fpr": f, "family": "MACRO-AVERAGE",
                           "recall": per.recall.mean(), "n": per.n.sum()})
                fr.append({"task": task, "model": m, "target_fpr": f, "family": "MINIMUM", "recall": per.recall.min()})
                fr.append({"task": task, "model": m, "target_fpr": f, "family": "VOLUMETRIC SHARE OF DETECTIONS",
                           "recall": vol})
    FR = pd.DataFrame(fr)
    FR.round(5).to_csv(os.path.join(a.out, "e15_family_recall_summary.csv"), index=False)
    # paired family-level differences (macro-average and minimum over families), bootstrap
    fd = []
    for task in [t for t in tasks if group_of[t] in ("pooled", "pooled_original")]:
        fams = sorted(set(F[F.task == task].family))
        for x, y in FAMILY_CONTROLS:
            for f in a.fprs:
                ax = np.array([FAM.get((task, x, f, fm), [np.nan] * a.boot) for fm in fams])
                ay = np.array([FAM.get((task, y, f, fm), [np.nan] * a.boot) for fm in fams])
                if ax.size == 0 or np.isnan(ax).all() or np.isnan(ay).all():
                    continue
                dmac = ax.mean(0) - ay.mean(0); dmin = ax.min(0) - ay.min(0)
                for nm, d in (("macro-average recall", dmac), ("minimum family recall", dmin)):
                    fd.append({"task": task, "comparison": f"{x} - {y}", "target_fpr": f, "summary": nm,
                               "mean_diff": float(np.nanmean(d)), "CI_low": np.nanpercentile(d, 2.5),
                               "CI_high": np.nanpercentile(d, 97.5), "p_boot": boot_p(d)})
                for k_, fm in enumerate(fams):
                    d = ax[k_] - ay[k_]
                    fd.append({"task": task, "comparison": f"{x} - {y}", "target_fpr": f, "summary": f"family {fm}",
                               "mean_diff": float(np.nanmean(d)), "CI_low": np.nanpercentile(d, 2.5),
                               "CI_high": np.nanpercentile(d, 97.5), "p_boot": boot_p(d)})
    FD = pd.DataFrame(fd)
    FD.round(5).to_csv(os.path.join(a.out, "e15_family_paired.csv"), index=False)

    # ---- input-group summary and prevalence
    GS = G[G.model.isin(models)].groupby(["task", "model", "target_fpr", "input_group"]).agg(
        n_attack_rows=("n_attack_rows", "mean"), recall=("recall", "mean")).reset_index()
    GS.round(4).to_csv(os.path.join(a.out, "e15_input_groups_summary.csv"), index=False)

    # ---- print the main tables
    show = S[S.model.isin(models)].copy()
    show["recall [CI]"] = show.apply(lambda r: f"{r.recall:.3f} [{r.get('recall_CI_low', np.nan):.3f}, {r.get('recall_CI_high', np.nan):.3f}]", axis=1)
    show["achieved FPR (FP/n)"] = show.apply(lambda r: f"{r.achieved_fpr:.6f} ({r.FP:.1f}/{int(r.n_eval)})", axis=1)
    for gname in groups:
        gt = [t for t in tasks if group_of[t] == gname]
        print(f"\n=== group '{gname}': {gt} ===")
        for f in a.fprs:
            T = show[show.task.isin(gt) & (show.target_fpr == f)]
            print(f"-- target FPR {f:g}: recall [95% CI] | achieved FPR (mean FP / benign evaluation rows) | distinct scores --")
            print(T.pivot_table(index="model", columns="task", values="recall [CI]", aggfunc="first").reindex(models).to_string())
            print(T.pivot_table(index="model", columns="task", values="achieved FPR (FP/n)", aggfunc="first").reindex(models).to_string())
        T = show[show.task.isin(gt) & (show.target_fpr == a.fprs[0])]
        T = T.assign(pauc=T.apply(lambda r: f"{r.pAUC_1pct:.3f} [{r.get('pAUC_CI_low', np.nan):.3f}, {r.get('pAUC_CI_high', np.nan):.3f}]", axis=1))
        print("-- partial AUC (FPR <= 1%) [95% CI] --")
        print(T.pivot_table(index="model", columns="task", values="pauc", aggfunc="first").reindex(models).to_string())
        Cg = C[(C.group == gname)]
        print("-- primary comparisons (group mean over tasks; Holm over L1-L8 for the primary endpoint) --")
        print(Cg[["id", "comparison", "endpoint", "mean_diff", "CI_low", "CI_high", "p_boot", "p_holm_primary",
                  "tasks_pos", "task_seed_pairs_pos"]].round(4).to_string(index=False))
    if len(FR):
        print("\n=== pooled detectors: recall per family at one common threshold (mean over seeds) ===")
        for task in sorted(set(FR.task)):
            for f in a.fprs:
                T = FR[(FR.task == task) & (FR.target_fpr == f)].pivot_table(index="family", columns="model", values="recall", aggfunc="first")
                print(f"-- {task}, target FPR {f:g} --")
                print(T.reindex(columns=models).round(3).to_string())
    if len(FD):
        print("\n=== pooled detectors: paired family-level differences (macro-average and minimum) ===")
        print(FD[FD.summary.isin(["macro-average recall", "minimum family recall"])].round(4).to_string(index=False))
    print("\n=== recall on previously unmatched vs matched input representations (attack rows; mean over seeds) ===")
    print(GS[GS.target_fpr == a.fprs[-1]].pivot_table(index=["task", "model"], columns="input_group",
          values=["n_attack_rows", "recall"]).round(3).to_string())
    print(f"\nsaved e15_*.csv in {a.out}")


if __name__ == "__main__":
    main()
