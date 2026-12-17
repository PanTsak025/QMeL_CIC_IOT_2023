"""
The arms (PROTOCOL 5.4) and one job = (task, qubits, training size, seed).

Arm = what trains the encoding x which readout. Arms that share a trained encoding reuse it (no retraining):

    A1  fixed            fidelity      A2  fixed            QSVM      A3  fixed            VQC (frozen)
    A4  HS-QMeL          fidelity      A5  HS-QMeL          QSVM      A6  HS-QMeL          VQC (frozen)
    A7  norm. QMeL       fidelity      A8  norm. QMeL       QSVM      A9  norm. QMeL       VQC (frozen)
    A10 HS-QMeL -> fine-tuned VQC      A11 norm. QMeL -> fine-tuned VQC
    A12 end-to-end VQC                 A13 end-to-end encoding + fidelity   A14 end-to-end encoding + QSVM
    A15 joint (1-lam) log-loss + lam normalised QMeL, VQC                  A16 scales-only encoding, end-to-end VQC
    K1  KTA              fidelity      K2  KTA              QSVM      K3  KTA              VQC (frozen)   (E11)
    A12x900  A12 trained for 900 steps (budget control, E12)

Budgets (PROTOCOL 6): QMeL/KTA 300 full-batch steps; every VQC readout 600 steps (A12x900: 900).
e2e_steps (default = vqc_steps) only exists to reproduce the Study 1 pilot, where end-to-end had 600 steps
and the other VQCs 300.
"""
from __future__ import annotations

import hashlib
import time

import numpy as onp

from . import encoding as enc
from .classical import fit_classical
from .data import (composition, feature_columns, interleave_order, load_task, mask_columns, task_families,
                   training_rows)
from .geometry import geometry
from .metrics import binary_metrics, multiclass_metrics, operating_points
from .training import fidelity_scores, qsvm, readout_qubits, reference_states, train_encoding, train_vqc

ALL_ARMS = [f"A{i}" for i in range(1, 17)]
ENCODING_OF = {"A4": "hs", "A5": "hs", "A6": "hs", "A10": "hs", "A7": "normalized", "A8": "normalized",
               "A9": "normalized", "A11": "normalized", "K1": "kta", "K2": "kta", "K3": "kta"}
VQC_ARMS = {"A3", "A6", "A9", "A10", "A11", "A12", "A13", "A14", "A15", "A16", "K3", "A12x900"}

DEFAULTS = {"layers": 2, "var_layers": 2, "init_std": 0.1, "qmel_steps": 300, "qmel_lr": 0.03, "eval_every": 25,
            "eval_rows": 200, "qmel_batch": 0, "vqc_steps": 600, "e2e_steps": None, "vqc_batch": 32, "vqc_lr": 0.05, "n_ref": 200,
            "qsvm_C": [0.1, 1, 10, 100], "rbf_gammas": [0.03, 0.1, 0.3, 1, 3], "lambda_grid": [0.1, 0.25, 0.5],
            "geometry_rows": 200, "masked_features": [],
            # PROTOCOL v1.6 (E14). Defaults reproduce E1-E12 exactly.
            "val_order": "file",        # "family_interleave": pooled classes alternate families in validation order
            "train_stratify": False}    # True: pooled classes draw an equal number of training rows per family


def prepare(task_prefix: str, q: int, n: int, seed: int, s: dict) -> dict:
    """Rows, columns, masking and angles for one job (everything fitted on the training rows only)."""
    T = load_task(task_prefix)
    cols = feature_columns(T, q)
    fam = None if T["legacy"] else task_families(task_prefix)
    if s.get("val_order", "file") == "family_interleave" and fam is not None:
        o = interleave_order(T["yv"], fam["val"])
        T["Xv"], T["yv"], fam["val"] = T["Xv"][o], T["yv"][o], fam["val"][o]
    elif s.get("val_order", "file") not in ("file", "family_interleave"):
        raise ValueError(s["val_order"])
    idx = training_rows(T["yc"], n, seed, None if fam is None else fam["cand"], bool(s.get("train_stratify")))
    X_tr, y_tr = T["Xc"][idx][:, cols].copy(), T["yc"][idx]
    sets = {"va": T["Xv"][:, cols].copy(), "te": T["Xt"][:, cols].copy()}
    if T["X_calib"] is not None:
        sets["cal"] = T["X_calib"][:, cols].astype(float)
        sets["big"] = T["X_benign_large"][:, cols].astype(float)
    masked = mask_columns(T, cols, s["masked_features"])
    if masked:      # masking control: the column carries no information (training median everywhere)
        med = onp.median(X_tr[:, masked], axis=0)
        for X in [X_tr, *sets.values()]:
            X[:, masked] = med
    lo, hi = onp.percentile(X_tr, 1, axis=0), onp.percentile(X_tr, 99, axis=0)
    A = {k: enc.to_angles(X, lo, hi) for k, X in sets.items()}
    return {"T": T, "cols": cols, "features": [T["names"][c] for c in cols], "masked": masked,
            "A_tr": enc.to_angles(X_tr, lo, hi), "y_tr": y_tr, "A": A, "K": len(T["classes"]),
            "X_tr_all": T["Xc"][idx], "X_va_all": T["Xv"], "X_te_all": T["Xt"],
            "X_cal_all": T["X_calib"], "X_big_all": T["X_benign_large"], "sampling": sampling_record(T, fam, idx, s)}


def sampling_record(T, fam, idx, s):
    """Family composition of every slice a job uses (PROTOCOL v1.6): training subset, full validation, the QMeL
    checkpoint subset (first eval_rows per class), the geometry subset (first geometry_rows per class), test."""
    if fam is None:
        return None
    first = lambda k: onp.concatenate([onp.flatnonzero(T["yv"] == c)[:k] for c in sorted(set(T["yv"].tolist()))])
    return {"val_order": s.get("val_order", "file"), "train_stratify": bool(s.get("train_stratify")),
            "candidates": composition(fam["cand"], T["yc"]), "train": composition(fam["cand"], T["yc"], idx),
            "validation_full (VQC, QSVM, classical)": composition(fam["val"], T["yv"]),
            "validation_qmel": composition(fam["val"], T["yv"], first(s["eval_rows"])),
            "validation_geometry": composition(fam["val"], T["yv"], first(s["geometry_rows"])),
            "test": composition(fam["test"], T["yt"]),
            "train_rows_hash": hashlib.sha1(onp.sort(idx).tobytes()).hexdigest()}


def select_lambda(task_prefix, q, n, s, seed=0):
    """lambda for A15, chosen on validation macro-F1 with one seed (PROTOCOL 6); ties -> the smallest lambda
    (closest to plain end-to-end training)."""
    P = prepare(task_prefix, q, n, seed, s)
    cfg = enc.MapConfig(q, s["layers"])
    res = {}
    for lam in s["lambda_grid"]:
        _, f1, _ = train_vqc(cfg, None, P["A_tr"], P["y_tr"], P["A"]["va"], P["T"]["yv"], P["K"], "joint", s,
                             seed, lam=lam)
        res[lam] = f1
    best = max(res.values())
    return min(l for l, f in res.items() if f == best), res      # ties: the smallest lambda


def run_job(task_prefix: str, q: int, n: int, seed: int, arms: list[str], classical: list[str], settings: dict,
            lam: float | None = None) -> dict:
    s = {**DEFAULTS, **settings}
    P = prepare(task_prefix, q, n, seed, s)
    K, A_tr, y_tr, A, yv = P["K"], P["A_tr"], P["y_tr"], P["A"], P["T"]["yv"]
    cfg, cfg_s = enc.MapConfig(q, s["layers"]), enc.MapConfig(q, s["layers"], gates=False)
    vqc_ok = readout_qubits(K) <= q
    scorers, timing, maps, skipped = {}, {}, {"fixed": (cfg, enc.angle_params(cfg))}, []

    def timed(name, fn):
        t0 = time.time()
        out = fn()
        timing[name] = time.time() - t0
        return out

    # ---- encodings trained alone (QMeL / KTA)
    for kind in sorted({ENCODING_OF[a] for a in arms if a in ENCODING_OF}):
        if kind == "kta" and K != 2:
            skipped += [a for a in arms if ENCODING_OF.get(a) == "kta"]
            continue
        prm, start, end = timed(f"encoding:{kind}", lambda: train_encoding(cfg, A_tr, y_tr, A["va"], yv, kind, s, seed))
        maps[kind] = (cfg, prm)
        timing[f"objective_start:{kind}"], timing[f"objective_end:{kind}"] = start, end

    def fid(name, key):
        c, prm = maps[key]
        refs = reference_states(c, prm, A_tr, y_tr, K, s["n_ref"], seed)
        scorers[name] = lambda X, c=c, prm=prm, refs=refs: fidelity_scores(c, prm, refs, X)

    def svm(name, key):
        c, prm = maps[key]
        fn, C = timed(name, lambda: qsvm(c, prm, A_tr, y_tr, A["va"], yv, s["qsvm_C"], seed))
        scorers[name] = fn
        timing[f"C:{name}"] = C

    def vqc(name, key, mode, c=cfg, steps=None, lam_=0.0):
        if not vqc_ok:
            skipped.append(name)
            return None
        prm = maps[key][1] if key else None
        fn, _, _ = timed(name, lambda: train_vqc(c, prm, A_tr, y_tr, A["va"], yv, K, mode, s, seed, steps, lam_))
        scorers[name] = fn
        return fn

    for name, key in (("A1", "fixed"), ("A4", "hs"), ("A7", "normalized"), ("K1", "kta")):
        if name in arms and key in maps:
            fid(name, key)
    for name, key in (("A2", "fixed"), ("A5", "hs"), ("A8", "normalized"), ("K2", "kta")):
        if name in arms and key in maps:
            svm(name, key)
    for name, key in (("A3", "fixed"), ("A6", "hs"), ("A9", "normalized"), ("K3", "kta")):
        if name in arms and key in maps:
            vqc(name, key, "frozen")
    for name, key in (("A10", "hs"), ("A11", "normalized")):
        if name in arms:
            fn = vqc(name, key, "finetune")
            if fn is not None:
                maps[f"finetuned:{key}"] = (cfg, {"theta": fn.params["theta"], "scale": fn.params["scale"]})
    if {"A12", "A13", "A14"} & set(arms):
        fn = vqc("A12", None, "e2e", steps=s["e2e_steps"])
        if fn is not None:
            maps["e2e"] = (cfg, {"theta": fn.params["theta"], "scale": fn.params["scale"]})
            if "A13" in arms:
                fid("A13", "e2e")
            if "A14" in arms:
                svm("A14", "e2e")
        else:
            skipped += [a for a in ("A13", "A14") if a in arms]
        if "A12" not in arms:
            scorers.pop("A12", None)
    if "A15" in arms:
        fn = vqc("A15", None, "joint", lam_=lam if lam is not None else s["lambda_grid"][0])
        if fn is not None:
            maps["joint"] = (cfg, {"theta": fn.params["theta"], "scale": fn.params["scale"]})
    if "A16" in arms:
        fn = vqc("A16", None, "e2e", c=cfg_s, steps=s["e2e_steps"])
        if fn is not None:
            maps["scales_only"] = (cfg_s, {"theta": fn.params["theta"], "scale": fn.params["scale"]})
    if "A12x900" in arms:
        vqc("A12x900", None, "e2e", steps=900)

    # ---- classical comparators (same rows, same inputs)
    if classical:
        t0 = time.time()
        cl = fit_classical(classical, A_tr, y_tr, A["va"], yv, P["X_tr_all"], P["X_va_all"], K, q, seed, s)
        timing["classical"] = time.time() - t0
        scorers.update(cl)

    # ---- evaluation
    rows, scores = [], {}
    for name, fn in scorers.items():
        all_feats = getattr(fn, "uses_all_features", False)
        pick = (lambda k_all, k_ang: P[k_all] if all_feats else A[k_ang])
        st = fn(pick("X_te_all", "te"))
        scores[f"test:{name}"] = st
        if K == 2:
            m = binary_metrics(P["T"]["yt"], st)
            if P["X_cal_all"] is not None:
                sc, sb = fn(pick("X_cal_all", "cal")), fn(pick("X_big_all", "big"))
                scores[f"big:{name}"] = sb
                m.update(operating_points(sc, st[P["T"]["yt"] == 1], sb))
        else:
            m = multiclass_metrics(P["T"]["yt"], st, K)
        sv = fn(pick("X_va_all", "va"))      # validation macro-F1: used ONLY to select the best arm / classical model
        val_f1 = binary_metrics(yv, sv)["macro_f1"] if K == 2 else multiclass_metrics(yv, sv, K)["macro_f1"]
        rows.append({"model": name, "seconds": timing.get(name, onp.nan), "val_macro_f1": val_f1, **m})
    for name in skipped:
        rows.append({"model": name, "skipped": "readout needs more qubits or a binary task"})

    geo = [{"representation": key, **geometry(c, prm, A["va"], yv, K, s["geometry_rows"])}
           for key, (c, prm) in maps.items()]
    params = {f"{key}:{k}": onp.asarray(v) for key, (c, prm) in maps.items() for k, v in prm.items()}
    meta = {"features": P["features"], "masked": [P["features"][j] for j in P["masked"]], "n_classes": K,
            "classes": P["T"]["classes"], "lambda": lam, "timing": {k: (float(v) if v is not None else None)
                                                                     for k, v in timing.items()},
            "legacy_task_file": P["T"]["legacy"], "sampling": P["sampling"]}
    return {"rows": rows, "geometry": geo, "params": params, "scores": scores, "meta": meta}
