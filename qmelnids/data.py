"""
Task files and per-run data (PROTOCOL 4.4).

A task file pair <prefix>.npz / <prefix>.json is written by data/build_tasks_cic.py. The npz holds
    X_cand, y_cand        training candidates (rows are drawn from here, nested across sizes)
    X_val, y_val          validation (selection of checkpoints and hyper-parameters)
    X_test, y_test        fixed test set
    X_calib               benign rows for threshold calibration (binary tasks only)
    X_benign_large        large benign test set for low false-alarm metrics (binary tasks only)
    feature_names         eligible features (cleaned, log1p applied, not scaled)
and the json holds the class names and the mRMR ranking computed on a DISJOINT selection pool.
Labels are integers 0..K-1 (binary: 0 = benign, 1 = attack).

Study 1 pilot files (X_train / y_train in {-1, +1}, "mRMR_ranking") are read as well (legacy mode), so the new
code can reproduce a pilot number.
"""
from __future__ import annotations

import json

import numpy as onp


def load_task(prefix: str) -> dict:
    d = onp.load(prefix + ".npz", allow_pickle=False)
    info = json.load(open(prefix + ".json"))
    names = [str(n) for n in d["feature_names"]]
    if "X_cand" in d.files:
        out = {"Xc": d["X_cand"], "yc": d["y_cand"].astype(int), "Xv": d["X_val"], "yv": d["y_val"].astype(int),
               "Xt": d["X_test"], "yt": d["y_test"].astype(int), "classes": info["classes"],
               "ranking": info["mRMR_ranking"], "legacy": False}
        for k in ("X_calib", "X_benign_large"):
            out[k] = d[k] if k in d.files else None
    else:   # Study 1 pilot task file
        lab = lambda y: (y.astype(int) == 1).astype(int)
        out = {"Xc": d["X_train"], "yc": lab(d["y_train"]), "Xv": d["X_val"], "yv": lab(d["y_val"]),
               "Xt": d["X_test"], "yt": lab(d["y_test"]), "classes": ["Benign", info["positive"]],
               "ranking": info["mRMR_ranking"], "legacy": True, "X_calib": None, "X_benign_large": None}
    out["names"] = names
    out["info"] = info
    return out


def training_rows(yc, n: int, seed: int) -> onp.ndarray:
    """The first n rows per class of a seeded permutation (nested across n). Classes are visited from the highest
    label down, which for binary tasks is the order of the Study 1 pilot (attack first, then benign)."""
    rng = onp.random.default_rng(seed)
    classes = sorted(set(int(c) for c in yc), reverse=True)
    short = {c: int((yc == c).sum()) for c in classes if (yc == c).sum() < n}
    if short:   # never oversample and never train on fewer rows than requested (PROTOCOL 0, v1.3)
        raise ValueError(f"{n} training rows per class requested, but class(es) have only {short} candidates")
    return onp.concatenate([rng.permutation(onp.flatnonzero(yc == c))[:n] for c in classes])


def feature_columns(task: dict, q: int) -> list[int]:
    if q > len(task["ranking"]):
        raise ValueError(f"only {len(task['ranking'])} ranked features, {q} requested")
    return [task["names"].index(f) for f in task["ranking"][:q]]


def mask_columns(task: dict, cols: list[int], masked: list[str]) -> list[int]:
    """Positions (within the selected columns) of features to be masked (masking control, PROTOCOL 4.3)."""
    return [j for j, c in enumerate(cols) if task["names"][c] in set(masked)]
