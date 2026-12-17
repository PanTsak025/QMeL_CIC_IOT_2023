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


def training_rows(yc, n: int, seed: int, families=None, stratify: bool = False) -> onp.ndarray:
    """The first n rows per class of a seeded permutation (nested across n). Classes are visited from the highest
    label down, which for binary tasks is the order of the Study 1 pilot (attack first, then benign).

    stratify=True (PROTOCOL v1.6, E14): a class whose candidates come from several attack families (the pooled
    AllAttacks class) draws an equal number per family instead of the first n of the permutation. It uses the SAME
    permutation (so every other class, e.g. the benign rows, is identical to the unstratified draw) and takes, for
    each family, its first a_f rows in permutation order; a_f = n // k, and the n % k remaining rows go to the
    families at positions (seed + j) % k, j < n % k (families in order of first appearance in the candidates).
    Subsets stay nested across sizes whose difference is at least k. A family with fewer candidates than a_f is an
    error (never oversampled, never silently redistributed)."""
    rng = onp.random.default_rng(seed)
    classes = sorted(set(int(c) for c in yc), reverse=True)
    short = {c: int((yc == c).sum()) for c in classes if (yc == c).sum() < n}
    if short:   # never oversample and never train on fewer rows than requested (PROTOCOL 0, v1.3)
        raise ValueError(f"{n} training rows per class requested, but class(es) have only {short} candidates")
    out = []
    for c in classes:
        perm = rng.permutation(onp.flatnonzero(yc == c))
        if stratify and families is not None and len(set(families[perm])) > 1:
            out.append(_stratified_take(perm, onp.asarray(families)[perm], n, seed))
        else:
            out.append(perm[:n])
    return onp.concatenate(out)


def family_allocation(names: list, n: int, seed: int) -> dict:
    """Rows per family for n rows over the families in `names` (fixed order), remainder rotated by seed."""
    k = len(names)
    alloc = {f: n // k for f in names}
    for j in range(n % k):
        alloc[names[(seed + j) % k]] += 1
    return alloc


def _stratified_take(perm, fam_in_perm, n, seed):
    first = {}                                   # family order = first appearance in the stored candidate order
    for rank, pos in enumerate(onp.argsort(perm)):
        first.setdefault(fam_in_perm[pos], rank)
    order = sorted(first, key=first.get)
    alloc = family_allocation(order, n, seed)
    avail = {f: int((fam_in_perm == f).sum()) for f in order}
    bad = {f: (alloc[f], avail[f]) for f in order if alloc[f] > avail[f]}
    if bad:
        raise ValueError(f"stratified sampling infeasible (family: requested, available): {bad}")
    take = onp.zeros(len(perm), bool)
    for f in order:
        take[onp.flatnonzero(fam_in_perm == f)[:alloc[f]]] = True
    return perm[take]


TON_TYPES = {"normal", "backdoor", "ddos", "dos", "injection", "mitm", "password", "ransomware", "scanning", "xss"}


def family_of_label(label) -> str:
    """Attack family of a stored row label: ToN labels are already types; CIC labels are the 34 original labels,
    mapped by the cleaning script's own rule (data/prepare_cic_pools.py, single source of truth)."""
    s = str(label)
    if s in TON_TYPES:
        return s
    import importlib.util
    import os
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "prepare_cic_pools.py")
    spec = importlib.util.spec_from_file_location("prepare_cic_pools", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fam = mod.family_of(s)
    if fam is None:
        raise ValueError(f"unknown label {s!r}")
    return fam


def task_families(prefix: str) -> dict | None:
    """Family of every candidate, validation and test row (None for legacy pilot files without labels)."""
    d = onp.load(prefix + ".npz", allow_pickle=True)     # label arrays are stored as objects; our own task files
    if "label_cand" not in d.files:
        return None
    cache = {}
    conv = lambda a: onp.array([cache.setdefault(x, family_of_label(x)) for x in a.tolist()], dtype=object)
    return {"cand": conv(d["label_cand"]), "val": conv(d["label_val"]), "test": conv(d["label_test"])}


def interleave_order(y, fam) -> onp.ndarray:
    """A reordering of rows such that, within each class, families alternate round-robin (each family's rows in
    their stored order; families in order of first appearance). A class with one family keeps its order exactly."""
    y = onp.asarray(y); fam = onp.asarray(fam)
    order = onp.arange(len(y))
    for c in sorted(set(int(v) for v in y)):
        pos = onp.flatnonzero(y == c)
        fams = list(dict.fromkeys(fam[pos].tolist()))
        if len(fams) == 1:
            continue
        queues = [list(pos[fam[pos] == f]) for f in fams]
        rr = []
        while any(queues):
            for qu in queues:
                if qu:
                    rr.append(qu.pop(0))
        order[pos] = rr          # the class keeps its slots; its rows are re-sequenced inside them
    return order


def composition(fam, y, idx=None) -> dict:
    """{class: {family: count}} of the given rows (all rows if idx is None)."""
    fam = onp.asarray(fam); y = onp.asarray(y)
    if idx is not None:
        fam, y = fam[idx], y[idx]
    out = {}
    for c in sorted(set(int(v) for v in y)):
        f, n = onp.unique(fam[y == c], return_counts=True)
        out[str(c)] = {str(a): int(b) for a, b in zip(f, n)}
    return out


def feature_columns(task: dict, q: int) -> list[int]:
    if q > len(task["ranking"]):
        raise ValueError(f"only {len(task['ranking'])} ranked features, {q} requested")
    return [task["names"].index(f) for f in task["ranking"][:q]]


def mask_columns(task: dict, cols: list[int], masked: list[str]) -> list[int]:
    """Positions (within the selected columns) of features to be masked (masking control, PROTOCOL 4.3)."""
    return [j for j, c in enumerate(cols) if task["names"][c] in set(masked)]
