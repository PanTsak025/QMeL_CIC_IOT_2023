"""
Geometry of a representation (PROTOCOL 7, RQ3), measured on validation rows.

Per pair of classes (rho = attack or class a, sigma = benign or class b):
    purity_a = Tr(rho^2), purity_b = Tr(sigma^2), overlap = Tr(rho sigma), normalised overlap = C / sqrt(A B),
    D_HS = Tr[(rho - sigma)^2], trace distance = 1/2 ||rho - sigma||_1 (exact, from the eigenvalues of rho - sigma),
    KTA = y^T K y / (N ||K||_F) with labels +-1 (binary), kernel concentration = mean and std of the off-diagonal
    fidelities over all rows (all fidelities near 0 = concentration, the kernel carries little information).
Several classes: the pairwise quantities averaged over all class pairs.
"""
from __future__ import annotations

import itertools

import numpy as onp

from . import encoding as enc


def density(S):
    return (S.T @ S.conj()) / len(S)


def pair_geometry(Sa, Sb):
    Kaa, Kbb, Kab = (onp.asarray(enc.gram(x, y)) for x, y in ((Sa, Sa), (Sb, Sb), (Sa, Sb)))
    A, B, C = Kaa.mean(), Kbb.mean(), Kab.mean()
    ev = onp.linalg.eigvalsh(density(Sa) - density(Sb))
    return {"purity_a": A, "purity_b": B, "overlap": C, "normalised_overlap": C / onp.sqrt(A * B),
            "D_HS": A + B - 2 * C, "trace_distance": 0.5 * onp.abs(ev).sum()}


def geometry(cfg, prm, A, y, n_classes, rows_per_class=200):
    groups = [enc.states(cfg, prm, A[y == c][:rows_per_class]) for c in range(n_classes)]
    pairs = [pair_geometry(groups[a], groups[b]) for a, b in itertools.combinations(range(n_classes), 2)]
    out = {k: float(onp.mean([p[k] for p in pairs])) for k in pairs[0]}
    S = onp.concatenate(groups)
    K = onp.asarray(enc.gram(S, S))
    off = K[~onp.eye(len(K), dtype=bool)]
    out["kernel_offdiag_mean"], out["kernel_offdiag_std"] = float(off.mean()), float(off.std())
    if n_classes == 2:      # binary: groups[0] = benign, groups[1] = attack
        t = onp.r_[-onp.ones(len(groups[0])), onp.ones(len(groups[1]))]
        out["KTA"] = float(t @ K @ t / (len(t) * onp.sqrt((K * K).sum())))
    return out
