"""
Objectives that train the encoding (PROTOCOL 5.2), written with fidelities only.

For two classes with statevectors Sa (attack) and Sb (benign):
    A = Tr(rho^2)    = mean fidelity over attack-attack pairs
    B = Tr(sigma^2)  = mean fidelity over benign-benign pairs
    C = Tr(rho sigma)= mean fidelity over attack-benign pairs
    D_HS = Tr[(rho - sigma)^2] = A + B - 2C

    HS-QMeL          1 - D_HS / 2                     (Lloyd et al. 2020)
    normalised QMeL  C / sqrt(A B)                    (cosine between rho and sigma)
    KTA loss         1 - y^T K y / (N ||K||_F)        (kernel-target alignment, labels +-1)

With m rows per class: y^T K y = m^2 D_HS (tests/test_math.py), so HS-QMeL maximises the unnormalised alignment.

Several classes: the pairwise cost averaged over all pairs of classes (KTA: one-vs-rest labels are not used;
multiclass KTA is not part of the protocol).
"""
from __future__ import annotations

import itertools

from pennylane import numpy as pnp

from .encoding import gram


def hs_terms(Sa, Sb):
    """(A, B, C) from statevectors; differentiable."""
    return gram(Sa, Sa).mean(), gram(Sb, Sb).mean(), gram(Sa, Sb).mean()


def pair_cost(A, B, C, kind: str):
    if kind == "hs":
        return 1 - 0.5 * (A + B - 2 * C)
    if kind == "normalized":
        return C / pnp.sqrt(A * B)
    raise ValueError(kind)


def class_cost(groups, kind: str):
    """QMeL cost for any number of classes: mean pairwise cost over class pairs.
    groups: list of statevector arrays, one per class (in class order)."""
    self_ = [gram(G, G).mean() for G in groups]
    costs = [pair_cost(self_[a], self_[b], gram(groups[a], groups[b]).mean(), kind)
             for a, b in itertools.combinations(range(len(groups)), 2)]
    return sum(costs) / len(costs)


def kta_loss(groups):
    """Binary kernel-target alignment loss; groups = [benign states, attack states] (labels -1, +1)."""
    if len(groups) != 2:
        raise ValueError("KTA is defined here for binary tasks only")
    S = pnp.concatenate(groups)
    t = pnp.array([-1.0] * len(groups[0]) + [1.0] * len(groups[1]), requires_grad=False)
    K = gram(S, S)
    return 1 - (t @ K @ t) / (len(t) * pnp.sqrt(pnp.sum(K * K)))


def cost(groups, kind: str):
    """Dispatch: 'hs', 'normalized' (any number of classes) or 'kta' (binary)."""
    if kind == "kta":
        return kta_loss(groups)
    return class_cost(groups, kind)
