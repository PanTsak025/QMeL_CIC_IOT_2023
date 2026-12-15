"""
Quantum encodings (feature maps) and the fidelity kernel.

Trainable encoding (PROTOCOL 5.1), q qubits, one feature per qubit, L layers, data uploaded L+1 times:

    U_eta(x) = D_L(x) W_{L-1} D_{L-1}(x) ... W_0 D_0(x)
    D_l(x)   = prod_i RX(s[l, i] * x_i)                     data upload with a trainable scale per feature and upload
    W_l      = prod_i RY(beta_{l,i}) * prod_i IsingZZ(gamma_{l,i}) on neighbours (i, i+1)

Parameters: theta = L * (2q - 1) gate angles, scale = (L + 1) * q input scales.
At theta = 0 and scale = 1/(L+1) every RX on qubit i adds up to RX(x_i): the plain angle encoding, whose
fidelity kernel is prod_i cos^2((x_i - x'_i) / 2). Training starts next to it: theta ~ N(0, 0.1), because
theta = 0 has exactly zero gradient (symmetry).

Scales-only encoding (arm A16): the same data uploads, no ZZ / RY gates (theta has length 0).

The architecture follows Lloyd et al. (2020), arXiv:2001.03622, with per-upload input scales (Study 1 pilot).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as onp
import pennylane as qml
from pennylane import numpy as pnp


@dataclass(frozen=True)
class MapConfig:
    n_qubits: int
    n_layers: int = 2
    gates: bool = True          # False = scales-only encoding (A16)


def n_theta(cfg: MapConfig) -> int:
    return cfg.n_layers * (2 * cfg.n_qubits - 1) if cfg.gates else 0


def n_map_params(cfg: MapConfig) -> int:
    return n_theta(cfg) + (cfg.n_layers + 1) * cfg.n_qubits


def angle_params(cfg: MapConfig) -> dict:
    """theta = 0, scale = 1/(L+1): exactly the plain angle encoding."""
    return {"theta": onp.zeros(n_theta(cfg)),
            "scale": onp.full((cfg.n_layers + 1, cfg.n_qubits), 1.0 / (cfg.n_layers + 1))}


def start_params(cfg: MapConfig, rng: onp.random.Generator, std: float = 0.1) -> dict:
    """Starting point of every trained encoding: next to the angle encoding (theta ~ N(0, std))."""
    p = angle_params(cfg)
    p["theta"] = rng.normal(0, std, n_theta(cfg))
    return p


def feature_map(a, theta, scale, cfg: MapConfig):
    """Apply U_eta(a). a: (B, q) angles in [0, pi] (or (q,))."""
    q, L = cfg.n_qubits, cfg.n_layers
    t = 0
    for l in range(L):
        for i in range(q):
            qml.RX(scale[l, i] * a[..., i], wires=i)
        if cfg.gates:
            for i in range(q - 1):
                qml.IsingZZ(theta[t], wires=[i, i + 1]); t += 1
            for i in range(q):
                qml.RY(theta[t], wires=i); t += 1
    for i in range(q):
        qml.RX(scale[L, i] * a[..., i], wires=i)


_STATE_FNS: dict = {}


def state_fn(cfg: MapConfig):
    """f(prm, A) -> statevectors (B, 2**q). prm values may be autograd arrays (differentiable) or numpy."""
    if cfg not in _STATE_FNS:
        dev = qml.device("default.qubit", wires=cfg.n_qubits)

        @qml.qnode(dev, interface="autograd")
        def _state(a, theta, scale):
            feature_map(a, theta, scale, cfg)
            return qml.state()

        def f(prm, A):
            return _state(pnp.array(A, requires_grad=False), prm["theta"], prm["scale"])

        _STATE_FNS[cfg] = f
    return _STATE_FNS[cfg]


def states(cfg: MapConfig, prm: dict, A, chunk: int = 8192) -> onp.ndarray:
    """Non-differentiable statevectors of many rows, in chunks."""
    f = state_fn(cfg)
    fixed = {k: pnp.array(v, requires_grad=False) for k, v in prm.items()}
    out = [onp.asarray(f(fixed, A[i:i + chunk])) for i in range(0, len(A), chunk)]
    return onp.concatenate(out) if out else onp.zeros((0, 2 ** cfg.n_qubits), complex)


def gram(Sa, Sb):
    """Fidelity kernel K_ij = |<a_i|b_j>|^2 (works with autograd arrays)."""
    ov = Sa @ pnp.conj(Sb).T
    return pnp.real(ov * pnp.conj(ov))


def to_angles(X, lo, hi):
    """Each feature to [0, pi] with the 1st/99th percentile of the TRAINING rows (clipped)."""
    span = onp.where(hi > lo, hi - lo, 1.0)
    return onp.pi * onp.clip((X - lo) / span, 0.0, 1.0)
