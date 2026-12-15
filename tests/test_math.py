"""Checks of the equations the paper relies on (run: python -m pytest tests -q)."""
import numpy as onp
import pennylane as qml
import pytest
from pennylane import numpy as pnp

from qmelnids import encoding as enc
from qmelnids.classical import matched_hidden, quantum_param_count
from qmelnids.geometry import density, pair_geometry
from qmelnids.objectives import class_cost, hs_terms, kta_loss

rng = onp.random.default_rng(0)


def random_states(n, d):
    S = rng.normal(size=(n, d)) + 1j * rng.normal(size=(n, d))
    return S / onp.linalg.norm(S, axis=1, keepdims=True)


def test_shared_unitary_preserves_fidelity():
    """|<a|V^dag V|b>|^2 = |<a|b>|^2: a trained readout cannot change similarities (Lesson 1, Step 3)."""
    q = 3
    dev = qml.device("default.qubit", wires=q)
    w = rng.normal(size=qml.StronglyEntanglingLayers.shape(2, q))
    V = qml.matrix(qml.StronglyEntanglingLayers(w, wires=range(q)), wire_order=range(q))
    S = random_states(6, 2 ** q)
    assert onp.allclose(onp.asarray(enc.gram(S, S)), onp.asarray(enc.gram(S @ V.T, S @ V.T)))


def test_hs_terms_match_density_matrices():
    Sa, Sb = random_states(5, 8), random_states(7, 8)
    A, B, C = (float(x) for x in hs_terms(Sa, Sb))
    rho, sig = density(Sa), density(Sb)
    assert onp.isclose(A, onp.trace(rho @ rho).real)
    assert onp.isclose(B, onp.trace(sig @ sig).real)
    assert onp.isclose(C, onp.trace(rho @ sig).real)
    assert onp.isclose(pair_geometry(Sa, Sb)["D_HS"], onp.trace((rho - sig) @ (rho - sig)).real)


def test_alignment_equals_scaled_hs_distance():
    """Balanced classes: y^T K y = m^2 D_HS and KTA = m D_HS / (2 ||K||_F) (PROTOCOL 5.2)."""
    m = 6
    Sb, Sa = random_states(m, 8), random_states(m, 8)
    S = onp.concatenate([Sb, Sa])
    K = onp.asarray(enc.gram(S, S))
    y = onp.r_[-onp.ones(m), onp.ones(m)]
    A, B, C = (float(x) for x in hs_terms(Sa, Sb))
    D = A + B - 2 * C
    assert onp.isclose(y @ K @ y, m * m * D)
    kta = 1 - float(kta_loss([pnp.array(Sb), pnp.array(Sa)]))
    assert onp.isclose(kta, m * D / (2 * onp.linalg.norm(K)))


def test_hs_cost_two_classes():
    Sa, Sb = random_states(4, 8), random_states(4, 8)
    A, B, C = (float(x) for x in hs_terms(Sa, Sb))
    assert onp.isclose(float(class_cost([Sb, Sa], "hs")), 1 - 0.5 * (A + B - 2 * C))
    assert onp.isclose(float(class_cost([Sb, Sa], "normalized")), C / onp.sqrt(A * B))


@pytest.mark.parametrize("q", [2, 4, 6, 8])
def test_parameter_counts(q):
    cfg = enc.MapConfig(q, 2)
    assert enc.n_map_params(cfg) == 3 * q + 2 * (2 * q - 1)          # (L+1) q + L (2q - 1)
    assert enc.n_map_params(enc.MapConfig(q, 2, gates=False)) == 3 * q
    assert quantum_param_count(q, 2) == enc.n_map_params(cfg) + 6 * q + 1
    if q == 4:
        assert enc.n_map_params(cfg) == 26 and 6 * q + 1 == 25


def test_matched_mlp_size():
    P = quantum_param_count(4, 2)                                       # 51
    h = matched_hidden(4, 1, P)
    assert abs(h * (4 + 1) + (h + 1) - P) <= 4 + 1 + 1


def test_start_is_angle_encoding():
    """theta = 0, scale = 1/(L+1): fidelity = prod_i cos^2((x_i - x'_i) / 2)."""
    cfg = enc.MapConfig(3, 2)
    X = rng.uniform(0, onp.pi, size=(5, 3))
    K = onp.asarray(enc.gram(enc.states(cfg, enc.angle_params(cfg), X), enc.states(cfg, enc.angle_params(cfg), X)))
    expected = onp.prod(onp.cos((X[:, None, :] - X[None, :, :]) / 2) ** 2, axis=2)
    assert onp.allclose(K, expected)


def test_scales_only_kernel():
    """Scales-only encoding: RX(sum_l s_l x) per qubit -> product kernel with the summed scale."""
    cfg = enc.MapConfig(2, 2, gates=False)
    prm = {"theta": onp.zeros(0), "scale": rng.uniform(0.2, 1.0, size=(3, 2))}
    X = rng.uniform(0, onp.pi, size=(4, 2))
    S = enc.states(cfg, prm, X)
    tot = prm["scale"].sum(0)
    expected = onp.prod(onp.cos(tot * (X[:, None, :] - X[None, :, :]) / 2) ** 2, axis=2)
    assert onp.allclose(onp.asarray(enc.gram(S, S)), expected)
