"""
Training of encodings and readouts (PROTOCOL 5.2-5.3, 6).

train_encoding  the encoding alone, on a QMeL / KTA objective (Adam; full batch, or qmel_batch rows per class per
                step when a class has more rows than that); the checkpoint with the best
                VALIDATION objective is kept (the angle encoding itself is a candidate).
train_vqc       a VQC readout (2 StronglyEntanglingLayers) on top of the encoding, Adam on mini-batches; the
                checkpoint with the best VALIDATION macro-F1 is kept. Modes:
                  frozen    encoding fixed at `prm`, only the readout trains           (A3, A6, A9, K3)
                  finetune  encoding starts at `prm` and trains with the readout       (A10, A11)
                  e2e       encoding starts next to the angle encoding, trains with it  (A12, A16)
                  joint     as e2e, loss (1 - lam) * log-loss + lam * normalised QMeL   (A15)
fidelity_scores mean fidelity to stored training states of each class (no trained parameters)
qsvm_scores     SVM on the precomputed fidelity kernel (classical solver; C tuned on validation)

Labels are integers 0..K-1 (binary: 0 = benign, 1 = attack).
Binary VQC: f(x) = <Z_0> + b, probability (1 + y f) / 2 with y = +-1 (as in the Study 1 pilot).
K classes: probabilities of the first r = ceil(log2 K) qubits; class c <-> basis state c; the 2^r - K unused
outcomes are dropped and the K probabilities renormalised; cross-entropy.
The random-number usage of the binary VQC mirrors the Study 1 pilot, so arm A12 reproduces its [E] arm.
"""
from __future__ import annotations

import math

import numpy as onp
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.metrics import f1_score
from sklearn.svm import SVC

from . import encoding as enc
from .objectives import cost as objective


def _groups(A, y, classes):
    return [A[y == c] for c in classes]


# ----------------------------------------------------------------------------------- encoding alone
def train_encoding(cfg: enc.MapConfig, A_tr, y_tr, A_va, y_va, kind: str, s: dict, seed: int):
    """Returns (best params, objective terms at the start, at the end)."""
    classes = sorted(set(int(c) for c in y_tr))
    f = enc.state_fn(cfg)
    rng = onp.random.default_rng(seed)
    va = [g[: s["eval_rows"]] for g in _groups(A_va, y_va, classes)]
    p0 = enc.angle_params(cfg)

    def val_cost(prm):
        fixed = {k: pnp.array(v, requires_grad=False) for k, v in prm.items()}
        return float(objective([f(fixed, g) for g in va], kind))

    start = val_cost(p0)
    theta = pnp.array(rng.normal(0, s["init_std"], enc.n_theta(cfg)), requires_grad=True)
    scale = pnp.array(p0["scale"], requires_grad=True)
    opt = qml.AdamOptimizer(s["qmel_lr"])
    tr = _groups(A_tr, y_tr, classes)
    best, best_p = start, p0

    nb = s.get("qmel_batch", 0)
    batch = nb and any(len(g) > nb for g in tr)      # full batch unless a class has more than qmel_batch rows

    def loss(t, sc, groups):
        prm = {"theta": t, "scale": sc}
        return objective([f(prm, g) for g in groups], kind)

    for step in range(1, s["qmel_steps"] + 1):
        groups = [g[rng.choice(len(g), min(nb, len(g)), replace=False)] for g in tr] if batch else tr
        loss_ = lambda t, sc: loss(t, sc, groups)
        if enc.n_theta(cfg):
            theta, scale = opt.step(loss_, theta, scale)
        else:
            scale = opt.step(lambda sc: loss_(theta, sc), scale)
        if step % s["eval_every"] == 0 or step == s["qmel_steps"]:
            cur = {"theta": onp.array(theta), "scale": onp.array(scale)}
            v = val_cost(cur)
            if v < best:
                best, best_p = v, cur
    return best_p, start, best


# ----------------------------------------------------------------------------------- VQC readout
def readout_qubits(n_classes: int) -> int:
    return 1 if n_classes == 2 else math.ceil(math.log2(n_classes))


def train_vqc(cfg: enc.MapConfig, prm, A_tr, y_tr, A_va, y_va, n_classes: int, mode: str, s: dict, seed: int,
              steps: int | None = None, lam: float = 0.0):
    """Returns (score function A -> scores, best validation macro-F1, number of trained readout parameters)."""
    q = cfg.n_qubits
    r = readout_qubits(n_classes)
    if r > q:
        raise ValueError(f"{n_classes} classes need {r} measured qubits, only {q} available")
    binary = n_classes == 2
    dev = qml.device("default.qubit", wires=q)

    @qml.qnode(dev, interface="autograd")
    def circuit(a, w, theta, scale):
        enc.feature_map(a, theta, scale, cfg)
        qml.StronglyEntanglingLayers(w, wires=range(q))
        return qml.expval(qml.PauliZ(0)) if binary else qml.probs(wires=range(r))

    rng = onp.random.default_rng(seed + 1000)
    shape = qml.StronglyEntanglingLayers.shape(n_layers=s["var_layers"], n_wires=q)
    w = pnp.array(rng.normal(0, 0.1, shape), requires_grad=True)
    b = pnp.array(0.0, requires_grad=binary)
    if mode in ("e2e", "joint"):
        theta = pnp.array(rng.normal(0, s["init_std"], enc.n_theta(cfg)), requires_grad=True)
        scale = pnp.array(enc.angle_params(cfg)["scale"], requires_grad=True)
    elif mode == "finetune":
        theta = pnp.array(prm["theta"], requires_grad=True)
        scale = pnp.array(prm["scale"], requires_grad=True)
    elif mode == "frozen":
        theta = pnp.array(prm["theta"], requires_grad=False)
        scale = pnp.array(prm["scale"], requires_grad=False)
    else:
        raise ValueError(mode)
    train_map = mode != "frozen"
    has_theta = enc.n_theta(cfg) > 0
    f_state = enc.state_fn(cfg)
    classes = list(range(n_classes))

    def outputs(w, b, theta, scale, X):
        out = circuit(X, w, theta, scale)
        if binary:
            return out + b
        p = out[..., :n_classes]
        return p / pnp.sum(p, axis=-1, keepdims=True)

    def data_loss(w, b, theta, scale, X, y):
        out = outputs(w, b, theta, scale, X)
        if binary:
            yy = 2.0 * y - 1.0
            p = pnp.clip(0.5 + yy * out / 2, 1e-6, 1.0)
            return -pnp.mean(pnp.log(p))
        return -pnp.mean(pnp.log(pnp.clip(out[pnp.arange(len(y)), y], 1e-9, 1.0)))

    def loss(w, b, theta, scale, X, y):
        L = data_loss(w, b, theta, scale, X, y)
        if mode == "joint" and lam > 0:
            present = [c for c in classes if (y == c).sum() >= 2]
            if len(present) >= 2:
                prm = {"theta": theta, "scale": scale}
                L = (1 - lam) * L + lam * objective([f_state(prm, X[y == c]) for c in present], "normalized")
        return L

    def scores(w, b, theta, scale, X):
        args = [pnp.array(v, requires_grad=False) for v in (w, theta, scale)]
        out = []
        for i in range(0, len(X), 8192):
            o = circuit(pnp.array(X[i:i + 8192], requires_grad=False), args[0], args[1], args[2])
            o = onp.asarray(o)
            if binary:
                out.append(o + float(b))
            else:
                p = o[..., :n_classes]
                out.append(p / p.sum(axis=-1, keepdims=True))
        return onp.concatenate(out)

    def predict(sc):
        return (sc >= 0).astype(int) if binary else sc.argmax(axis=1)

    opt = qml.AdamOptimizer(s["vqc_lr"])
    n_steps = steps or s["vqc_steps"]
    best, best_state = -1.0, None
    for step in range(1, n_steps + 1):
        i = rng.choice(len(A_tr), min(s["vqc_batch"], len(A_tr)), replace=False)
        Xb, yb = pnp.array(A_tr[i], requires_grad=False), onp.asarray(y_tr[i])
        trainable = [w] + ([b] if binary else []) + ([theta] if train_map and has_theta else []) + \
                    ([scale] if train_map else [])

        def fn(*args):
            it = iter(args)
            w_ = next(it)
            b_ = next(it) if binary else b
            t_ = next(it) if train_map and has_theta else theta
            s_ = next(it) if train_map else scale
            return loss(w_, b_, t_, s_, Xb, yb)

        new = opt.step(fn, *trainable)
        new = new if isinstance(new, (list, tuple)) else [new]
        it = iter(new)
        w = next(it)
        if binary:
            b = next(it)
        if train_map and has_theta:
            theta = next(it)
        if train_map:
            scale = next(it)
        if step % s["eval_every"] == 0 or step == n_steps:
            f1 = f1_score(y_va, predict(scores(w, b, theta, scale, A_va)), average="macro")
            if f1 > best:
                best, best_state = f1, tuple(onp.array(v) for v in (w, b, theta, scale))
    w_, b_, t_, s_ = best_state
    n_par = int(onp.prod(shape)) + (1 if binary else 0)
    fn = lambda X: scores(w_, b_, t_, s_, X)
    fn.params = {"w": w_, "b": b_, "theta": t_, "scale": s_}
    return fn, best, n_par


# ----------------------------------------------------------------------------------- fidelity / QSVM
def reference_states(cfg, prm, A_tr, y_tr, n_classes, n_ref, seed):
    """Up to n_ref stored training states per class (drawn with the seed)."""
    rng = onp.random.default_rng(seed)
    refs = []
    for c in range(n_classes):
        idx = onp.flatnonzero(y_tr == c)
        refs.append(enc.states(cfg, prm, A_tr[rng.choice(idx, min(n_ref, len(idx)), replace=False)]))
    return refs


def fidelity_scores(cfg, prm, refs, A):
    """(N, K) mean fidelity to each class's stored states. Binary decision = column 1 - column 0."""
    S = enc.states(cfg, prm, A)
    M = onp.stack([onp.asarray(enc.gram(S, R)).mean(1) for R in refs], axis=1)
    return M[:, 1] - M[:, 0] if M.shape[1] == 2 else M


def qsvm(cfg, prm, A_tr, y_tr, A_va, y_va, grid, seed):
    """SVM on the precomputed fidelity kernel; C chosen on validation macro-F1. Returns (score fn, C)."""
    S_tr = enc.states(cfg, prm, A_tr)
    K_tr = onp.asarray(enc.gram(S_tr, S_tr))
    K_va = onp.asarray(enc.gram(enc.states(cfg, prm, A_va), S_tr))
    binary = len(set(int(c) for c in y_tr)) == 2
    best = (-1.0, None, None)
    for C in grid:
        m = SVC(kernel="precomputed", C=C, decision_function_shape="ovr", random_state=seed).fit(K_tr, y_tr)
        f1 = f1_score(y_va, m.predict(K_va), average="macro")
        if f1 > best[0]:
            best = (f1, m, C)
    m = best[1]

    def score(A):
        K = onp.asarray(enc.gram(enc.states(cfg, prm, A), S_tr))
        return m.decision_function(K)

    score.binary = binary
    return score, best[2]
