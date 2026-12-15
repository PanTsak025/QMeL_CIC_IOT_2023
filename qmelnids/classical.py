"""
Classical comparators (PROTOCOL 5.5). Same training rows and the same n inputs as the quantum models (the
angle-scaled features), hyper-parameters chosen on validation macro-F1 only.

    RBF-mean     counterpart of the fidelity classifier: mean RBF similarity to each class's training rows
    RBF-SVM      counterpart of the QSVM
    MLP-matched  counterpart of the VQC: one tanh hidden layer sized to the end-to-end quantum model's parameter count
    LogReg, RF   standard references on the same inputs
    RF-all       random forest on ALL eligible features of the task (practical performance reference)

Every comparator returns scores in the same convention as the quantum readouts:
binary -> one decision value (attack if >= 0); K classes -> (N, K) scores, predicted class = argmax.
"""
from __future__ import annotations

import numpy as onp
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from . import encoding as enc


def matched_hidden(n_in: int, n_out: int, P: int) -> int:
    """Hidden units h so that an MLP n_in -> h -> n_out has about P parameters: P = h (n_in + 1) + n_out (h + 1)."""
    return max(1, round((P - n_out) / (n_in + 1 + n_out)))


def quantum_param_count(q: int, n_classes: int, layers: int = 2, var_layers: int = 2) -> int:
    """Parameters of the end-to-end quantum model (A12): encoding + readout (+ bias for binary)."""
    return enc.n_map_params(enc.MapConfig(q, layers)) + 3 * var_layers * q + (1 if n_classes == 2 else 0)


def _select(models, Xtr, ytr, Xva, yva):
    fitted = [m.fit(Xtr, ytr) for m in models]
    f1 = [f1_score(yva, m.predict(Xva), average="macro") for m in fitted]
    return fitted[int(onp.argmax(f1))]


def _proba_scores(m, binary):
    if binary:
        return lambda X: m.predict_proba(X)[:, 1] - 0.5
    return lambda X: m.predict_proba(X)


class RBFMean:
    """f(x) = mean_i exp(-gamma ||x - a_i||^2) per class (scikit-learn style)."""

    def __init__(self, gamma: float):
        self.gamma = gamma

    def fit(self, X, y):
        self.classes_ = onp.unique(y)
        self.refs_ = [X[y == c] for c in self.classes_]
        return self

    def scores(self, X):
        return onp.stack([rbf_kernel(X, R, gamma=self.gamma).mean(1) for R in self.refs_], axis=1)

    def predict(self, X):
        return self.classes_[self.scores(X).argmax(1)]


def fit_classical(names, A_tr, y_tr, A_va, y_va, X_tr_all, X_va_all, n_classes, q, seed, s):
    """Returns {name: score function}. X_*_all are the raw cleaned features (all eligible columns) for RF-all."""
    binary = n_classes == 2
    out = {}
    if "LogReg" in names:
        m = _select([LogisticRegression(C=c, max_iter=5000) for c in (0.1, 1, 10)], A_tr, y_tr, A_va, y_va)
        out["LogReg"] = _proba_scores(m, binary)
    if "RF" in names:
        m = _select([RandomForestClassifier(200, max_depth=d, random_state=seed, n_jobs=1) for d in (5, 10, None)],
                    A_tr, y_tr, A_va, y_va)
        out["RF"] = _proba_scores(m, binary)
    if "RBF-SVM" in names:
        m = _select([SVC(C=c, gamma="scale", probability=False, decision_function_shape="ovr")
                     for c in (0.1, 1, 10, 100)], A_tr, y_tr, A_va, y_va)
        out["RBF-SVM"] = (lambda X, m=m: m.decision_function(X))
    if "MLP-matched" in names:
        h = matched_hidden(q, 1 if binary else n_classes, quantum_param_count(q, n_classes, s["layers"], s["var_layers"]))
        m = _select([MLPClassifier((h,), activation="tanh", solver="lbfgs", alpha=a, max_iter=5000, random_state=seed)
                     for a in (1e-4, 1e-3, 1e-2)], A_tr, y_tr, A_va, y_va)
        out["MLP-matched"] = _proba_scores(m, binary)
    if "RBF-mean" in names:
        m = _select([RBFMean(g) for g in s["rbf_gammas"]], A_tr, y_tr, A_va, y_va)
        out["RBF-mean"] = (lambda X, m=m: (lambda S: S[:, 1] - S[:, 0] if binary else S)(m.scores(X)))
    if "RF-all" in names:
        m = _select([RandomForestClassifier(200, max_depth=d, random_state=seed, n_jobs=1) for d in (5, 10, None)],
                    X_tr_all, y_tr, X_va_all, y_va)
        f = _proba_scores(m, binary)
        out["RF-all"] = f
        out["RF-all"].uses_all_features = True
    return out
