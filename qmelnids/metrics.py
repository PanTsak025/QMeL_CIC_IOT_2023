"""
Metrics (PROTOCOL 7).

Binary (scores: attack if >= 0):
    macro_f1, accuracy, recall (detection rate), FPR, ROC-AUC, PR-AUC        on the fixed balanced test set
    DR@1%FPR, DR@0.1%FPR      threshold = 99th / 99.9th percentile of the CALIBRATION benign scores (disjoint from
                              training, validation and test); detection rate on the test attacks; the achieved FPR
                              on the LARGE benign test set
    precision@pi              pi * TPR / (pi * TPR + (1 - pi) * FPR) with the achieved rates, pi = 1% and 5%
Multiclass (scores: (N, K)): macro_f1, accuracy, recall per class.
"""
from __future__ import annotations

import numpy as onp
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             recall_score, roc_auc_score)


def binary_metrics(y, s):
    p = (s >= 0).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {"macro_f1": f1_score(y, p, average="macro"), "accuracy": accuracy_score(y, p),
            "recall": tp / max(tp + fn, 1), "FPR": fp / max(fp + tn, 1),
            "roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s)}


def precision_at(pi, tpr, fpr):
    d = pi * tpr + (1 - pi) * fpr
    return float(pi * tpr / d) if d > 0 else float("nan")


def operating_points(s_calib_benign, s_test_attack, s_large_benign, fprs=(0.01, 0.001), prevalences=(0.01, 0.05)):
    out = {}
    for f in fprs:
        thr = float(onp.quantile(s_calib_benign, 1 - f))
        tpr = float((s_test_attack > thr).mean())
        fpr = float((s_large_benign > thr).mean())
        tag = f"{f * 100:g}%"
        out[f"DR@{tag}FPR"] = tpr
        out[f"achievedFPR@{tag}"] = fpr
        for pi in prevalences:
            out[f"precision@{tag}FPR,prev{pi * 100:g}%"] = precision_at(pi, tpr, fpr)
    return out


def multiclass_metrics(y, S, n_classes):
    p = S.argmax(axis=1)
    rec = recall_score(y, p, labels=list(range(n_classes)), average=None, zero_division=0)
    return {"macro_f1": f1_score(y, p, average="macro"), "accuracy": accuracy_score(y, p),
            **{f"recall_c{c}": float(r) for c, r in enumerate(rec)}}


def confusion(y, S, n_classes):
    return confusion_matrix(y, S.argmax(axis=1), labels=list(range(n_classes)))
