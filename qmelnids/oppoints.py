"""
Operating-point arithmetic for the low-false-alarm evaluation (PROTOCOL v1.6, E15). Pure functions, tested in
tests/test_e15.py against brute force and scikit-learn.

Scores: higher = more attack-like (the convention of every readout; binary decision = score >= 0).
Weights: integer bootstrap multiplicities (all ones for the point estimate), so one sorted order per model can be
reused for every bootstrap replicate.

conservative_threshold   threshold t from BENIGN calibration scores only: the smallest calibration value such that
                         the (weighted) number of calibration scores strictly above t is at most floor(f * n_cal).
                         A row is an alarm if its score is strictly greater than t (ties at t are not alarms).
pauc_mcclish             standardised partial ROC-AUC over FPR in [0, max_fpr] (McClish 1989), identical to
                         sklearn.metrics.roc_auc_score(..., max_fpr=...) including sample weights and ties.
"""
from __future__ import annotations

import math

import numpy as np


class SortedScores:
    """Scores sorted ascending once, with the start of every run of equal values."""

    def __init__(self, x):
        x = np.asarray(x, float)
        self.order = np.argsort(x, kind="mergesort")
        self.v = x[self.order]
        self.starts = np.r_[0, np.flatnonzero(np.diff(self.v) != 0) + 1]

    def threshold(self, f, w=None):
        """Conservative threshold for target FPR f (weights in the ORIGINAL order, or None)."""
        return self.thresholds([f], w)[0]

    def thresholds(self, fs, w=None):
        """Thresholds for several targets from one pass over the sorted scores."""
        ws = np.ones(len(self.v)) if w is None else np.asarray(w, float)[self.order]
        n = ws.sum()
        gw = np.add.reduceat(ws, self.starts)                    # weight of each distinct value (ascending)
        above = n - np.cumsum(gw)                                # weight strictly above each distinct value
        out = []
        for f in fs:
            k = math.floor(f * n + 1e-9)
            g = int(np.argmax(above <= k))                       # lowest value whose 'above' weight is <= k
            out.append(float(self.v[self.starts[g]]))
        return out


def rate_above(x, t, w=None):
    """(weighted) share of scores strictly above t, and the weighted count."""
    x = np.asarray(x, float)
    hit = x > t
    if w is None:
        return float(hit.mean()), float(hit.sum())
    w = np.asarray(w, float)
    c = float((w * hit).sum())
    return c / float(w.sum()), c


def ties_at(x, t):
    return int((np.asarray(x, float) == t).sum())


class ROCData:
    """Attack (positive) and benign (negative) scores merged and sorted DESCENDING once."""

    def __init__(self, pos, neg):
        s = np.r_[np.asarray(pos, float), np.asarray(neg, float)]
        self.y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        self.order = np.argsort(-s, kind="mergesort")
        self.s = s[self.order]
        self.ys = self.y[self.order]
        # last index of every run of equal scores (sklearn's distinct thresholds)
        self.ends = np.r_[np.flatnonzero(np.diff(self.s) != 0), len(self.s) - 1]

    def pauc(self, max_fpr=0.01, w_pos=None, w_neg=None):
        if w_pos is None and w_neg is None:
            w = np.ones(len(self.s))
        else:
            n_pos = int(self.y.sum())
            w_full = np.r_[np.ones(n_pos) if w_pos is None else np.asarray(w_pos, float),
                           np.ones(len(self.y) - n_pos) if w_neg is None else np.asarray(w_neg, float)]
            w = w_full[self.order]
        tps = np.cumsum(w * self.ys)[self.ends]
        fps = np.cumsum(w * (1 - self.ys))[self.ends]
        tpr = np.r_[0.0, tps / tps[-1]]
        fpr = np.r_[0.0, fps / fps[-1]]
        trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        if max_fpr >= 1:                                         # full AUC (as scikit-learn: no standardisation)
            return float(trap(tpr, fpr))
        stop = np.searchsorted(fpr, max_fpr, "right")
        x_interp = [fpr[stop - 1], fpr[stop]]
        y_interp = [tpr[stop - 1], tpr[stop]]
        tpr_p = np.append(tpr[:stop], np.interp(max_fpr, x_interp, y_interp))
        fpr_p = np.append(fpr[:stop], max_fpr)
        area = float(trap(tpr_p, fpr_p))
        min_area = 0.5 * max_fpr ** 2
        return 0.5 * (1 + (area - min_area) / (max_fpr - min_area))

    def auc(self, w_pos=None, w_neg=None):
        return self.pauc(1.0, w_pos, w_neg)


def precision_at_prevalence(tpr, fpr, prevalence):
    """Bayes' rule: precision = TPR*pi / (TPR*pi + FPR*(1-pi)) (a prevalence sensitivity calculation)."""
    d = tpr * prevalence + fpr * (1 - prevalence)
    return float(tpr * prevalence / d) if d > 0 else float("nan")
