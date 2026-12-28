"""
Tests of the E15 operating-point arithmetic (PROTOCOL v1.6):
    * the conservative threshold against brute force, with ties and bootstrap weights
    * thresholds depend on benign calibration scores only (never on attack labels)
    * the weighted standardised partial AUC against scikit-learn (ties, weights, max_fpr)
    * paired bootstrap: identical models give identical results in every replicate
    * score orientation: higher = attack (decision score >= 0)
"""
import math
import os
import sys

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from qmelnids.oppoints import ROCData, SortedScores, precision_at_prevalence, rate_above  # noqa: E402


def brute_threshold(cal, f):
    k = math.floor(f * len(cal) + 1e-9)
    for t in np.sort(np.unique(cal)):                    # smallest value with at most k scores strictly above
        if (cal > t).sum() <= k:
            return t


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("f", [0.001, 0.005, 0.01, 0.05])
def test_threshold_matches_brute_force_with_ties(seed, f):
    rng = np.random.default_rng(seed)
    cal = np.round(rng.normal(size=3000), 1 if seed % 2 else 4)          # many ties for odd seeds (RF-like)
    t = SortedScores(cal).threshold(f)
    assert t == brute_threshold(cal, f)
    assert (cal > t).sum() <= math.floor(f * len(cal) + 1e-9)


@pytest.mark.parametrize("seed", range(10))
def test_weighted_threshold_equals_expanded_sample(seed):
    rng = np.random.default_rng(seed)
    cal = np.round(rng.normal(size=500), 2)
    idx = rng.integers(0, 500, 500)                          # a bootstrap resample
    w = np.bincount(idx, minlength=500)
    assert SortedScores(cal).threshold(0.01, w) == brute_threshold(cal[idx], 0.01)


def test_threshold_ignores_attack_scores():
    rng = np.random.default_rng(1)
    cal = rng.normal(size=2000)
    t1 = SortedScores(cal).threshold(0.01)
    # attack scores never enter the function; recomputing with different attacks cannot change it
    att_a, att_b = rng.normal(2, 1, 300), rng.normal(-5, 1, 300)
    assert t1 == SortedScores(cal).threshold(0.01)
    assert rate_above(att_a, t1)[0] != rate_above(att_b, t1)[0]


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("max_fpr", [0.001, 0.01, 0.1])
def test_pauc_matches_sklearn(seed, max_fpr):
    rng = np.random.default_rng(seed)
    pos = np.round(rng.normal(1.5, 1, 400), 1 if seed % 2 else 6)
    neg = np.round(rng.normal(0, 1, 3000), 1 if seed % 2 else 6)
    y = np.r_[np.ones(400), np.zeros(3000)]
    s = np.r_[pos, neg]
    R = ROCData(pos, neg)
    assert R.pauc(max_fpr) == pytest.approx(roc_auc_score(y, s, max_fpr=max_fpr), abs=1e-12)
    wp = np.bincount(rng.integers(0, 400, 400), minlength=400)
    wn = np.bincount(rng.integers(0, 3000, 3000), minlength=3000)
    assert R.pauc(max_fpr, wp, wn) == pytest.approx(
        roc_auc_score(y, s, max_fpr=max_fpr, sample_weight=np.r_[wp, wn]), abs=1e-12)
    assert R.auc() == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_identical_models_give_identical_bootstrap_differences():
    rng = np.random.default_rng(0)
    cal, ev, att = rng.normal(size=2000), rng.normal(size=2000), rng.normal(1, 1, 300)
    Sa, Sb = SortedScores(cal), SortedScores(cal.copy())
    for _ in range(50):
        wc = np.bincount(rng.integers(0, 2000, 2000), minlength=2000)
        wa = np.bincount(rng.integers(0, 300, 300), minlength=300)
        ta, tb = Sa.threshold(0.01, wc), Sb.threshold(0.01, wc)
        assert rate_above(att, ta, wa) == rate_above(att, tb, wa)


def test_orientation_and_precision():
    # decision scores: attack if score >= 0 -> higher = more attack-like; the threshold rule uses "> t"
    cal = np.linspace(-3, -1, 1000)
    t = SortedScores(cal).threshold(0.01)
    assert rate_above(np.array([0.5, 1.0]), t)[0] == 1.0 and rate_above(np.array([-5.0]), t)[0] == 0.0
    assert precision_at_prevalence(0.95, 0.01, 0.05) == pytest.approx(0.95 * 0.05 / (0.95 * 0.05 + 0.01 * 0.95))
