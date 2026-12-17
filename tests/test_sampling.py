"""
Regression tests for the PROTOCOL v1.6 sampling corrections (E14) and their guarantees:
    * the defaults reproduce the original sampling exactly (E1-E12 untouched)
    * family-stratified training: exact per-family counts, remainder rotation, nested sizes, identical benign rows,
      no oversampling (infeasible allocations fail loudly)
    * validation interleaving: a permutation; single-family classes keep their order; the first 200 rows of a pooled
      class contain every family in equal shares
    * the family mapping of stored labels (ToN types, CIC original labels via the cleaning script's own rule)
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from qmelnids.data import (composition, family_allocation, family_of_label, interleave_order,  # noqa: E402
                           training_rows)


def original_training_rows(yc, n, seed):
    """Verbatim copy of the pre-v1.6 sampler."""
    rng = np.random.default_rng(seed)
    classes = sorted(set(int(c) for c in yc), reverse=True)
    return np.concatenate([rng.permutation(np.flatnonzero(yc == c))[:n] for c in classes])


def pooled(sizes, n_benign=3000, seed=0):
    """Candidates like a pooled task: benign class 0, attack class 1 stored in family blocks (task-builder order)."""
    rng = np.random.default_rng(seed)
    fam = ["normal"] * n_benign
    for f, k in sizes.items():
        fam += [f] * k
    y = np.r_[np.zeros(n_benign, int), np.ones(sum(sizes.values()), int)]
    p = rng.permutation(n_benign)                    # benign rows in arbitrary order; attack rows in family blocks
    return y, np.array(fam, dtype=object), p


TON = {"backdoor": 218, "ddos": 2500, "dos": 2500, "injection": 2500, "mitm": 102, "password": 2500,
       "scanning": 2500, "xss": 2500}
CIC = {f: 2858 for f in ["DDoS", "DoS", "Mirai", "Recon", "Spoofing", "BruteForce", "Web"]}


@pytest.mark.parametrize("seed", range(10))
def test_default_is_unchanged(seed):
    y, fam, _ = pooled(TON)
    a = training_rows(y, 200, seed)
    b = training_rows(y, 200, seed, families=fam, stratify=False)
    assert np.array_equal(a, original_training_rows(y, 200, seed)) and np.array_equal(a, b)


@pytest.mark.parametrize("seed", range(10))
def test_ton_exactly_25_per_type_and_benign_identical(seed):
    y, fam, _ = pooled(TON)
    s = training_rows(y, 200, seed, families=fam, stratify=True)
    o = original_training_rows(y, 200, seed)
    c = composition(fam, y, s)["1"]
    assert c == {f: 25 for f in TON}
    assert np.array_equal(np.sort(s[y[s] == 0]), np.sort(o[y[o] == 0]))     # benign rows untouched
    assert len(s) == len(set(s.tolist())) == 400                             # no duplicates, no oversampling


def test_cic_remainder_rotates_over_seeds():
    y, fam, _ = pooled(CIC)
    seen = []
    for seed in range(7):
        c = composition(fam, y, training_rows(y, 200, seed, families=fam, stratify=True))["1"]
        assert sorted(c.values()) == [28, 28, 28, 29, 29, 29, 29] and sum(c.values()) == 200
        seen.append(tuple(c[f] for f in CIC))
    tot = np.sum(seen, axis=0)                       # over 7 seeds every family gets the extra row equally often
    assert len(set(tot.tolist())) == 1


@pytest.mark.parametrize("seed", range(5))
def test_nested_across_sizes(seed):
    y, fam, _ = pooled({**CIC})
    prev = set()
    for n in (25, 50, 100, 200, 400, 800):
        cur = set(training_rows(y, n, seed, families=fam, stratify=True).tolist())
        assert prev <= cur
        prev = cur


def test_infeasible_allocation_fails_loudly():
    y, fam, _ = pooled(TON)
    with pytest.raises(ValueError, match="infeasible"):
        training_rows(y, 1000, 0, families=fam, stratify=True)               # MITM has 102 < 125 candidates


def test_allocation_formula():
    assert family_allocation(list("abcdefg"), 200, 0) == {"a": 29, "b": 29, "c": 29, "d": 29, "e": 28, "f": 28, "g": 28}
    assert family_allocation(list("abcdefg"), 200, 5) == {"a": 29, "b": 29, "c": 28, "d": 28, "e": 28, "f": 29, "g": 29}


def test_interleave_balances_the_first_rows_and_keeps_single_family_order():
    # validation like a pooled task: benign 500 (one family), attack 63 per type in type blocks
    y = np.r_[np.zeros(500, int), np.ones(63 * 8, int)]
    fam = np.array(["normal"] * 500 + [f for f in TON for _ in range(63)], dtype=object)
    o = interleave_order(y, fam)
    assert sorted(o.tolist()) == list(range(len(y)))                         # a permutation
    yo, fo = y[o], fam[o]
    assert np.array_equal(o[yo == 0], np.flatnonzero(y == 0))                 # single-family class: same order
    first = fo[yo == 1][:200]
    assert {f: int((first == f).sum()) for f in TON} == {f: 25 for f in TON}
    # the ORIGINAL order gives the composition reported by the review: 63/63/63/11 and nothing else
    orig = fam[y == 1][:200]
    assert {f: int((orig == f).sum()) for f in TON if (orig == f).any()} == \
        {"backdoor": 63, "ddos": 63, "dos": 63, "injection": 11}


def test_cic_original_first_200_matches_review():
    fam = np.array([f for f in CIC for _ in range(72)], dtype=object)       # 72 per family (ceil(500/7))
    first = fam[:200]
    assert {f: int((first == f).sum()) for f in CIC if (first == f).any()} == {"DDoS": 72, "DoS": 72, "Mirai": 56}


def test_family_of_label():
    assert family_of_label("mitm") == "mitm" and family_of_label("normal") == "normal"
    for lab, fam in [("BenignTraffic", "Benign"), ("DDoS-ICMP_Flood", "DDoS"), ("DoS-SYN_Flood", "DoS"),
                     ("Mirai-greeth_flood", "Mirai"), ("Recon-PortScan", "Recon"), ("VulnerabilityScan", "Recon"),
                     ("DNS_Spoofing", "Spoofing"), ("DictionaryBruteForce", "BruteForce"), ("SqlInjection", "Web"),
                     ("XSS", "Web"), ("Uploading_Attack", "Web"), ("Backdoor_Malware", "Web")]:
        assert family_of_label(lab) == fam


def _tiny_pooled_task(path):
    """A small pooled task file with the real layout (attack rows stored in family blocks)."""
    import json
    rng = np.random.default_rng(3)
    types = ["backdoor", "ddos", "dos", "injection"]
    def part(n_b, n_per):
        X = np.r_[rng.normal(0, 1, (n_b, 4)), *[rng.normal(i + 1, 1, (n_per, 4)) for i in range(len(types))]]
        y = np.r_[np.zeros(n_b, int), np.ones(n_per * len(types), int)]
        lab = np.array(["normal"] * n_b + [t for t in types for _ in range(n_per)], dtype=object)
        return X, y, lab
    Xc, yc, lc = part(120, 40)
    Xv, yv, lv = part(60, 15)
    Xt, yt, lt = part(60, 15)
    np.savez_compressed(path + ".npz", X_cand=Xc, y_cand=yc, label_cand=lc, X_val=Xv, y_val=yv, label_val=lv,
                        X_test=Xt, y_test=yt, label_test=lt, feature_names=np.array(["f0", "f1", "f2", "f3"]))
    json.dump({"classes": ["normal", "attack"], "mRMR_ranking": ["f0", "f1", "f2", "f3"]}, open(path + ".json", "w"))


def test_validation_order_changes_only_qmel_and_geometry(tmp_path):
    from qmelnids.arms import run_job
    p = str(tmp_path / "AllAttacks_vs_Normal")
    _tiny_pooled_task(p)
    s = {"qmel_steps": 20, "eval_every": 10, "vqc_steps": 20, "eval_rows": 20, "geometry_rows": 20}
    a = run_job(p, 2, 20, 0, ["A2", "A3", "A7"], ["RF", "RBF-SVM", "RBF-mean"], {**s, "val_order": "file"})
    b = run_job(p, 2, 20, 0, ["A2", "A3", "A7"], ["RF", "RBF-SVM", "RBF-mean"], {**s, "val_order": "family_interleave"})
    ra = {r["model"]: r for r in a["rows"]}; rb = {r["model"]: r for r in b["rows"]}
    for m in ("A2", "A3", "RF", "RBF-SVM", "RBF-mean"):          # full-validation models: identical
        assert ra[m]["macro_f1"] == rb[m]["macro_f1"] and ra[m]["val_macro_f1"] == rb[m]["val_macro_f1"], m
    q_orig = a["meta"]["sampling"]["validation_qmel"]["1"]; q_new = b["meta"]["sampling"]["validation_qmel"]["1"]
    assert q_orig == {"backdoor": 15, "ddos": 5} and q_new == {t: 5 for t in ["backdoor", "ddos", "dos", "injection"]}
    assert a["meta"]["sampling"]["train"] == b["meta"]["sampling"]["train"]   # training rows untouched by val order
