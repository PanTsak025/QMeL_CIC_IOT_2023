"""E17 (analysis/ft_qsvm.py): the pre-declared comparisons, the statistics, and the fidelity-invariance fact."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis"))
import ft_qsvm as F  # noqa: E402
from qmelnids import encoding as enc  # noqa: E402


def test_new_arms_read_the_fine_tuned_encodings():
    assert F.NEW_QSVM == {"A17": "finetuned:hs", "A18": "finetuned:normalized"}
    assert F.NEW_FID == {"A19": "finetuned:hs", "A20": "finetuned:normalized"}
    assert all(a in F.LABEL and b in F.LABEL for c in F.FAMILIES.values() for _, a, b in c)


def test_holm_known_values():
    assert np.allclose(F.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert np.isnan(F.holm([0.01, np.nan])[1])


def test_compare_signs_counts_and_separation():
    rows = []
    for t in range(6):
        for s in range(3):
            k = 2 if t < 5 else 9
            rows += [{"task": f"t{t}", "seed": s, "model": m, "macro_f1": f, "n_classes": k}
                     for m, f in (("A18", 0.8 + 0.01 * t), ("A8", 0.7), ("A17", 0.6), ("A5", 0.65))]
    C = F.compare(pd.DataFrame(rows))
    q1 = C[(C.id == "Q1") & (C.tasks == "binary")].iloc[0]
    q2 = C[(C.id == "Q2") & (C.tasks == "binary")].iloc[0]
    assert q1.tasks_better == "5/5" and q1.pairs_better == "15/15" and q1.mean_diff == pytest.approx(0.12)
    assert q2.tasks_better == "0/5" and q2.mean_diff == pytest.approx(-0.05)
    assert q1.p_task == pytest.approx(2 / 2 ** 5)
    assert C[(C.id == "Q1") & (C.tasks == "multiclass")].iloc[0].tasks_better == "1/1"


def test_a_common_unitary_after_the_encoding_cannot_change_the_kernel():
    """Why the QSVM reads only the fine-tuned ENCODING: a readout circuit W cancels, |<x|W'W|z>|^2 = |<x|z>|^2."""
    rng = np.random.default_rng(0)
    cfg = enc.MapConfig(4, 2)
    prm = enc.angle_params(cfg)
    S = np.asarray(enc.states(cfg, prm, rng.uniform(0, np.pi, (12, 4))))
    W, _ = np.linalg.qr(rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16)))
    assert np.allclose(np.asarray(enc.gram(S, S)), np.asarray(enc.gram(S @ W.T, S @ W.T)), atol=1e-12)


@pytest.mark.parametrize("corrected", [True, False])
def test_budget_run_never_mixes_uncorrected_pooled_sampling(tmp_path, corrected):
    import json
    st = {"val_order": "family_interleave", "train_stratify": True} if corrected else {}
    json.dump({"config": {"settings": st}}, open(tmp_path / "settings.json", "w"))
    pd.DataFrame([{"task": t, "seed": 0, "model": "A12x900", "macro_f1": .5, "val_macro_f1": .5}
                  for t in ("single", "pooled")]).to_csv(tmp_path / "metrics.csv", index=False)
    D = pd.DataFrame([{"task": t, "seed": 0, "model": "A11", "macro_f1": .6, "val_macro_f1": .6, "n_classes": 2}
                      for t in ("single", "pooled")])
    s = {"val_order": "family_interleave", "train_stratify": True}
    got = F.add_budget(D, str(tmp_path), ["single"], ["pooled"], s)
    assert set(got[got.model == "A12x900"].task) == ({"single", "pooled"} if corrected else {"single"})
