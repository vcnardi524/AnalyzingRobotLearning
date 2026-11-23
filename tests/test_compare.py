"""Synthetic checks for analysis/compare.py statistics."""

import numpy as np
import pytest

from analysis.compare import (Run, cka_from_grams, centered_gram, labelings, rdm_ranks, signature_reliability,
                              similarity_test, spearman_from_ranks, unit_signatures)


def test_signature_reliability_planted_vs_none():
    rng = np.random.default_rng(0)
    effect = rng.normal(size=(50, 20))
    consistent = [effect + rng.normal(size=(50, 20)) * 0.5 for _ in range(5)]
    random_units = [rng.normal(size=(50, 20)) for _ in range(5)]
    r1 = signature_reliability(consistent)
    r0 = signature_reliability(random_units)
    assert r1["reliability"] > 0.7 and r1["p_perm"] <= 0.1
    assert abs(r0["reliability"]) < 0.3 and r0["p_perm"] > 0.05


def test_unit_signatures_and_labelings():
    runs = [Run(f"{rw}{f}", "", {"reward": rw, "family": f}) for f in range(3) for rw in ("d", "s")]
    D = [np.full((2, 2), 1.0 if r.factors["reward"] == "d" else 0.0) for r in runs]
    U = unit_signatures(runs, D, "reward", ("d", "s"), ["family"])
    assert len(U) == 3 and all(np.allclose(u, 1.0) for u in U)
    assert len(list(labelings(runs, "reward"))) == 2 ** 3


def test_similarity_test_detects_grouping():
    runs = [Run(f"{rw}{f}", "", {"reward": rw, "family": f}) for f in range(4) for rw in ("d", "s")]
    sims = {}
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            sims[(i, j)] = 0.9 if runs[i].factors["reward"] == runs[j].factors["reward"] else 0.5
    t = similarity_test(runs, sims, "reward", ("d", "s"), "across_family")
    assert t["diff"] == pytest.approx(0.4) and t["p_perm"] <= 2 / 16


def test_cka_and_rsa_basics():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 10))
    Q, _ = np.linalg.qr(rng.normal(size=(10, 10)))
    assert cka_from_grams(centered_gram(X), centered_gram(X @ Q * 3)) == pytest.approx(1.0, abs=1e-5)
    assert spearman_from_ranks(rdm_ranks(X), rdm_ranks(X @ Q)) == pytest.approx(1.0, abs=1e-5)
    assert spearman_from_ranks(rdm_ranks(X), rdm_ranks(rng.normal(size=(40, 10)))) < 0.3
