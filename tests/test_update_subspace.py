"""CPU tests for analysis/update_subspace.py helpers."""

import numpy as np
import pytest

pytest.importorskip("torch")
from analysis.update_subspace import explained, group_test, overlap, shared_basis, top_basis  # noqa: E402


def test_overlap_identical_random_and_partial():
    rng = np.random.default_rng(0)
    d, k = 400, 8
    U = np.linalg.qr(rng.normal(size=(d, k)))[0]
    V = np.linalg.qr(rng.normal(size=(d, k)))[0]
    assert overlap(U, U) == pytest.approx(1.0)
    assert overlap(U, V) < 5 * k / d  # chance level ~ k/d
    W = np.linalg.qr(np.concatenate([U[:, :4], V[:, :4]], 1))[0]
    assert overlap(U, W) == pytest.approx(0.5, abs=0.05)


def test_top_basis_and_shared_recover_planted_subspace():
    rng = np.random.default_rng(1)
    d, n, k = 300, 500, 5
    S = np.linalg.qr(rng.normal(size=(d, k)))[0]
    runs = [rng.normal(size=(n, k)) @ S.T * 5 + rng.normal(size=(n, d)) * 0.3 + rng.normal(size=d) for _ in range(4)]
    bases = [top_basis(D, k)[0] for D in runs]
    assert all(overlap(b, S) > 0.95 for b in bases)
    shared = shared_basis(bases[1:], k)  # leave run 0 out
    assert overlap(shared, S) > 0.95 and explained(runs[0], shared) > 0.8
    assert explained(runs[0], np.linalg.qr(rng.normal(size=(d, k)))[0]) < 0.2


def test_group_test_detects_structure():
    M = np.array([[1, .9, .2, .2], [.9, 1, .2, .2], [.2, .2, 1, .9], [.2, .2, .9, 1]])
    g = group_test(M, ["a", "a", "b", "b"])
    assert g["within"] == pytest.approx(0.9) and g["between"] == pytest.approx(0.2) and g["p_perm"] <= 1 / 3
