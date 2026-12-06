"""Synthetic checks: the leave-one-seed-out test finds a planted reward signature and not a seed-only one."""

import numpy as np

from analysis.reward_signature import loso_accuracy


def _runs(reward_effect: float, seed_effect: float, n_seeds=4, n=300, d=20, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    reward_dir = rng.normal(size=d)
    feats, labels, seeds = {}, {}, {}
    for s in range(n_seeds):
        seed_dir = rng.normal(size=d)
        for lab in (1, -1):
            run_dir = rng.normal(size=d) * seed_effect  # run-specific (seed) difference, random per run
            feats[f"{lab}_{s}"] = rng.normal(size=(n, d)) + lab * reward_effect * reward_dir + run_dir + seed_dir
            labels[f"{lab}_{s}"], seeds[f"{lab}_{s}"] = lab, s
    return feats, labels, seeds


def test_detects_consistent_reward_signature():
    r = loso_accuracy(*_runs(reward_effect=0.5, seed_effect=0.3), alpha=1.0)
    assert r["mean_state_acc"] > 0.8 and r["runs_correct"] == r["n_runs"]


def test_no_transfer_when_differences_are_seed_specific():
    r = loso_accuracy(*_runs(reward_effect=0.0, seed_effect=1.0), alpha=1.0)
    assert 0.2 < r["mean_state_acc"] < 0.8  # no consistent signature: near chance on held-out seeds
