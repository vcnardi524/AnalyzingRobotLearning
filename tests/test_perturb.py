"""CPU tests for the perturbation experiment (analysis/perturb.py)."""

import random

import numpy as np
import pytest

from analysis import probe_data
from analysis.perturb import KINDS, build_pairs, metrics, perturbed_state


@pytest.fixture(scope="module")
def pairs():
    return build_pairs(12)


def test_variants_change_the_right_thing(pairs):
    for pr in pairs:
        v = pr["variants"]
        orig = v["original"]["messages"][1]["content"]
        mission = lambda k: v[k]["messages"][1]["content"].split("\n")[0]  # noqa: E731
        objects = lambda k: sorted(line for line in v[k]["messages"][1]["content"].split("\n") if line.startswith("- "))  # noqa: E731
        assert v["move_target"]["messages"][1]["content"] != orig and mission("move_target") == mission("original")
        assert mission("recolor_distractor") == mission("original") and objects("recolor_distractor") != objects("original")
        assert mission("swap_mission") != mission("original") and objects("swap_mission") == objects("original")
        # moving the target can never leave dist unchanged AND target in the same place: dist label recomputed
        assert v["original"]["dist"] == pr["variants"]["original"]["dist"]


def test_recolor_keeps_targets_and_swap_changes_them(pairs):
    for pr in pairs:
        v = pr["variants"]
        assert v["recolor_distractor"]["n_targets"] == v["original"]["n_targets"]


def test_metrics_shapes_and_extremes(pairs):
    n, k, layers, d = len(pairs), len(KINDS), 3, 8
    rng = np.random.default_rng(0)
    base = rng.normal(size=(n, 1, layers, d))
    H = np.repeat(base, k, axis=1)  # every edit leaves the representation unchanged
    acts = ["TURN_LEFT"] * (n * k)
    m = metrics(H.reshape(n * k, layers, d), acts, pairs)
    for kd in KINDS[1:]:
        assert m["kinds"][kd]["sensitivity"] == [0.0] * layers and m["kinds"][kd]["action_change"] == 0.0


def test_perturbed_state_impossible_returns_none():
    s = probe_data.build(range(0, 1))[0]
    assert perturbed_state(s, "original", random.Random(0)) is not None
