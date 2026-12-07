"""CPU tests for the partial-view probe states (analysis/probe_data_partial.py) and the 1.5B generalizations."""

import collections
import random

import pytest

from analysis import perturb, probe_data
from analysis import probe_data_partial as P
from analysis.config import AnalysisConfig
from runner.config import ConfigError, from_dict


@pytest.fixture(scope="module")
def states():
    return P.build(range(0, 15))


def test_states_are_deterministic(states):
    assert P.build(range(0, 15)) == states


def test_replay_reproduces_prompt_and_labels(states):
    for s in states[::5]:
        steps = P.play(s["seed"], actions=s["actions"])
        assert [list(x["pose"]) for x in steps] == s["path"]
        assert P.render(s["mission"], steps, s["t"], 16, "neutral") == s["messages"]
        user = s["messages"][1]["content"]
        assert user.startswith(f"Mission: {s['mission']}\n\n")
        assert f"Current step {s['t']} observation:\n" in user
        assert ("Previous steps: none" in user) == (s["t"] == 0)
        assert f"You are facing: {s['facing']}" in user


def test_labels_match_true_state(states):
    for s in states:
        env = P.new_env()
        env.reset(s["seed"])
        x, y, d = s["agent"]
        probe_data._set(env, x, y, d)
        assert env.ready_distance() == s["dist"]
        assert (s["target_visible"] == "yes") == P.target_in_view(env)
        assert (s["target_memory"] is None) == (s["target_visible"] == "yes")
        if s["target_side"] is not None:
            assert s["target_visible"] == "no"
        env.close()


def test_out_of_view_states_are_oversampled(states):
    c = collections.Counter(s["target_visible"] for s in states)
    assert c["no"] >= 0.3 * len(states)
    assert len({s["t"] for s in states}) > 15  # many history lengths


def test_with_all_labels_dispatches_on_view(states):
    st, concepts = probe_data.with_all_labels([dict(s) for s in states])
    assert set(concepts) == set(P.CONCEPTS) and "target_side" in concepts
    for s in st:
        assert all(c in s for c in concepts)


def test_partial_perturbations(states):
    s = next(x for x in states if x["t"] > 3)
    orig = perturb.perturbed_state_partial(s, "original", random.Random(0))
    assert orig["messages"] == s["messages"]
    drop = perturb.perturbed_state_partial(s, "drop_history", random.Random(0))
    assert "Previous steps: none" in drop["messages"][1]["content"]
    assert drop["messages"][1]["content"].endswith(s["messages"][1]["content"].split("observation:\n")[-1])
    swap = perturb.perturbed_state_partial(s, "swap_mission", random.Random(0))
    if swap is not None:
        assert swap["messages"][1]["content"].split("\n")[0] != s["messages"][1]["content"].split("\n")[0]


def test_config_accepts_one_reward_and_partial_view():
    cfg = from_dict(AnalysisConfig, {"mode": "probe", "view": "partial", "answer_example": "neutral",
                                     "train_runs": {"distance": "results/x"}}, "t")
    cfg.validate("t")
    with pytest.raises(ConfigError):
        from_dict(AnalysisConfig, {"mode": "probe", "train_runs": {"full_distance": "x"}}, "t").validate("t")
    with pytest.raises(ConfigError):
        from_dict(AnalysisConfig, {"mode": "probe", "train_runs": {}}, "t").validate("t")
