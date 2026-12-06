"""Validate packed reachability, exact bounds and the Q update."""

from dataclasses import replace
from functools import lru_cache
from random import Random

import gymnasium as gym
import pytest

from inspect_room import ENV_ID
from reward_shaping.compact import Packed, profile_layers
from reward_shaping.exact_seed_zero import ExactSearch, shortest_success
from reward_shaping.model import Action, MiniGridRoom, Model, State
from reward_shaping.q_learning import episode
from reward_shaping.rewards import Condition, Rewards


@pytest.fixture
def bound_room():
    with gym.make(ENV_ID, max_episode_steps=49) as env:
        env.reset(seed=0)
        yield MiniGridRoom(env)


def test_packed_counts_and_roundtrip(bound_room):
    model = Model(bound_room.metadata)
    packed = Packed(model)
    initial = bound_room.initial
    assert packed.unpack(packed.pack(initial.physical)) == initial.physical
    rows, status = profile_layers(packed, initial, 7, 30, 512)
    assert status == "requested depth completed"
    assert (rows[-1]["physical"], rows[-1]["augmented"], rows[-1]["terminal"]) == (216, 313, 2)


@pytest.mark.parametrize("condition", [Condition.DISTANCE, Condition.SEMANTIC, Condition.SEMANTIC_STRONG])
@pytest.mark.parametrize("gamma", [1.0, 0.95])
def test_search_matches_exhaustive_short_validation_horizon(bound_room, condition, gamma):
    model = Model(replace(bound_room.metadata, external_cap=8))
    initial = bound_room.initial
    rewards = Rewards(model, initial)
    shortest, _, _ = shortest_success(model, initial)

    def q_value(state, action):
        transition = model.step(state, action)
        immediate = rewards.evaluate(state, transition, condition).total
        if transition.terminated or transition.truncated:
            return immediate
        return immediate + gamma * value(transition.state)

    @lru_cache(maxsize=None)
    def value(state):
        return max(q_value(state, action) for action in Action)

    _, result = ExactSearch(model, rewards, gamma, 30, 512).solve(initial, condition, shortest)
    assert result["exact"]
    assert result["value"] == pytest.approx(value(initial))
    assert result["optimal_initial_actions"] == [
        action.name for action in Action if q_value(initial, action) == pytest.approx(value(initial))
    ]


def test_strong_semantic_optimum_replays_in_minigrid(bound_room):
    model = Model(bound_room.metadata)
    state = bound_room.initial
    rewards = Rewards(model, state)
    shortest, _, _ = shortest_success(model, state)
    path, optimum = ExactSearch(model, rewards, 1.0, 30, 512).solve(
        state, Condition.SEMANTIC_STRONG, shortest
    )
    assert optimum["exact"] and len(path) == 14
    for action in path:
        transition = model.step(state, action)
        _, sparse, success, truncated, _ = bound_room.env.step(action)
        faced = bound_room.front_object()
        state = bound_room.capture(state.faced | (0 if faced is None else 1 << faced))
        assert state == transition.state
        assert (sparse, success, truncated) == (transition.sparse, transition.success, transition.truncated)
    assert success


def test_q_learning_bootstrap_zero_at_success_and_cap(bound_room):
    model = Model(bound_room.metadata)
    target_approach = replace(bound_room.initial.physical, cell=37, direction=2)
    state = State(target_approach, 1 << 3, 48)
    rewards = Rewards(model, bound_room.initial)
    transition = model.step(state, Action.PICKUP)
    row = [0.0, 0.0, 0.0, 1.0, 0.0]
    table = {state: row, transition.state: [100.0] * 5}
    result = episode(model, rewards, state, Condition.SPARSE, 0.95, table,
                     Random(0), rate=1.0)
    assert result["success"] == 1
    assert row[Action.PICKUP] == pytest.approx(0.1)
