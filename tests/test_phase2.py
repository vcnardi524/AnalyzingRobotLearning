"""Reward checks and differential validation against the installed MiniGrid."""

from collections import deque
from dataclasses import replace
import random

import gymnasium as gym
import pytest
from minigrid.core.constants import DIR_TO_VEC

from inspect_room import ENV_ID
from reward_shaping.model import Action as A, CARRIED, MiniGridRoom, Model
from reward_shaping.rewards import Condition as C, Rewards, match_level

PATH = (A.MOVE_FORWARD, A.MOVE_FORWARD, A.TURN_LEFT, A.MOVE_FORWARD,
        A.TURN_RIGHT, A.MOVE_FORWARD, A.PICKUP)


@pytest.fixture
def room():
    with gym.make(ENV_ID, max_episode_steps=49) as env:
        env.reset(seed=0)
        binding = MiniGridRoom(env)
        model = Model(binding.metadata)
        yield binding, model, Rewards(model, binding.initial)


def trajectory(model, initial, actions):
    state = initial
    for action in actions:
        result = model.step(state, action)
        yield state, result
        state = result.state


def test_distance_and_unchanged_steps(room):
    binding, model, rewards = room
    initial = binding.initial
    assert rewards.distance(initial.physical) == rewards.d0 == 6
    for distance, (_, result) in zip(range(5, -1, -1),
                                     trajectory(model, initial, PATH[:-1]), strict=True):
        assert rewards.distance(result.state.physical) == distance

    toward = model.step(initial, A.MOVE_FORWARD)
    assert rewards.evaluate(initial, toward, C.DISTANCE).shaping == pytest.approx(0.5 / 6)
    away = model.step(initial, A.TURN_RIGHT)
    assert rewards.distance(away.state.physical) == 7
    assert rewards.evaluate(initial, away, C.DISTANCE).shaping == pytest.approx(-0.5 / 6)
    blocked = model.step(initial, A.TURN_LEFT).state
    for action in (A.MOVE_FORWARD, A.DROP):
        result = model.step(blocked, action)
        assert result.state.physical == blocked.physical
        assert rewards.evaluate(blocked, result, C.DISTANCE).shaping == 0


def test_unreachable_and_carried_target(room):
    binding, _, rewards = room
    physical = binding.initial.physical
    # Green key at (1,5): occupy its only two adjacent floor cells.
    blocked = replace(physical, positions=(37, 29, 30, 36, 40))
    assert rewards.distance(blocked) is None
    assert rewards.potential(blocked) == 0
    carried = replace(physical, positions=physical.positions[:3] + (CARRIED,) + physical.positions[4:])
    assert rewards.distance(carried) is None
    assert rewards.potential(carried) == 0


@pytest.mark.parametrize("delay", [0, 2, 12, 42])
def test_success_returns_and_telescope(room, delay):
    binding, model, rewards = room
    steps = list(trajectory(model, binding.initial, (A.TURN_LEFT, A.TURN_RIGHT) * (delay // 2) + PATH))
    finish = steps[-1][1]
    assert finish.success
    assert finish.internal_truncated == finish.external_truncated == (delay == 42)
    for condition, bonus in ((C.SPARSE, 0), (C.DISTANCE, 0.5), (C.DISTANCE_STRONG, 2.0)):
        returns = [rewards.evaluate(state, result, condition) for state, result in steps]
        assert sum(reward.shaping for reward in returns) == pytest.approx(bonus)
        assert sum(reward.total for reward in returns) == pytest.approx(
            0.8714285714 - 0.9 * delay / 49 + bonus
        )


def test_distance_telescope_on_distinct_successful_routes(room):
    binding, model, rewards = room
    alternate = (A.MOVE_FORWARD, A.TURN_LEFT, A.MOVE_FORWARD, A.TURN_RIGHT,
                 A.MOVE_FORWARD, A.MOVE_FORWARD, A.PICKUP)
    manipulation = PATH[:2] + (A.PICKUP, A.DROP) + PATH[2:]
    for actions in (PATH, alternate, manipulation):
        steps = list(trajectory(model, binding.initial, actions))
        assert steps[-1][1].success
        for condition, bonus in ((C.DISTANCE, 0.5), (C.DISTANCE_STRONG, 2.0)):
            assert sum(rewards.evaluate(state, result, condition).shaping
                       for state, result in steps) == pytest.approx(bonus)


def test_external_truncation_retains_potential(room):
    binding, _, _ = room
    model = Model(replace(binding.metadata, external_cap=1))
    initial = binding.initial
    rewards = Rewards(model, initial)
    result = model.step(initial, A.MOVE_FORWARD)
    assert result.external_truncated and not result.internal_truncated
    assert not result.terminated and not result.success and result.sparse == 0
    assert rewards.evaluate(initial, result, C.DISTANCE).shaping == pytest.approx(0.5 / 6)


@pytest.mark.parametrize("object_id, bonus, pickup_penalty", [(1, 0.1, -0.15), (2, 0.0, -0.3),
                                                            (3, 0.3, 0.0)])
def test_semantic_events(room, object_id, bonus, pickup_penalty):
    binding, model, rewards = room
    # Start one tile east of the object, facing north; turn left to face west.
    physical = replace(binding.initial.physical,
                       cell=binding.initial.physical.positions[object_id] + 1, direction=3)
    initial = replace(binding.initial, physical=physical)
    faced = model.step(initial, A.TURN_LEFT)
    assert faced.state.faced == 1 << object_id
    assert rewards.evaluate(initial, faced, C.SEMANTIC).shaping == pytest.approx(bonus)
    turned = model.step(faced.state, A.TURN_RIGHT).state
    refaced = model.step(turned, A.TURN_LEFT)
    assert rewards.evaluate(turned, refaced, C.SEMANTIC).shaping == 0
    pickup = model.step(refaced.state, A.PICKUP)
    assert pickup.state.physical.carried == object_id
    assert rewards.evaluate(refaced.state, pickup, C.SEMANTIC).shaping == pytest.approx(pickup_penalty)
    if pickup.terminated:
        assert pickup.success
        return
    drop = model.step(pickup.state, A.DROP)
    assert drop.move.dropped == object_id and drop.state.physical == refaced.state.physical
    assert rewards.evaluate(pickup.state, drop, C.SEMANTIC).shaping == pytest.approx(0.15)
    assert rewards.evaluate(pickup.state, drop, C.SEMANTIC_STRONG).shaping == pytest.approx(0.6)
    # Even if a terminated transition carries a normally rewarded event, it is suppressed.
    terminated = replace(drop, move=replace(drop.move, terminated=True))
    assert rewards.evaluate(pickup.state, terminated, C.SEMANTIC).shaping == 0


def test_initial_facing_is_already_encountered(room):
    binding, model, rewards = room
    physical = replace(binding.initial.physical, cell=37, direction=2)
    state = replace(binding.initial, physical=physical, faced=1 << 3)
    still = model.step(state, A.DROP)
    assert rewards.evaluate(state, still, C.SEMANTIC).shaping == 0
    assert match_level("key", "yellow", "key", None) == 2
    assert match_level("ball", "green", None, "green") == 2
    assert match_level("ball", "yellow", None, "green") == 0


@pytest.mark.parametrize("coefficient", [1, 4])
def test_semantic_detour_threshold(coefficient):
    base_success = 7
    for delta in range(43):
        base = 1 - 0.9 * base_success / 49
        detour = 1 - 0.9 * (base_success + delta) / 49 + 0.1 * coefficient
        assert (detour > base) == (9 * delta < 49 * coefficient)


def upstream_distance(binding):
    """Independent reverse graph search over free MiniGrid tiles and headings."""
    room = binding.env_room
    free = {(x, y) for x in range(room.width) for y in range(room.height)
            if room.grid.get(x, y) is None}
    targets = {tuple(obj.cur_pos) for obj in room.instrs.desc.obj_set
               if obj is not room.carrying}
    queue = deque()
    distance = {}
    for x, y in free:
        for direction, (dx, dy) in enumerate(DIR_TO_VEC):
            if (x + dx, y + dy) in targets:
                node = x, y, direction
                distance[node] = 0
                queue.append(node)
    goal = *room.agent_pos, room.agent_dir
    while queue:
        x, y, direction = queue.popleft()
        current = x, y, direction
        if current == goal:
            return distance[current]
        dx, dy = DIR_TO_VEC[direction]
        predecessors = [(x, y, (direction + 1) % 4), (x, y, (direction - 1) % 4)]
        if (x - dx, y - dy) in free:
            predecessors.append((x - dx, y - dy, direction))
        for predecessor in predecessors:
            if predecessor not in distance:
                distance[predecessor] = distance[current] + 1
                queue.append(predecessor)
    return None


def compare_step(binding, model, rewards, state, action):
    room = binding.env_room
    prior_carry = room.carrying
    before = upstream_distance(binding)
    assert rewards.distance(state.physical) == before
    expected = model.step(state, action)
    _, sparse, terminated, truncated, _ = binding.env.step(action)
    faced_id = binding.front_object()
    bit = 0 if faced_id is None else 1 << faced_id
    observed = binding.capture(state.faced | bit)
    assert observed == expected.state
    assert (sparse, terminated, truncated) == (expected.sparse, expected.terminated, expected.truncated)
    assert expected.internal_truncated == (room.step_count >= room.max_steps)
    assert expected.external_truncated == (room.step_count >= model.room.external_cap)
    picked = binding.object_id(room.carrying) if prior_carry is None else None
    dropped = binding.object_id(prior_carry) if room.carrying is None else None
    assert (picked, dropped) == (expected.move.picked, expected.move.dropped)
    after = upstream_distance(binding)
    assert rewards.distance(observed.physical) == after
    distance_change = ((before or 0) - (0 if terminated else after or 0)) / 6
    semantic = 0.0
    if not terminated:
        if bit & ~state.faced:
            obj = binding.refs[faced_id]
            semantic += 0.3 if obj in room.instrs.desc.obj_set else 0.1 if obj.type == "key" else 0
        if picked is not None:
            semantic -= 0.15 if room.carrying.type == "key" else 0.3
        if dropped is not None:
            semantic += 0.15
    for condition, shaping in (
        (C.SPARSE, 0), (C.DISTANCE, 0.5 * distance_change),
        (C.DISTANCE_STRONG, 2 * distance_change), (C.SEMANTIC, semantic),
        (C.SEMANTIC_STRONG, 4 * semantic),
    ):
        result = rewards.evaluate(state, expected, condition)
        assert result.sparse == sparse
        assert result.shaping == pytest.approx(shaping)
        assert result.total == pytest.approx(sparse + shaping)
    return expected


def test_randomized_upstream_sequences_and_restoration(room):
    binding, model, rewards = room
    rng = random.Random(2026)
    for _ in range(48):
        state = binding.initial
        binding.restore(state)
        for index in range(49):
            action = rng.choice(list(A))
            if index % 7 == 0:
                binding.restore(state)
                assert binding.capture(state.faced) == state
                for alternative in A:
                    compare_step(binding, model, rewards, state, alternative)
                    binding.restore(state)
            result = compare_step(binding, model, rewards, state, action)
            state = result.state
            if result.terminated or result.truncated:
                break


@pytest.mark.parametrize("delay", [0, 42])
def test_targeted_upstream_success(room, delay):
    binding, model, rewards = room
    state = replace(binding.initial, elapsed=delay)
    binding.restore(state)
    for action in PATH:
        result = compare_step(binding, model, rewards, state, action)
        state = result.state
    assert result.success
    assert result.truncated == (delay == 42)


def test_targeted_upstream_manipulation_and_timeout(room):
    binding, model, rewards = room
    state = binding.initial
    for action in (A.DROP, A.MOVE_FORWARD, A.MOVE_FORWARD, A.MOVE_FORWARD,
                   A.PICKUP, A.PICKUP, A.DROP, A.DROP):
        state = compare_step(binding, model, rewards, state, action).state
    state = replace(state, elapsed=48)
    binding.restore(state)
    result = compare_step(binding, model, rewards, state, A.TURN_RIGHT)
    assert result.truncated and not result.success
