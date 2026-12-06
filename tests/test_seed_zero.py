"""Smoke tests of the pinned upstream environment on the initial room."""
import gymnasium as gym
import pytest

from inspect_room import ENV_ID, EXTERNAL_CAP, SEED


@pytest.fixture
def env():
    with gym.make(ENV_ID, max_episode_steps=EXTERNAL_CAP) as environment:
        environment.reset(seed=SEED)
        yield environment


def test_wrong_pickup_and_drop_preserve_identity(env):
    room = env.unwrapped
    actions = room.actions
    red_ball = room.grid.get(2, 4)
    for action in (actions.forward, actions.forward):
        env.step(action)
    _, reward, terminated, truncated, _ = env.step(actions.pickup)
    assert (reward, terminated, truncated) == (0, False, False)
    assert room.carrying is room.instrs.preCarrying is red_ball
    assert room.grid.get(2, 4) is None

    _, reward, terminated, truncated, _ = env.step(actions.drop)
    assert (reward, terminated, truncated) == (0, False, False)
    assert room.grid.get(2, 4) is red_ball
    assert room.carrying is room.instrs.preCarrying is None


@pytest.mark.parametrize("delay", [0, 42])
def test_success_reward_and_time_flags(env, delay):
    room = env.unwrapped
    actions = room.actions
    for _ in range(delay // 2):
        env.step(actions.left)
        env.step(actions.right)
    for action in (
        actions.forward, actions.forward, actions.left, actions.forward,
        actions.right, actions.forward,
    ):
        env.step(action)
    _, reward, terminated, truncated, _ = env.step(actions.pickup)
    assert room.step_count == delay + 7
    assert terminated
    assert truncated == (room.step_count == EXTERNAL_CAP)
    assert reward == pytest.approx(1 - 0.9 * room.step_count / room.max_steps)


def test_internal_timeout_without_external_wrapper(env):
    room = env.unwrapped
    for step in range(1, room.max_steps + 1):
        _, reward, terminated, truncated, _ = room.step(room.actions.left)
        assert (reward, terminated, truncated) == (0, False, step == room.max_steps)
