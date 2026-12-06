from fractions import Fraction as F

import gymnasium as gym

from inspect_room import ENV_ID
from reward_shaping.discount_boundary import crossing, pair
from reward_shaping.model import MiniGridRoom, Model
from reward_shaping.parametric import Oracle, envelope
from reward_shaping.robustness import upstream_distance
from reward_shaping.rewards import Rewards


def test_discount_crossing_is_bracketed_by_exact_rationals():
    lo,hi = crossing()
    low_a,low_b = pair(lo)
    high_a,high_b = pair(hi)
    assert 4*low_b < low_a
    assert 4*high_b > high_a
    assert F("0.98135") < lo < hi < F("0.98136")


def test_grey_mission_verifier_keeps_walls_but_model_targets_pickupable_objects():
    with gym.make(ENV_ID,max_episode_steps=49) as env:
        env.reset(seed=7)
        binding = MiniGridRoom(env)
        original = tuple(env.unwrapped.instrs.desc.obj_set)
        assert any(obj.type == "wall" for obj in original)
        assert len(binding.metadata.targets) == 2
        model = Model(binding.metadata)
        rewards = Rewards(model,binding.initial)
        assert rewards.distance(binding.initial.physical) == upstream_distance(env.unwrapped)
        binding.restore(binding.initial)
        assert tuple(env.unwrapped.instrs.desc.obj_set) == original


def test_multiple_targets_can_produce_multiple_breakpoints():
    with gym.make(ENV_ID,max_episode_steps=49) as env:
        env.reset(seed=9)
        binding = MiniGridRoom(env)
        model = Model(binding.metadata)
        oracle = Oracle(model,Rewards(model,binding.initial),binding.initial,F(1))
        segments = envelope(oracle,F(0),F(4))
        assert [segment[1] for segment in segments] == [F(9,49),F(12,49),F(4)]
        assert oracle.solve(F(1,5))["lengths"] == [7]
        assert oracle.solve(F(12,49))["lengths"] == [7,11]
