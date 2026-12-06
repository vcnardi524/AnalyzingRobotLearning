from fractions import Fraction as F

import gymnasium as gym

from inspect_room import ENV_ID
from reward_shaping.model import MiniGridRoom, Model
from reward_shaping.parametric import Oracle, envelope
from reward_shaping.rewards import Rewards


def test_envelope_finds_hidden_interior_line():
    class SyntheticOracle:
        def solve(self, c):
            lines = [(F(4), F(0)), (F(3), F(2)), (F(0), F(4))]
            best = max(a+c*b for a,b in lines)
            return {"witnesses": [(pair, ()) for pair in lines
                                  if pair[0]+c*pair[1] == best]}

    assert envelope(SyntheticOracle(), F(0), F(4)) == [
        (F(0), F(1,2), (F(4), F(0))),
        (F(1,2), F(3,2), (F(3), F(2))),
        (F(3,2), F(4), (F(0), F(4))),
    ]


def test_exact_seed_zero_breakpoint_and_ties():
    with gym.make(ENV_ID,max_episode_steps=49) as env:
        env.reset(seed=0)
        binding = MiniGridRoom(env)
        model = Model(binding.metadata)
        oracle = Oracle(model,Rewards(model,binding.initial),binding.initial,F(1))
        assert envelope(oracle,F(0),F(4)) == [
            (F(0),F(9,7),(F(61,70),F(3,10))),
            (F(9,7),F(4),(F(26,35),F(2,5))),
        ]
        assert oracle.solve(F(5,4))["lengths"] == [7]
        tied = oracle.solve(F(9,7))
        assert tied["lengths"] == [7,14]
        assert {a.name for a in tied["actions"]} == {"TURN_RIGHT","MOVE_FORWARD"}
        assert oracle.solve(F(3,2))["lengths"] == [14]
