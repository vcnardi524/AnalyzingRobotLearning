"""Pairwise seed-0 discount threshold and discrete exact-oracle checks."""
from fractions import Fraction as F
from math import comb
import json
from pathlib import Path

import gymnasium as gym

from inspect_room import ENV_ID
from .model import MiniGridRoom, Model
from .parametric import Oracle, envelope, serialize
from .rewards import Rewards


def pair(g):
    a = F(61,70)*g**6 - F(26,35)*g**13
    b = F(1,10)*g**7 - F(3,20)*g**8 + F(3,20)*g**10 + F(3,10)*g**12 - F(3,10)*g**5
    return a,b


def crossing():
    lo,hi = F(9,10),F(1)
    for _ in range(52):
        mid = (lo+hi)/2
        a,b = pair(mid)
        if 4*b-a < 0:
            lo = mid
        else:
            hi = mid
    return lo,hi


def run(folder):
    coeffs = {8:F(26,35),1:-F(61,70),2:F(2,5),3:-F(3,5),5:F(3,5),7:F(6,5),0:-F(6,5)}
    transformed = [sum(c*comb(8-k,i) for k,c in coeffs.items() if i <= 8-k)
                   for i in range(9)]
    lo,hi = crossing()
    output = dict(bracket=[str(lo),str(hi)], decimal=(float(lo)+float(hi))/2,
                  transformed_coefficients=list(map(str,transformed)), queries={},
                  seed=0,horizon=49,seconds_per_query=30,memory_mib=512)
    probes = ("0.9800","0.98130","0.98135","0.98136","0.98140","0.9820")
    with gym.make(ENV_ID,max_episode_steps=49) as env:
        env.reset(seed=0)
        binding = MiniGridRoom(env)
        model = Model(binding.metadata)
        rewards = Rewards(model,binding.initial)
        for probe in probes:
            gamma = F(probe)
            oracle = Oracle(model,rewards,binding.initial,gamma)
            a,b = pair(gamma)
            prediction = a/b
            parts = envelope(oracle,F(0),F(4))
            coefficients = {F(0),F(4),*(c for low,high,_ in parts for c in (low,high))}
            if 0 <= prediction <= 4:
                coefficients.add(prediction)
            output["queries"][probe] = dict(
                pairwise_coefficient=str(prediction),
                envelope=[dict(low=str(x),high=str(y),A=str(aa),B=str(bb)) for x,y,(aa,bb) in parts],
                queries={str(c):serialize(oracle,c) for c in sorted(coefficients)})
            oracle.solve.cache_clear()
    (folder/"room_0_discount_boundary.json").write_text(json.dumps(output,indent=2)+"\n")


if __name__ == "__main__":
    folder = Path("artifacts/exact_optima")
    folder.mkdir(parents=True,exist_ok=True)
    run(folder)
