"""Exact rational PickupDist optima and certified coefficient envelopes."""
import argparse
from fractions import Fraction as F
from functools import cache
import json
from pathlib import Path
from time import perf_counter

import gymnasium as gym

from inspect_room import ENV_ID
from .exact_seed_zero import ExactSearch, route, shortest_success
from .model import Action, MiniGridRoom, Model
from .profile import peak_bytes
from .rewards import Condition, Rewards


class LimitReached(Exception):
    def __init__(self, result):
        super().__init__("Exact search hit its resource limit")
        self.result = result


class Oracle:
    def __init__(self, model, rewards, initial, gamma, seconds=30, mib=512, family="semantic"):
        self.model, self.rewards, self.initial = model, rewards, initial
        self.gamma = gamma
        self.seconds, self.mib = seconds, mib
        self.horizon = model.room.horizon
        self.weights = tuple(gamma.numerator**t * gamma.denominator**(self.horizon-1-t)
                             for t in range(self.horizon))
        self.scale = gamma.denominator**(self.horizon-1)
        self.relaxed = ExactSearch(model, rewards, 1, seconds, mib).relaxed_distance
        self.shortest = shortest_success(model, initial)[0]
        self.witnesses = {self.shortest}
        self.targets = model.room.targets
        self.family = family
        self.a_scale = 10 * model.room.internal_max
        self.b_scale = 20 if family == "semantic" else rewards.d0
        self.solve = cache(self.solve)

    def components(self, score):
        a, b = score
        return F(a, self.a_scale*self.scale), F(b, self.b_scale*self.scale)

    def step(self, state, action):
        transition = self.model.step(state, action)
        weight = self.weights[state.elapsed]
        a = self.a_scale - 9*transition.state.elapsed if transition.success else 0
        if self.family == "semantic":
            b = round(self.b_scale*self.rewards.semantic(state, transition))
        else:
            before = self.rewards.distance(state.physical) or 0
            after = 0 if transition.terminated else self.rewards.distance(transition.state.physical) or 0
            b = before - after
        return transition, a*weight, b*weight

    def upper(self, state):
        physical, elapsed = state.physical, state.elapsed
        fastest = elapsed + min(
            self.relaxed(physical.cell, physical.direction, physical.positions[target])
            for target in self.targets
        ) + 1
        carrying = physical.carried is not None
        fastest += carrying
        a = (self.a_scale - 9*fastest)*self.weights[fastest-1] if fastest <= self.horizon else 0
        if self.family == "distance":
            return a, (self.rewards.distance(physical) or 0)*self.weights[elapsed]
        b = 3*self.weights[elapsed] if carrying else 0
        for index, level in enumerate(self.rewards.levels):
            if level and not state.faced & (1 << index):
                distance = self.relaxed(physical.cell, physical.direction, physical.positions[index])
                first = elapsed + max(1, distance)-1
                if first < self.horizon:
                    b += (6 if level == 2 else 2)*self.weights[first]
        return a, b

    def score_path(self, path):
        state = self.initial
        a = b = 0
        for action in path:
            transition, da, db = self.step(state, action)
            a, b = a+da, b+db
            state = transition.state
        return a, b

    def solve(self, coefficient):
        if coefficient < 0:
            raise ValueError("Bounds require a nonnegative coefficient")
        multiply = self.b_scale*coefficient.denominator, self.a_scale*coefficient.numerator

        def score(a, b):
            return multiply[0]*a + multiply[1]*b

        best = -1
        extremes = {}
        actions, lengths, outcomes = set(), set(), set()

        def record(a, b, path, success):
            nonlocal best
            value = score(a, b)
            if value < best:
                return
            if value > best:
                best = value
                extremes.clear()
                actions.clear()
                lengths.clear()
                outcomes.clear()
            if not extremes or b < min(extremes) or b > max(extremes):
                extremes[b] = ((a,b), path)
                if len(extremes) > 2:
                    del extremes[sorted(extremes)[1]]
            actions.add(path[0])
            lengths.add(len(path))
            outcomes.add(success)

        for path in sorted(self.witnesses):
            a, b = self.score_path(path)
            record(a, b, path, a > 0)

        visited = 0
        seen = {}
        started = perf_counter()

        def search(state, a, b, path, first):
            nonlocal visited
            visited += 1
            if visited % 1024 == 0 and (perf_counter()-started >= self.seconds
                                       or peak_bytes()/1024**2 >= self.mib):
                raise TimeoutError
            value = score(a,b)
            key = (state.physical, state.elapsed, first) if self.family == "distance" else (state, first)
            previous = seen.get(key)
            if previous is not None and previous[0] > value:
                return
            if previous is not None and previous[0] == value:
                low, high = previous[1:]
                if low <= b <= high:
                    return
                seen[key] = value, min(low,b), max(high,b)
            else:
                seen[key] = value,b,b
            branches = []
            for action in Action:
                transition, da, db = self.step(state, action)
                if transition.terminated or transition.truncated:
                    record(a+da,b+db,path+(action,),transition.success)
                else:
                    ua, ub = self.upper(transition.state)
                    bound = score(a+da+ua,b+db+ub)
                    if bound >= best:
                        branches.append((bound,action,transition.state,a+da,b+db))
            for bound, action, successor, na, nb in sorted(branches, reverse=True):
                if bound >= best:
                    search(successor,na,nb,path+(action,),action if first is None else first)

        try:
            search(self.initial,0,0,(),None)
        except TimeoutError:
            a, b = self.components(max(extremes.values(), key=lambda entry: score(*entry[0]))[0])
            upper_a, upper_b = self.components(self.upper(self.initial))
            raise LimitReached(dict(lower=str(a+coefficient*b), upper=str(upper_a+coefficient*upper_b),
                                    witness=next(iter(extremes.values()))[1], visited=visited,
                                    seconds=perf_counter()-started)) from None
        witnesses = [(self.components(pair), path) for _, (pair,path) in sorted(extremes.items())]
        self.witnesses.update(path for _,path in witnesses)
        return dict(witnesses=witnesses, actions=sorted(actions), lengths=sorted(lengths),
                    outcomes=sorted(outcomes), visited=visited, seconds=perf_counter()-started)


def envelope(oracle, left, right):
    """Return ordered supported lines and the certified open-interval segments."""
    segments = []

    def solve_interval(x, y, low, high):
        if low == high:
            segments.append((x,y,low))
            return
        a,b = low
        p,q = high
        middle = (a-p)/(q-b)
        if not x < middle < y:
            raise AssertionError("Extreme supporting slopes must intersect inside the interval")
        options = oracle.solve(middle)["witnesses"]
        lo, hi = options[0][0], options[-1][0]
        if lo[0]+middle*lo[1] == a+middle*b:
            segments.extend(((x,middle,low),(middle,y,high)))
        else:
            solve_interval(x,middle,low,lo)
            solve_interval(middle,y,hi,high)

    solve_interval(left,right,oracle.solve(left)["witnesses"][-1][0],
                   oracle.solve(right)["witnesses"][0][0])
    merged = []
    for low,high,pair in segments:
        if merged and merged[-1][2] == pair:
            merged[-1] = (merged[-1][0],high,pair)
        else:
            merged.append((low,high,pair))
    return merged


GRID = tuple(map(F, ("0","0.5","1","1.25","9/7","1.5","2","3","4")))
GAMMAS = tuple(map(F, ("0.90","0.95","0.97","0.99","1")))


def serialize(oracle, coefficient):
    answer = oracle.solve(coefficient)
    witnesses = []
    for (a,b),path in answer["witnesses"]:
        condition = Condition.SEMANTIC if oracle.family == "semantic" else Condition.DISTANCE
        details = route(oracle.model,oracle.rewards,oracle.initial,path,condition,float(oracle.gamma))
        state = oracle.initial
        sparse = shaping = 0
        for row, action in zip(details["steps"], path, strict=True):
            transition, da, db = oracle.step(state, action)
            weight = oracle.weights[state.elapsed]
            sparse += da//weight
            shaping += db//weight
            new = transition.state.faced & ~state.faced
            row["newly_faced"] = [index for index in range(len(oracle.rewards.levels))
                                  if new & (1 << index)]
            row["shaping"] = str(F(db//weight, oracle.b_scale))
            state = transition.state
        witnesses.append(dict(A=str(a),B=str(b),sparse_undiscounted=str(F(sparse,oracle.a_scale)),
                              shaping_undiscounted=str(F(shaping,oracle.b_scale)),
                              success=details["success"],steps=details["steps"]))
    a,b = answer["witnesses"][0][0]
    return dict(value=str(a+coefficient*b), initial_actions=[a.name for a in answer["actions"]],
                lengths=answer["lengths"], outcomes=answer["outcomes"], visited=answer["visited"],
                seconds=answer["seconds"], slope_extreme_witnesses=witnesses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/exact_optima"))
    parser.add_argument("--seconds",type=float,default=30)
    parser.add_argument("--memory-mib",type=float,default=512)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    output = dict(seed=0,horizon=49,seconds_per_query=args.seconds,memory_mib=args.memory_mib,discounts={})
    with gym.make(ENV_ID,max_episode_steps=49) as env:
        env.reset(seed=0)
        binding = MiniGridRoom(env)
        model = Model(binding.metadata)
        rewards = Rewards(model,binding.initial)
        for gamma in GAMMAS:
            oracle = Oracle(model,rewards,binding.initial,gamma,args.seconds,args.memory_mib)
            parts = envelope(oracle,F(0),F(4))
            boundaries = {value for x,y,_ in parts for value in (x,y)}
            probes = {(x+y)/2 for x,y,_ in parts}
            output["discounts"][str(gamma)] = dict(
                envelope=[dict(low=str(x),high=str(y),A=str(a),B=str(b)) for x,y,(a,b) in parts],
                grid=[str(x) for x in GRID],
                queries={str(c):serialize(oracle,c) for c in sorted(set(GRID)|boundaries|probes)},
            )
            (args.output/"room_0_coefficient_certificates.json").write_text(json.dumps(output,indent=2)+"\n")
            print(gamma,[(float(x),float(y)) for x,y,_ in parts],flush=True)
            oracle.solve.cache_clear()


if __name__ == "__main__":
    main()
