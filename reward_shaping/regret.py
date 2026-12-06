"""Exact task-regret curves and secondary optimization over source-optimal paths."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from functools import cache
import json
from pathlib import Path
from time import perf_counter

import gymnasium as gym

from inspect_room import ENV_ID
from .model import Action, MiniGridRoom, Model
from .parametric import Oracle
from .profile import peak_bytes
from .rewards import Rewards
from .robustness import CONDITIONS, DISCOUNTS


def discounted_sparse(length, internal, gamma, success=True):
    return gamma**(length-1) * (1-F(9*length,10*internal)) if success else F(0)


def task_interval(a_values, best_length, internal, gamma, horizon):
    baseline = discounted_sparse(best_length,internal,gamma)
    original_baseline = discounted_sparse(best_length,internal,F(1))
    values = {discounted_sparse(t,internal,gamma):discounted_sparse(t,internal,F(1))
              for t in range(1,horizon+1)}
    values[F(0)] = F(0)
    discounted = sorted(baseline-a for a in a_values)
    original = sorted(original_baseline-values[a] for a in a_values)
    return dict(undiscounted=list(map(str,(original[0],original[-1]))),
                discounted=list(map(str,(discounted[0],discounted[-1]))))


def room_task_curves(room):
    curves = {}
    for gamma_key,answer in room["envelopes"].items():
        gamma = F(gamma_key)
        def losses(values):
            return task_interval(values,room["shortest_success"],room["internal_max"],gamma,room["horizon"])

        def losses_at(query):
            return losses([F(w["A"]) for w in query["slope_extreme_witnesses"]])

        curves[gamma_key] = dict(
            segments=[dict(low=s["low"],high=s["high"],**losses([F(s["A"])]))
                      for s in answer["segments"]],
            endpoints={c:losses_at(q) for c,q in answer["endpoints"].items()},
            conditions={label:losses_at(room["conditions"][f"{gamma_key}:{label}"])
                        for label,_,_ in CONDITIONS})
    return curves


def cross_room(job):
    source,seconds,mib = job
    room_record = json.loads(source.read_text())
    seed = room_record["seed"]
    result = dict(seed=seed,task=room_task_curves(room_record),cross={})
    with gym.make(ENV_ID,max_episode_steps=49) as env:
        env.reset(seed=seed)
        binding = MiniGridRoom(env)
        model = Model(binding.metadata)
        rewards = Rewards(model,binding.initial)
        for gamma in DISCOUNTS:
            sem = Oracle(model,rewards,binding.initial,gamma,seconds,mib,"semantic")
            dist = Oracle(model,rewards,binding.initial,gamma,seconds,mib,"distance")
            a_den = sem.a_scale*sem.scale
            b_den = sem.b_scale*sem.scale
            d_den = dist.b_scale*dist.scale

            @cache
            def upper(state):
                a,b = sem.upper(state)
                _,d = dist.upper(state)
                return a,b,d

            def returns(a,b,d):
                return tuple(F(a,a_den)+coefficient*F(b,b_den) if family=="semantic"
                             else F(a,a_den)+coefficient*F(d,d_den)
                             for _,family,coefficient in CONDITIONS)

            def path_scores(path):
                state = binding.initial
                a = b = d = 0
                for action in path:
                    next_step,da,db = sem.step(state,action)
                    _,_,dd = dist.step(state,action)
                    a,b,d = a+da,b+db,d+dd
                    state = next_step.state
                return a,b,d

            records = [room_record["conditions"][f"{gamma}:{label}"] for label,_,_ in CONDITIONS]
            certified_values = tuple(F(record["value"]) for record in records)
            matrices = {}
            for index,(label,family,c) in enumerate(CONDITIONS):
                target = certified_values[index]
                shape_den = b_den if family == "semantic" else d_den
                multiplier = shape_den*c.denominator,a_den*c.numerator
                limit = target*a_den*shape_den*c.denominator
                assert limit.denominator == 1
                limit = int(limit)
                def score(a,b,d):
                    return multiplier[0]*a + multiplier[1]*(b if family=="semantic" else d)

                example = tuple(Action[step["action"]] for step in
                                records[index]["slope_extreme_witnesses"][0]["steps"])
                rep = returns(*path_scores(example))
                assert rep[index] == target
                minima = list(zip(rep,[example]*5,strict=True))
                maxima = minima.copy()
                seen = set()
                visit_count = 0
                started = perf_counter()

                def visit(state,a,b,d,path):
                    nonlocal visit_count
                    visit_count += 1
                    if visit_count % 1024 == 0 and (perf_counter()-started >= seconds
                                                    or peak_bytes()/1024**2 >= mib):
                        raise TimeoutError
                    key = state,a,b,d
                    if key in seen:
                        return
                    seen.add(key)
                    for action in Action:
                        trans,da,db = sem.step(state,action)
                        _,_,dd = dist.step(state,action)
                        na,nb,nd = a+da,b+db,d+dd
                        if trans.terminated or trans.truncated:
                            value = score(na,nb,nd)
                            assert value <= limit
                            if value != limit:
                                continue
                            terminal_path = path+(action,)
                            for j,v in enumerate(returns(na,nb,nd)):
                                if v < minima[j][0]:
                                    minima[j] = v,terminal_path
                                if v > maxima[j][0]:
                                    maxima[j] = v,terminal_path
                            continue
                        ua,ub,ud = upper(trans.state)
                        if score(na+ua,nb+ub,nd+ud) >= limit:
                            visit(trans.state,na,nb,nd,path+(action,))

                complete = True
                try:
                    visit(binding.initial,0,0,0,())
                except TimeoutError:
                    complete = False
                cells = {}
                for j,(destination,_,_) in enumerate(CONDITIONS):
                    high,high_path = maxima[j]
                    low,low_path = minima[j]
                    optimum = certified_values[j]
                    cells[destination] = dict(
                        exact=complete,
                        representative_return=str(rep[j]),representative_regret=str(optimum-rep[j]),
                        destination_return_range=list(map(str,(low,high))),
                        regret_range=list(map(str,(optimum-high,optimum-low))),
                        minimum_return_actions=[a.name for a in low_path],
                        maximum_return_actions=[a.name for a in high_path])
                matrices[label] = dict(exact=complete,visited=visit_count,seconds=perf_counter()-started,
                                       representative_actions=[a.name for a in example],destinations=cells)
            result["cross"][str(gamma)] = matrices
            upper.cache_clear()
            sem.solve.cache_clear()
            dist.solve.cache_clear()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path("artifacts/exact_optima"))
    parser.add_argument("--output",type=Path,default=Path("artifacts/exact_regret"))
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--seconds",type=float,default=30)
    parser.add_argument("--memory-mib",type=float,default=512)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = ((args.source/f"room_{i}.json",args.seconds,args.memory_mib) for i in range(10))
        for result in pool.map(cross_room,jobs):
            (args.output/f"room_{result['seed']}.json").write_text(json.dumps(result,indent=2)+"\n")
            print(f"Regret completed for room {result['seed']}",flush=True)
    settings = dict(seeds=list(range(10)),workers=args.workers,seconds_per_source=args.seconds,
                    memory_mib_per_worker=args.memory_mib,wall_seconds=perf_counter()-started)
    (args.output/"config.json").write_text(json.dumps(settings,indent=2)+"\n")


if __name__ == "__main__":
    main()
