"""CPU-parallel certified room comparisons and manipulation witnesses."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from fractions import Fraction as F
import json
from pathlib import Path
from random import Random
from time import perf_counter

import gymnasium as gym
from minigrid.core.constants import DIR_TO_VEC

from inspect_room import ENV_ID
from .exact_seed_zero import route, shortest_success
from .model import Action, MiniGridRoom, Model
from .parametric import LimitReached, Oracle, envelope, serialize
from .rewards import Condition, Rewards

DISCOUNTS = (F(1), F(19,20))
CONDITIONS = (
    ("sparse", "distance", F(0)), ("distance", "distance", F(1,2)),
    ("distance_strong", "distance", F(2)), ("semantic", "semantic", F(1)),
    ("semantic_strong", "semantic", F(4)),
)


def exact_query(oracle, coefficient):
    try:
        return dict(exact=True, **serialize(oracle, coefficient))
    except LimitReached as error:
        result = error.result.copy()
        result["gap"] = str(F(result["upper"]) - F(result["lower"]))
        result["witness"] = [action.name for action in result["witness"]]
        return dict(exact=False, **result)


def optimal_set_relation(oracle, coefficient):
    optimum = oracle.solve(coefficient)["witnesses"]
    baseline = oracle.solve(F(0))["witnesses"]
    sparse = baseline[0][0][0]
    amin = min(pair[0] for pair, _ in optimum)
    amax = max(pair[0] for pair, _ in optimum)
    baseline_worst = sparse + coefficient * baseline[0][0][1]
    value = sum(x*y for x,y in zip(optimum[0][0], (1,coefficient), strict=True))
    if amax < sparse:
        return "disjoint"
    if amin == sparse and baseline_worst == value:
        return "equal"
    return "overlap"


def certify_envelope(oracle):
    try:
        segments = envelope(oracle,F(0),F(4))
        return dict(exact=True, segments=[
            dict(low=str(left), high=str(right), A=str(a), B=str(b),
                 interior=exact_query(oracle,(left+right)/2),
                 relation_to_sparse=optimal_set_relation(oracle,(left+right)/2))
            for left,right,(a,b) in segments
        ], endpoints={str(c):dict(exact_query(oracle,c), relation_to_sparse=optimal_set_relation(oracle,c))
                      for c in sorted({v for left,right,_ in segments for v in (left,right)})})
    except LimitReached as error:
        record = error.result.copy()
        record["witness"] = [action.name for action in record["witness"]]
        record["gap"] = str(F(record["upper"])-F(record["lower"]))
        return dict(exact=False, **record)


def upstream_distance(room):
    """Reverse BFS with live MiniGrid occupancy and pickup-able verifier goals."""
    free = {(x,y) for x in range(room.width) for y in range(room.height)
            if room.grid.get(x,y) is None}
    targets = {tuple(obj.cur_pos) for obj in room.instrs.desc.obj_set
               if obj.can_pickup() and obj is not room.carrying}
    queue = deque()
    seen = set()
    for x,y in free:
        for heading,(dx,dy) in enumerate(DIR_TO_VEC):
            if (x+dx,y+dy) in targets:
                queue.append((x,y,heading,0))
                seen.add((x,y,heading))
    while queue:
        x,y,heading,depth = queue.popleft()
        if (x,y,heading) == (*room.agent_pos,room.agent_dir):
            return depth
        dx,dy = DIR_TO_VEC[heading]
        for xx,yy,dd in ((x,y,(heading+1)%4),(x,y,(heading-1)%4),(x-dx,y-dy,heading)):
            if (xx,yy) in free and (xx,yy,dd) not in seen:
                seen.add((xx,yy,dd))
                queue.append((xx,yy,dd,depth+1))
    return None


def validate_room(binding, model, rewards, seed, optimal_paths):
    rng = Random(4000+seed)
    count = 0
    random_paths = [tuple(rng.choice(tuple(Action)) for _ in range(49)) for _ in range(12)]
    for path in [*optimal_paths, *random_paths]:
        binding.restore(binding.initial)
        state = binding.initial
        for action in path:
            # Alternate restored and continuously stepped states.
            if count % 7 == 0:
                binding.restore(state)
            live = binding.env_room
            prior = live.carrying
            before_distance = upstream_distance(live)
            assert rewards.distance(state.physical) == before_distance
            expected = model.step(state,action)
            _, sparse, terminated, truncated, _ = binding.env.step(action)
            faced = binding.front_object()
            actual = binding.capture(state.faced | (0 if faced is None else 1 << faced))
            assert (actual,sparse,terminated,truncated) == (
                expected.state,expected.sparse,expected.terminated,expected.truncated)
            after_distance = upstream_distance(live)
            assert rewards.distance(actual.physical) == after_distance
            event = 0.0
            if not terminated:
                if faced is not None and not state.faced & (1 << faced):
                    event += (0.0,0.1,0.3)[rewards.levels[faced]]
                if prior is None and live.carrying is not None:
                    event -= (0.3,0.15,0.0)[rewards.levels[binding.object_id(live.carrying)]]
                if prior is not None and live.carrying is None:
                    event += 0.15
            potential_change = ((before_distance or 0) -
                                (0 if terminated else after_distance or 0))/rewards.d0
            for condition, shaping in ((Condition.SPARSE,0),(Condition.SEMANTIC,event),
                                       (Condition.SEMANTIC_STRONG,4*event),
                                       (Condition.DISTANCE,0.5*potential_change),
                                       (Condition.DISTANCE_STRONG,2*potential_change)):
                reward = rewards.evaluate(state,expected,condition)
                assert reward.sparse == sparse and abs(reward.shaping-shaping) < 1e-12
            count += 1
            if terminated or truncated:
                break
            state = actual
    assert tuple(i for i,level in enumerate(rewards.levels) if level == 2) == tuple(sorted(model.room.targets))
    return count


def run_room(job):
    seed, seconds, mib = job
    with gym.make(ENV_ID,max_episode_steps=49) as env:
        env.reset(seed=seed)
        binding = MiniGridRoom(env)
        initial, room = binding.initial, binding.metadata
        assert (room.width,room.height,room.horizon,len(room.objects)) == (7,7,49,5)
        model = Model(room)
        rewards = Rewards(model,initial)
        partials = [i for i,level in enumerate(rewards.levels) if level == 1]
        def distance_to(index):
            # For BFS only, designate this pickup-able object as the navigation goal.
            probe_room = replace(room,mission_type=room.objects[index][0],mission_color=room.objects[index][1])
            return Rewards(Model(probe_room),initial).distance(initial.physical)

        paths = set()
        shortest, first, _ = shortest_success(model,initial)
        paths.add(shortest)
        targets = sorted(room.targets)
        partial_records = {}
        requirements = {str(i):1 << i for i in partials if not initial.faced & (1 << i)}
        if len(requirements)>1:
            requirements["all"] = sum(requirements.values())
        for name,mask in requirements.items():
            record = {}
            for label, excluded in (
                ("unrestricted",()), ("without_nonmatch_pickup",tuple(i for i,v in enumerate(rewards.levels) if not v)),
                ("without_wrong_pickup",tuple(i for i,v in enumerate(rewards.levels) if v < 2)),
            ):
                try:
                    path, first_actions, expanded = shortest_success(model,initial,mask,excluded)
                except RuntimeError:
                    record[label] = None
                else:
                    paths.add(path)
                    record[label] = dict(length=len(path), first_actions=first_actions, expanded=expanded,
                                         **route(model,rewards,initial,path,Condition.SEMANTIC,1))
            partial_records[name] = record
        result = dict(seed=seed, mission=room.mission, mission_type=room.mission_type,
                      mission_color=room.mission_color, grid=[room.width,room.height],
                      internal_max=room.internal_max, horizon=room.horizon,
                      initial_position=room.xy(initial.physical.cell),
                      initial_direction=initial.physical.direction, initial_faced=initial.faced,
                      objects=[dict(id=i,type=kind,color=color,position=room.xy(initial.physical.positions[i]),
                                    match=rewards.levels[i]) for i,(kind,color) in enumerate(room.objects)],
                      targets=targets, partials=partials,
                      partial_distances={str(i):distance_to(i) for i in partials},
                      full_distance=rewards.distance(initial.physical), shortest_success=len(shortest),
                      shortest_first_actions=first, partial_success=partial_records, conditions={}, envelopes={})
        for gamma in DISCOUNTS:
            oracles = {family:Oracle(model,rewards,initial,gamma,seconds,mib,family)
                       for family in ("semantic","distance")}
            for label,family,c in CONDITIONS:
                oracle = oracles[family]
                query = exact_query(oracle,c)
                if query["exact"]:
                    try:
                        query["relation_to_sparse"] = optimal_set_relation(oracle,c)
                    except LimitReached:
                        query["relation_to_sparse"] = "unresolved"
                    for witness in query["slope_extreme_witnesses"]:
                        paths.add(tuple(Action[step["action"]] for step in witness["steps"]))
                        witness["discounted_sparse"] = witness["A"]
                        witness["discounted_shaping"] = str(c*F(witness["B"]))
                        witness["undiscounted_shaping"] = str(c*F(witness["shaping_undiscounted"]))
                query["coefficient"] = str(c)
                result["conditions"][f"{gamma}:{label}"] = query
            result["envelopes"][str(gamma)] = certify_envelope(oracles["semantic"])
            for oracle in oracles.values():
                oracle.solve.cache_clear()
        result["validated_transitions"] = validate_room(binding,model,rewards,seed,paths)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--seconds",type=float,default=30)
    parser.add_argument("--memory-mib",type=float,default=512)
    parser.add_argument("--output",type=Path,default=Path("artifacts/exact_optima"))
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(run_room, ((seed,args.seconds,args.memory_mib) for seed in range(10))):
            seed = result["seed"]
            (args.output/f"room_{seed}.json").write_text(json.dumps(result,indent=2)+"\n")
            print(f"Completed room {seed}: {result['mission']}",flush=True)
    config = dict(environment=ENV_ID,seeds=list(range(10)),workers=args.workers,horizon=49,
                  seconds_per_query=args.seconds,memory_mib_per_worker=args.memory_mib,
                  validation_rng_offset=4000,random_validation_paths_per_room=12,
                  elapsed_seconds=perf_counter()-started)
    (args.output/"rooms_config.json").write_text(json.dumps(config,indent=2)+"\n")


if __name__ == "__main__":
    main()
