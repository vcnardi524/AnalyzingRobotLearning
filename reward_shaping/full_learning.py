"""Matched-budget Experiment B with resumable results and exact references."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from fractions import Fraction as F
import fcntl
import json
import os
from pathlib import Path
import pickle
from random import Random
from statistics import mean
from time import perf_counter

import gymnasium as gym

from inspect_room import ENV_ID
from .model import MiniGridRoom, Model
from .profile import peak_bytes
from .q_learning import ZERO, choose, episode, update_q
from .rewards import Condition, Rewards

CHECKPOINTS = (0,10_000,25_000,50_000,100_000,200_000,500_000,1_000_000)
TRIALS = 32
TOL = 1e-9  # Bounds floating accumulation error for at most 49 bounded rewards.
SOURCE = Path("artifacts/exact_optima")
TASK = Path("artifacts/exact_regret")
OUTPUT = Path("reproduction/learning")
SETTINGS = ("sparse","distance","distance_strong","semantic","semantic_strong")
DISCOUNTS = ("1","19/20")


@dataclass(frozen=True)
class Semantic:
    value: tuple[str,float]


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value,separators=(",",":"))+"\n")
    temporary.replace(path)


def build_jobs():
    primary, extras = [], []
    transition_specs = []
    for room in range(10):
        src = json.loads((SOURCE/f"room_{room}.json").read_text())
        task = json.loads((TASK/f"room_{room}.json").read_text())["task"]
        sparse = src["conditions"]["1:sparse"]["value"]
        for gamma in DISCOUNTS:
            def job(label, c, value, lengths, task_range, key):
                return dict(room=room,gamma=gamma,label=label,c=c,value=value,
                            lengths=lengths,task_range=task_range,sparse=sparse,key=key,
                            mask_initial=src["initial_faced"])

            for label in SETTINGS:
                reference = src["conditions"][f"{gamma}:{label}"]
                key = f"r{room}_g{F(gamma).numerator}_{label}"
                record = job(label, reference["coefficient"],reference["value"],reference["lengths"],
                             task[gamma]["conditions"][label]["undiscounted"],key)
                primary.append(record)
            if room not in (0,1,2,9):
                continue
            envelope = src["envelopes"][gamma]
            segments = envelope["segments"]
            if len(segments) < 2:
                continue
            picks = {F(0),F(1),F(4)}
            for s in segments:
                x,y = F(s["low"]),F(s["high"])
                picks.add((x+y)/2)
                if y < 4:
                    picks.update((y*F(9,10),y,y*F(11,10)))
            for coefficient in sorted(c for c in picks if 0 <= c <= 4):
                if coefficient in (0,1,4):
                    label = {0:"sparse",1:"semantic",4:"semantic_strong"}[coefficient]
                    record = next(spec for spec in primary if (spec["room"],spec["gamma"],spec["label"])
                                  == (room,gamma,label))
                    if coefficient == 0:
                        record = dict(record,c="0")
                else:
                    key = str(coefficient)
                    if key in envelope["endpoints"]:
                        query = envelope["endpoints"][key]
                        interval = task[gamma]["endpoints"][key]
                        value = query["value"]
                    else:
                        index = next(i for i,s in enumerate(segments) if F(s["low"]) < coefficient < F(s["high"]))
                        segment = segments[index]
                        query = segment["interior"]
                        interval = task[gamma]["segments"][index]
                        value = str(F(segment["A"])+coefficient*F(segment["B"]))
                    identifier = f"r{room}_g{F(gamma).numerator}_c{coefficient.numerator}_{coefficient.denominator}"
                    record = job("coefficient",str(coefficient),value,query["lengths"],
                                 interval["undiscounted"],identifier)
                    extras.append(record)
                transition_specs.append(dict(record,c=str(coefficient)))
    return primary,extras,transition_specs


def run(job):
    spec, seed, output, extend = job
    locks = Path(output)/".locks"
    locks.mkdir(exist_ok=True)
    mode = "diagnostic" if extend else "training"
    with (locks/f'{mode}_{spec["key"]}_s{seed}.lock').open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _run(job)


def _run(job):
    spec, seed, folder, extend = job
    folder = Path(folder)
    stem = f'{spec["key"]}_s{seed}'
    directory = folder/("diagnostic" if extend else "runs")
    target = directory/f"{stem}.json"
    if target.exists():
        return target.name
    statefile = folder/"resume"/f"{stem}.pkl"
    save_state = (spec["label"]=="semantic_strong" and spec["room"] in (0,2,9) and seed < 3)
    gamma = float(F(spec["gamma"]))
    optimum,sparse = float(F(spec["value"])),float(F(spec["sparse"]))
    label = spec["label"]
    condition = (Semantic(("semantic",float(F(spec["c"])))) if label == "coefficient"
                 else Condition[label.upper()])
    checkpoints = (2_000_000,3_000_000,5_000_000) if extend else CHECKPOINTS
    tracked = []
    with gym.make(ENV_ID,max_episode_steps=49) as env:
        env.reset(seed=spec["room"])
        binding = MiniGridRoom(env)
        model = Model(binding.metadata)
        rewards = Rewards(model,binding.initial)
        rng,erng = Random(seed),Random(100_000+seed)
        state = binding.initial
        table = {}
        elapsed = episodes = 0
        discounted = weight = train_regret = task_regret = 0.0
        weight = 1.0
        first = 0
        if extend:
            with statefile.open("rb") as stream:
                (table,state,rng_state,erng_state,elapsed,episodes,discounted,weight,
                 train_regret,task_regret) = pickle.load(stream)
            rng.setstate(rng_state)
            erng.setstate(erng_state)
            first = 1_000_000
        started = perf_counter()
        for interactions in range(first,checkpoints[-1]+1):
            if interactions in checkpoints:
                elapsed += perf_counter()-started
                trials = [episode(model,rewards,binding.initial,condition,gamma,table,erng,
                                  encounter_counts=True,save_trajectory=True) for _ in range(TRIALS)]
                for trial in trials:
                    trial["reward_optimal"] = int(abs(optimum-trial["discounted_return"]) <= TOL)
                    trial["additional_partial"] = int(trial["partial_matches"] >
                        sum(bool(spec["mask_initial"] & (1 << i)) for i,v in enumerate(rewards.levels) if v == 1))
                    trial["additional_full"] = int(trial["full_matches"] >
                        max(1,sum(bool(spec["mask_initial"] & (1 << i)) for i,v in enumerate(rewards.levels) if v == 2)))
                averages = {k:mean(trial[k] for trial in trials) for k in trials[0] if k != "trajectory_action_ids"}
                successes = [t["length"] for t in trials if t["success"]]
                total = sparse-averages["sparse_reward"]
                task_lo,task_hi = map(lambda x:float(F(x)),spec["task_range"])
                tracked.append(dict(
                    interactions=interactions,completed_episodes=episodes,
                    incomplete_episode_actions=state.elapsed,cumulative_train_regret=train_regret,
                    average_train_regret=train_regret/episodes if episodes else None,
                    cumulative_original_regret=task_regret,
                    average_original_regret=task_regret/episodes if episodes else None,
                    training_seconds=elapsed,q_states=len(table),worker_peak_mib=peak_bytes()/1024**2,
                    successful_length=mean(successes) if successes else None,
                    shaped_gap=optimum-averages["discounted_return"],task_regret=total,
                    learning_deviation=[total-task_hi,total-task_lo],trials=trials,**averages))
                started = perf_counter()
            if interactions == checkpoints[-1]:
                break
            epsilon = 1.0 - 0.95*min(interactions/200_000,1.0)
            row = table.setdefault(state,list(ZERO))
            action = choose(row,rng,epsilon)
            transition = model.step(state,action)
            reward = rewards.evaluate(state,transition,condition)
            update_q(table,row,action,transition,reward,gamma,0.1)
            discounted += weight*reward.total
            weight *= gamma
            if transition.terminated or transition.truncated:
                train_regret += optimum-discounted
                task_regret += sparse-transition.sparse
                episodes += 1
                discounted,weight = 0.0,1.0
                state = binding.initial
            else:
                state = transition.state
        if save_state and not extend:
            with statefile.with_suffix(".tmp").open("wb") as stream:
                pickle.dump((table,state,rng.getstate(),erng.getstate(),elapsed,episodes,discounted,weight,
                             train_regret,task_regret),stream,protocol=5)
            statefile.with_suffix(".tmp").replace(statefile)
    atomic_json(target,dict(spec=spec,seed=seed,checkpoints=tracked))
    return target.name


def execute(specs, folder, workers, extend=False, seeds=range(10)):
    tasks = [(spec,seed,folder,extend) for spec in specs for seed in seeds]
    start = perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(run,task) for task in tasks]
        for i,future in enumerate(as_completed(futures),1):
            future.result()
            if i % 25 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} runs ready",flush=True)
    return dict(runs=len(tasks),wall_seconds=perf_counter()-start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--stage",choices=("primary","coefficients","diagnostic","all"),default="all")
    args = parser.parse_args()
    folder = args.output
    for name in ("runs","resume","diagnostic"):
        (folder/name).mkdir(parents=True,exist_ok=True)
    primary,extras,transitions = build_jobs()
    atomic_json(folder/"manifest.json",dict(primary=primary,extras=extras,transitions=transitions,
        workers=args.workers,training_seeds=list(range(10)),evaluation_rng_offset=100_000,
        horizon=49,checkpoints=CHECKPOINTS,eval_trials=TRIALS,alpha=0.1,
        epsilon_start=1,epsilon_end=0.05,epsilon_anneal_interactions=200_000,
        optimality_tolerance=TOL,python=os.sys.version))
    if args.stage in ("primary","all"):
        atomic_json(folder/"primary_timing.json",execute(primary,folder,args.workers))
    if args.stage in ("coefficients","all"):
        atomic_json(folder/"coefficients_timing.json",execute(extras,folder,args.workers))
    if args.stage in ("diagnostic","all"):
        selected = []
        for spec in primary:
            if spec["label"]!="semantic_strong" or spec["room"] not in (0,2,9) or spec["gamma"]!="1":
                continue
            means = [json.loads((folder/"runs"/f'{spec["key"]}_s{seed}.json').read_text())["checkpoints"][-1]["shaped_gap"]
                     for seed in range(3)]
            if mean(means)>0.10:
                selected.append(spec)
        atomic_json(folder/"diagnostic_selection.json",dict(specs=selected,seeds=[0,1,2],
                    mean_gap_threshold=0.10,candidate_rooms=[0,2,9],gamma="1"))
        atomic_json(folder/"diagnostic_timing.json",execute(selected,folder,args.workers,True,range(3)))


if __name__ == "__main__":
    main()
