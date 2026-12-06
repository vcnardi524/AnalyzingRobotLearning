"""Matched-interaction Q-learning budget pilot on CPU."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from fractions import Fraction
import json
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

import gymnasium as gym

from inspect_room import ENV_ID
from .model import MiniGridRoom, Model
from .profile import peak_bytes
from .q_learning import ZERO, choose, episode, update_q
from .rewards import Condition, Rewards

ROOMS = (0,1,2,4,9)
SETTINGS = (("SPARSE","sparse","1"),("DISTANCE","distance","1"),
            ("SEMANTIC_STRONG","semantic_strong","1"),("SEMANTIC_STRONG","semantic_strong","19/20"))
LEARNING_SEEDS = (0,1)
CHECKPOINTS = (0,50_000,200_000,1_000_000)
ANNEAL = 200_000
TRIALS = 32


def run_job(job):
    room_seed,setting,seed,source = job
    name,label,gamma_key = setting
    gamma = float(Fraction(gamma_key))
    condition = Condition[name]
    reference = json.loads((source/f"room_{room_seed}.json").read_text())
    optimal = float(Fraction(reference["conditions"][f"{gamma_key}:{label}"]["value"]))
    sparse = float(Fraction(reference["conditions"]["1:sparse"]["value"]))
    meta = dict(room=room_seed,condition=name,gamma=gamma,learning_seed=seed)
    summaries, trials = [], []
    with gym.make(ENV_ID,max_episode_steps=49) as env:
        env.reset(seed=room_seed)
        bound = MiniGridRoom(env)
        model = Model(bound.metadata)
        rewards = Rewards(model,bound.initial)
        train_rng,eval_rng = Random(seed),Random(100_000+seed)
        table = {}
        state = bound.initial
        elapsed_training = 0.0
        completed_episodes = 0
        started = perf_counter()
        for interactions in range(CHECKPOINTS[-1]+1):
            if interactions in CHECKPOINTS:
                elapsed_training += perf_counter()-started
                evaluated = [episode(model,rewards,bound.initial,condition,gamma,table,eval_rng,
                                     encounter_counts=True,save_trajectory=True) for _ in range(TRIALS)]
                trials.extend(dict(**meta,interactions=interactions,trial=i,**row)
                              for i,row in enumerate(evaluated))
                average = {k:mean(row[k] for row in evaluated) for k in evaluated[0]
                           if k != "trajectory_action_ids"}
                lengths = [row["length"] for row in evaluated if row["success"]]
                summaries.append(dict(**meta,interactions=interactions,q_states=len(table),
                                      training_seconds=elapsed_training,episodes=completed_episodes,
                                      worker_peak_mib=peak_bytes()/1024**2,
                                      successful_length=mean(lengths) if lengths else None,
                                      task_regret=sparse-average["sparse_reward"],
                                      shaped_gap=optimal-average["discounted_return"],**average))
                started = perf_counter()
            if interactions == CHECKPOINTS[-1]:
                break
            epsilon = 1.0 - 0.95 * min(interactions/ANNEAL,1.0)
            row = table.setdefault(state,list(ZERO))
            action = choose(row,train_rng,epsilon)
            transition = model.step(state,action)
            reward = rewards.evaluate(state,transition,condition)
            update_q(table,row,action,transition,reward,gamma,0.1)
            if transition.terminated or transition.truncated:
                completed_episodes += 1
                state = bound.initial
            else:
                state = transition.state
    return summaries,trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--source",type=Path,default=Path("artifacts/exact_optima"))
    parser.add_argument("--output",type=Path,default=Path("artifacts/phase5_budget"))
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    tasks = [(room,setting,seed,args.source) for room in ROOMS for setting in SETTINGS
             for seed in LEARNING_SEEDS]
    start = perf_counter()
    with (ProcessPoolExecutor(args.workers) as pool,
          (args.output/"checkpoints.csv").open("w",newline="") as summaries,
          (args.output/"evaluation_trials.csv").open("w",newline="") as trials):
        writers = None
        for number,(checkpoints,evaluations) in enumerate(pool.map(run_job,tasks),1):
            if writers is None:
                writers = [csv.DictWriter(file,rows[0]) for file,rows in
                           ((summaries,checkpoints),(trials,evaluations))]
                for writer in writers:
                    writer.writeheader()
            for writer,rows in zip(writers,(checkpoints,evaluations),strict=True):
                writer.writerows(rows)
            print(f"Pilot run {number}/{len(tasks)} complete",flush=True)
    config = dict(rooms=ROOMS,settings=SETTINGS,learning_seeds=LEARNING_SEEDS,
                  checkpoints=CHECKPOINTS,anneal_interactions=ANNEAL,epsilon_start=1,
                  epsilon_end=0.05,alpha=0.1,eval_trials=TRIALS,eval_seed_offset=100_000,
                  workers=args.workers,horizon=49,wall_seconds=perf_counter()-start)
    (args.output/"config.json").write_text(json.dumps(config,indent=2)+"\n")


if __name__ == "__main__":
    main()
