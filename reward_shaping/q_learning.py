"""Sparse tabular Q-learning on one fixed, validated PickupDist room."""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

import gymnasium as gym

from inspect_room import ENV_ID, EXTERNAL_CAP, SEED
from .model import Action, MiniGridRoom, Model
from .rewards import Condition, Rewards

ACTIONS = tuple(Action)
ZERO = (0.0,) * len(ACTIONS)


@dataclass(frozen=True, slots=True)
class Pilot:
    episodes: int
    learning_rate: float = 0.1
    initial_epsilon: float = 1.0
    min_epsilon: float = 0.05
    evaluation_trials: int = 32


def choose(row, rng, epsilon):
    if epsilon and rng.random() < epsilon:
        return rng.choice(ACTIONS)
    best = max(row)
    return rng.choice([action for action in ACTIONS if row[action] == best])


def update_q(table, row, action, transition, reward, gamma, rate):
    done = transition.terminated or transition.truncated
    continuation = 0.0 if done else max(table.get(transition.state, ZERO))
    row[action] += rate * (reward.total + gamma * continuation - row[action])
    return continuation


def episode(model, rewards, initial, condition, gamma, table, rng, epsilon=0.0, rate=None, observer=None, encounter_counts=False, save_trajectory=False):
    state = initial
    discounted = undiscounted = 0.0
    wrong_pickups = wrong_drops = 0
    weight = 1.0
    trajectory = [] if save_trajectory else None
    while True:
        row = table.get(state, ZERO) if rate is None else table.setdefault(state, list(ZERO))
        action = choose(row, rng, epsilon)
        if trajectory is not None:
            trajectory.append(str(action.value))
        transition = model.step(state, action)
        reward = rewards.evaluate(state, transition, condition)
        done = transition.terminated or transition.truncated
        if rate is not None:
            before = tuple(row) if observer is not None else None
            continuation = update_q(table, row, action, transition, reward, gamma, rate)
        if observer is not None and rate is not None:
            observer(state, action, reward, before, continuation, row[action], done)
        discounted += weight * reward.total
        undiscounted += reward.total
        weight *= gamma
        wrong_pickups += (transition.move.picked is not None
                          and rewards.levels[transition.move.picked] < 2)
        wrong_drops += (transition.move.dropped is not None
                        and rewards.levels[transition.move.dropped] < 2)
        state = transition.state
        if done:
            distractors = sum(bool(state.faced & (1 << index))
                              for index in range(len(rewards.levels))
                              if index not in model.room.targets)
            result = dict(success=int(transition.success), length=state.elapsed,
                        discounted_return=discounted, episode_return=undiscounted,
                        sparse_reward=transition.sparse, distractors_faced=distractors,
                        wrong_pickups=wrong_pickups, wrong_drops=wrong_drops)
            if encounter_counts:
                for level, key in ((1, "partial_matches"), (2, "full_matches")):
                    result[key] = sum(bool(state.faced & (1 << index))
                                      for index, match in enumerate(rewards.levels) if match == level)
            if trajectory is not None:
                result["trajectory_action_ids"] = "".join(trajectory)
            return result


def run_pilot(model, rewards, initial, condition, gamma, seed, config, optimum,
              training_writer, evaluation_writer, trials_writer):
    training_rng = Random(seed)
    evaluation_rng = Random(100_000 + seed)
    table = {}
    interactions = 0
    first_success = None
    started = perf_counter()
    identity = dict(condition=condition.name, gamma=gamma, learning_seed=seed)
    checkpoints = {0, min(100, config.episodes), min(300, config.episodes), config.episodes}
    for number in range(config.episodes + 1):
        if number:
            progress = (number - 1) / max(config.episodes - 1, 1)
            epsilon = config.initial_epsilon + progress * (config.min_epsilon - config.initial_epsilon)
            result = episode(model, rewards, initial, condition, gamma, table, training_rng,
                             epsilon, config.learning_rate)
            interactions += result["length"]
            if result["success"] and first_success is None:
                first_success = interactions
            training_writer.writerow(dict(**identity, episode=number, interactions=interactions,
                                          epsilon=epsilon, q_states=len(table), **result))
        if number in checkpoints:
            trials = []
            for trial in range(config.evaluation_trials):
                outcome = episode(model, rewards, initial, condition, gamma, table, evaluation_rng)
                trials.append(outcome)
                trials_writer.writerow(dict(**identity, episode=number, trial=trial,
                                            training_interactions=interactions, **outcome))
            summary = {metric: mean(trial[metric] for trial in trials) for metric in trials[0]}
            lengths = [trial["length"] for trial in trials if trial["success"]]
            evaluation_writer.writerow(dict(
                **identity, episode=number, interactions=interactions, q_states=len(table),
                first_training_success_interactions=first_success,
                successful_length=mean(lengths) if lengths else None,
                optimality_gap=None if optimum is None else optimum - summary["discounted_return"],
                seconds=perf_counter() - started, **summary,
            ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase3"))
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    config = Pilot(args.episodes)
    seeds = (0, 1, 2)
    exact_file = args.output / "exact_results.json"
    exact = json.loads(exact_file.read_text())["results"] if exact_file.exists() else {}
    metrics = ["success", "length", "discounted_return", "episode_return", "sparse_reward",
               "distractors_faced", "wrong_pickups", "wrong_drops"]
    identifiers = ["condition", "gamma", "learning_seed", "episode"]
    from dataclasses import asdict

    (args.output / "pilot_config.json").write_text(json.dumps(dict(
        environment=ENV_ID, room_seed=SEED, learning_seeds=seeds,
        evaluation_seed_offset=100_000, discounts=[1, 0.95],
        conditions=[condition.name for condition in Condition], external_cap=EXTERNAL_CAP,
        epsilon_schedule="linear over training episodes", **asdict(config),
    ), indent=2) + "\n")
    with (
        gym.make(ENV_ID, max_episode_steps=EXTERNAL_CAP) as env,
        (args.output / "pilot_training.csv").open("w", newline="") as training,
        (args.output / "pilot_evaluation.csv").open("w", newline="") as evaluation,
        (args.output / "pilot_evaluation_trials.csv").open("w", newline="") as trials,
    ):
        env.reset(seed=SEED)
        room = MiniGridRoom(env, EXTERNAL_CAP)
        train_writer = csv.DictWriter(training, identifiers + ["interactions", "epsilon", "q_states"] + metrics)
        eval_writer = csv.DictWriter(evaluation, identifiers + [
            "interactions", "q_states", "first_training_success_interactions", "successful_length",
            "optimality_gap", "seconds",
        ] + metrics)
        trial_writer = csv.DictWriter(trials, identifiers + ["trial", "training_interactions"] + metrics)
        for writer in (train_writer, eval_writer, trial_writer):
            writer.writeheader()
        for gamma in (1.0, 0.95):
            for condition in Condition:
                reference = exact.get(f"{condition.name}:{gamma}", {})
                optimum = reference.get("discounted_return") if reference.get("exact") else None
                for seed in seeds:
                    model = Model(room.metadata)
                    rewards = Rewards(model, room.initial)
                    run_pilot(model, rewards, room.initial, condition, gamma, seed, config,
                              optimum, train_writer, eval_writer, trial_writer)
                print(f"Completed {condition.name} gamma={gamma}", flush=True)


if __name__ == "__main__":
    main()
