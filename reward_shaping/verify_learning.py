"""Replay a stratified sample of Phase 6 evaluation trajectories in MiniGrid."""
import argparse
from fractions import Fraction as F
import csv
import json
from pathlib import Path
from random import Random

import gymnasium as gym

from inspect_room import ENV_ID
from .full_learning import OUTPUT, Semantic, TOL
from .model import Action, MiniGridRoom, Model
from .rewards import Condition, Rewards


def verify(folder, pilot_checkpoints=None):
    manifest = json.loads((folder/"manifest.json").read_text())
    rng = Random(903120)
    validated = []
    for spec in manifest["primary"]+manifest["extras"]:
        gamma = float(F(spec["gamma"]))
        condition = (Semantic(("semantic",float(F(spec["c"])))) if spec["label"] == "coefficient"
                     else Condition[spec["label"].upper()])
        seed = rng.randrange(10)
        run = json.loads((folder/"runs"/f'{spec["key"]}_s{seed}.json').read_text())
        with gym.make(ENV_ID,max_episode_steps=49) as env:
            env.reset(seed=spec["room"])
            binding = MiniGridRoom(env)
            model = Model(binding.metadata)
            rewards = Rewards(model,binding.initial)
            for checkpoint in (run["checkpoints"][1],run["checkpoints"][-1]):
                trial_id = rng.randrange(len(checkpoint["trials"]))
                trial = checkpoint["trials"][trial_id]
                binding.restore(binding.initial)
                state = binding.initial
                total = discounted = 0.0
                outcome = False
                for i,char in enumerate(trial["trajectory_action_ids"]):
                    action = Action(int(char))
                    trans = model.step(state,action)
                    reward = rewards.evaluate(state,trans,condition)
                    _,sparse,terminated,truncated,_ = env.step(action)
                    faced = binding.front_object()
                    after = binding.capture(state.faced | (0 if faced is None else 1 << faced))
                    assert (trans.state,trans.sparse,trans.terminated,trans.truncated)==(
                        after,sparse,terminated,truncated)
                    total += reward.total
                    discounted += gamma**i*reward.total
                    state = trans.state
                    outcome = terminated
                    assert (terminated or truncated)==(i+1==trial["length"])
                assert abs(discounted-trial["discounted_return"])<=TOL
                assert abs(total-trial["episode_return"])<=TOL
                assert int(outcome)==trial["success"]
                validated.append(dict(key=spec["key"],seed=seed,time=checkpoint["interactions"],
                                      trial=trial_id,actions=trial["length"]))
    matches = 0
    if pilot_checkpoints is not None:
        with pilot_checkpoints.open() as source:
            budget_rows = list(csv.DictReader(source))
        primary = {(s["room"],s["label"],float(F(s["gamma"]))):s for s in manifest["primary"]}
        for row in budget_rows:
            spec = primary[int(row["room"]),row["condition"].lower(),float(row["gamma"])]
            run = json.loads((folder/"runs"/f'{spec["key"]}_s{row["learning_seed"]}.json').read_text())
            checkpoint = next(p for p in run["checkpoints"] if p["interactions"] == int(row["interactions"]))
            assert checkpoint["q_states"] == int(row["q_states"])
            assert checkpoint["completed_episodes"] == int(row["episodes"])
            matches += 1
    (folder/"trajectory_verification.json").write_text(json.dumps(dict(
        rng=903120,records=validated,episodes=len(validated),
        steps=sum(r["actions"] for r in validated), matched_pilot_training_checkpoints=matches),indent=2)+"\n")
    print(f"Verified {len(validated)} replayed trajectories in MiniGrid")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    parser.add_argument("--pilot-checkpoints", type=Path)
    args = parser.parse_args()
    verify(args.folder, args.pilot_checkpoints)
