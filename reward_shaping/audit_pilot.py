"""Re-run the Phase 3 semantic pilot with deterministic trajectory/Q digests."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean
from struct import pack

import gymnasium as gym

from inspect_room import ENV_ID
from .model import MiniGridRoom, Model
from .q_learning import episode
from .rewards import Condition, Rewards


def trace(model, rewards, initial, condition, gamma, seed, episodes, original, evaluations):
    actions, states, streams, q_values, rankings, ties = [sha256() for _ in range(6)]
    training_rng, evaluation_rng = Random(seed), Random(100_000+seed)
    table = {}
    interactions = 0
    max_error = 0.0
    max_reward_error = 0.0
    positive_bootstraps = 0
    coefficient = condition.value[1]

    def observe(state, action, reward, row, future, updated, done):
        nonlocal max_error, max_reward_error, positive_bootstraps
        actions.update(bytes((action,)))
        physical = state.physical
        states.update(pack("!9b",physical.cell,physical.direction,*physical.positions,
                           state.faced,state.elapsed))
        streams.update(pack("!3d",reward.sparse,reward.shaping,reward.total))
        q_values.update(pack("!7d",*row,future,updated))
        rank = tuple(sum(v < x for v in row) for x in row)
        rankings.update(bytes(rank))
        ties.update(bytes((sum(1 << i for i,v in enumerate(row) if v == max(row)),)))
        target = reward.total + gamma * future
        expected = 0.9 * row[action] + 0.1 * target
        max_error = max(max_error,abs(updated-expected))
        turn = model.step(state,action)
        # Reconstruct event rewards independently from the observed face and actions.
        event = 0.0
        if not turn.terminated:
            new = turn.state.faced & ~state.faced
            event += sum((0,0.1,0.3)[level] for i,level in enumerate(rewards.levels)
                         if new & (1 << i))
            if turn.move.picked is not None:
                event += (-0.3,-0.15,0)[rewards.levels[turn.move.picked]]
            if turn.move.dropped is not None:
                event += 0.15
        max_reward_error = max(max_reward_error,abs(reward.shaping-coefficient*event))
        assert not done or future == 0
        positive_bootstraps += future != 0

    checkpoints = {}
    for number in range(episodes+1):
        if number:
            epsilon = 1.0 + ((number-1)/max(episodes-1,1))*(0.05-1.0)
            current = episode(model,rewards,initial,condition,gamma,table,training_rng,
                              epsilon,0.1,observe)
            interactions += current["length"]
            archived = original[number]
            assert int(archived["interactions"]) == interactions
            assert int(archived["q_states"]) == len(table)
            assert float(archived["discounted_return"]) == current["discounted_return"]
            assert float(archived["epsilon"]) == epsilon
        if number in evaluations:
            before = training_rng.getstate()
            outcomes = [episode(model,rewards,initial,condition,gamma,table,evaluation_rng)
                        for _ in range(32)]
            success = mean(row["success"] for row in outcomes)
            assert success == float(evaluations[number]["success"])
            assert before == training_rng.getstate()
            checkpoints[number] = dict(interactions=interactions,q_states=len(table),success=success)
    digests = dict(actions=actions.hexdigest(), states=states.hexdigest(), rewards=streams.hexdigest(),
                   q_trace=q_values.hexdigest(), rankings=rankings.hexdigest(), greedy_ties=ties.hexdigest())
    return dict(**digests, checkpoints=checkpoints, max_update_error=max_error,
                max_reward_error=max_reward_error, nonzero_bootstraps=positive_bootstraps), table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path("artifacts/phase3"))
    parser.add_argument("--output",type=Path,default=Path("artifacts/phase3/audit.json"))
    args = parser.parse_args()
    config = json.loads((args.source/"pilot_config.json").read_text())
    episodes = config["episodes"]
    train = list(csv.DictReader((args.source/"pilot_training.csv").open()))
    eval_rows = list(csv.DictReader((args.source/"pilot_evaluation.csv").open()))
    out = dict(config=config,runs={}, comparisons={})
    tables = {}
    with gym.make(ENV_ID,max_episode_steps=49) as env:
        env.reset(seed=0)
        binding = MiniGridRoom(env)
        for gamma in (1.,0.95):
            for condition in (Condition.SEMANTIC,Condition.SEMANTIC_STRONG):
                for seed in config["learning_seeds"]:
                    def select(rows):
                        return {int(row["episode"]):row for row in rows
                                if (row["condition"],float(row["gamma"]),int(row["learning_seed"]))
                                == (condition.name,gamma,seed)}
                    model = Model(binding.metadata)
                    rewards = Rewards(model,binding.initial)
                    key = gamma,condition.name,seed
                    record, tables[key] = trace(model,rewards,binding.initial,condition,gamma,seed,
                                                episodes,select(train),select(eval_rows))
                    out["runs"][str(key)] = record
        for seed in config["learning_seeds"]:
            for label,left,right,scale in [
                ("coefficient_1", (1., "SEMANTIC"),(1.,"SEMANTIC_STRONG"),4),
                ("coefficient_095", (0.95,"SEMANTIC"),(0.95,"SEMANTIC_STRONG"),4),
                ("discount_standard", (1.,"SEMANTIC"),(0.95,"SEMANTIC"),1),
                ("discount_strong", (1.,"SEMANTIC_STRONG"),(0.95,"SEMANTIC_STRONG"),1),
            ]:
                left,right = (*left,seed),(*right,seed)
                a,b = out["runs"][str(left)],out["runs"][str(right)]
                table_a,table_b = tables[left],tables[right]
                common = table_a.keys() & table_b.keys()
                differs = [max(abs(y-scale*x) for x,y in zip(table_a[state],table_b[state],strict=True))
                           for state in common]
                out["comparisons"][f"{label}:{seed}"] = dict(
                    **{f"same_{key}":a[key] == b[key] for key in
                       ("actions","states","rewards","q_trace","rankings","greedy_ties","checkpoints")},
                    same_q_keys=table_a.keys()==table_b.keys(), common_q_states=len(common),
                    scale=scale, max_scaled_q_difference=max(differs), differing_q_rows=sum(x>1e-12 for x in differs))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(out,indent=2)+"\n")


if __name__ == "__main__":
    main()
