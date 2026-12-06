"""Bounded seed-0 reachability profiling. No value backups are performed."""

import argparse
import csv
import json
import resource
import sys
from pathlib import Path
from time import perf_counter

import gymnasium as gym

from inspect_room import ENV_ID, EXTERNAL_CAP, SEED
from .model import Action, MiniGridRoom, Model


def peak_bytes():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else rss * 1024


def enumerate_layers(model, initial, depth, seconds, memory_mib):
    start = perf_counter()
    memory_limit = memory_mib * 1024**2
    current = {(initial.physical, initial.faced)}
    rows = [{
        "depth": 0, "physical": 1, "augmented": 1, "state_time": 1, "cumulative_state_time": 1,
        "terminal": 0, "truncated": 0, "transitions": 0, "cumulative_transitions": 0,
        "seconds": 0.0, "peak_mib": peak_bytes() / 1024**2, "cache_entries": 0,
    }]
    if peak_bytes() >= memory_limit:
        return rows, "memory limit"
    for elapsed in range(1, depth + 1):
        following = set()
        terminal = set()
        truncated = set()
        transitions = 0
        for index, (physical, faced) in enumerate(current):
            if index % 256 == 0:
                if perf_counter() - start >= seconds:
                    return rows, "runtime limit"
                if peak_bytes() >= memory_limit:
                    return rows, "memory limit"
            for action in Action:
                move = model.move(physical, action)
                successor = move.physical, faced | move.facing
                if move.terminated:
                    terminal.add(successor)
                if elapsed >= model.room.horizon:
                    truncated.add(successor)
                elif not move.terminated:
                    following.add(successor)
                transitions += 1
        layer = following | terminal | truncated
        physical_count = len({physical for physical, _ in layer})
        if peak_bytes() >= memory_limit:
            return rows, "memory limit"
        if perf_counter() - start >= seconds:
            return rows, "runtime limit"
        rows.append({
            "depth": elapsed, "physical": physical_count, "augmented": len(layer),
            "state_time": len(layer), "cumulative_state_time": rows[-1]["cumulative_state_time"] + len(layer),
            "terminal": len(terminal), "truncated": len(truncated), "transitions": transitions,
            "cumulative_transitions": rows[-1]["cumulative_transitions"] + transitions,
            "seconds": perf_counter() - start, "peak_mib": peak_bytes() / 1024**2,
            "cache_entries": model.move.cache_info().currsize,
        })
        current = following
        if not current:
            break
    return rows, "requested depth completed" if rows[-1]["depth"] == depth else "frontier exhausted"


def save_plot(rows, output):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
    depths = [row["depth"] for row in rows]
    for key, label in (("physical", "Physical states per depth"),
                       ("augmented", "States with facing history per depth"),
                       ("cumulative_state_time", "Cumulative state-time entries")):
        ax.semilogy(depths, [row[key] for row in rows], marker=".", label=label)
    ax.set(xlabel="Elapsed actions", ylabel="Unique entries (log scale)",
           title="BabyAI PickupDist · seed 0")
    ax.legend()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, choices=range(1, 21), default=20, metavar="1–20")
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--memory-mib", type=float, default=512)
    parser.add_argument("--cache-size", type=int, default=100_000)
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase2"))
    args = parser.parse_args()
    if args.seconds <= 0 or args.memory_mib <= 0 or args.cache_size < 0:
        parser.error("Resource limits must be positive and cache size nonnegative")
    args.output.mkdir(parents=True, exist_ok=True)
    with gym.make(ENV_ID, max_episode_steps=EXTERNAL_CAP) as env:
        env.reset(seed=SEED)
        binding = MiniGridRoom(env, EXTERNAL_CAP)
        model = Model(binding.metadata, args.cache_size)
        rows, reason = enumerate_layers(model, binding.initial, args.depth, args.seconds, args.memory_mib)
    with (args.output / "reachable.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    cache = model.move.cache_info()
    metadata = {
        "environment": ENV_ID, "seed": SEED, "external_cap": EXTERNAL_CAP,
        "requested_depth": args.depth, "last_completed_depth": rows[-1]["depth"],
        "seconds_limit": args.seconds, "memory_limit_mib": args.memory_mib,
        "cache": cache._asdict(), "stop_reason": reason,
    }
    (args.output / "profile_config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    save_plot(rows, args.output / "reachable.png")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
