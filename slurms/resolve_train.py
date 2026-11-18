#!/usr/bin/env python3
"""Validate a GRPO config and print shell assignments for train.sh. Standard library only.

    resolve_train.py <configs/grpo/name.json>     -> NAME=value lines (eval'd by train.sh)

Refuses (exit 1) anything that would be unsafe or wasteful on a shared node: no typed GPU, more
than one GPU, a --mem request, or no time limit.
"""
import re
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root (train.sh uses python -I)
from runner.config import ConfigError  # noqa: E402
from training.config import load  # noqa: E402

MARGIN_H = 0.5  # stop this long before the Slurm limit, so checkpoints are written before a kill


def time_to_hours(t: str) -> float:
    """Slurm time formats: MM, MM:SS, HH:MM:SS, D-HH, D-HH:MM, D-HH:MM:SS."""
    days = 0
    if "-" in t:
        d, t = t.split("-", 1)
        days = int(d)
        parts = [int(x) for x in t.split(":")] + [0, 0]
        h, m, s = parts[:3]
    else:
        parts = [int(x) for x in t.split(":")]
        h, m, s = {1: (0, parts[0], 0), 2: (0, parts[0], parts[1]), 3: tuple(parts)}[len(parts)]
    return days * 24 + h + m / 60 + s / 3600


def gpu_min_gb(gpu_type: str) -> int:
    """Expected memory of the requested GPU type, so the job can check it got what it asked for."""
    # GRES names are in GB, torch reports GiB: a "35gb" MIG slice shows 32.5 GiB, "71gb" 69.8 GiB, a full
    # H200 140 GiB. Require 90% of the nominal size: catches a wrong/smaller slice, tolerates the units.
    m = re.search(r"(\d+)gb", gpu_type)
    if m:
        return int(int(m.group(1)) * 0.9)
    return {"h200": 125}.get(gpu_type, 0)


def main(argv):
    if len(argv) != 2:
        sys.exit(__doc__)
    try:
        model, env, grpo, slurm, seed, raw = load(argv[1])
    except ConfigError as e:
        sys.exit(str(e))
    problems = []
    if slurm.gpus != 1:
        problems.append("slurm.gpus must be 1 (training uses one GPU)")
    if not slurm.gpu_type:
        problems.append('slurm.gpu_type must name the GPU type (e.g. "h200-3g.71gb"), so the job cannot '
                        "land on whatever card is free")
    if slurm.mem:
        problems.append("slurm.mem must be null on styx (the node advertises 1 MB; --mem is rejected)")
    try:
        hours = time_to_hours(slurm.time)
    except (ValueError, KeyError):
        hours = 0
        problems.append(f"slurm.time {slurm.time!r} is not a Slurm time")
    if hours <= MARGIN_H:
        problems.append(f"slurm.time must be longer than {MARGIN_H} h")
    if problems:
        sys.exit(f"{argv[1]}:\n  - " + "\n  - ".join(problems))
    out = {
        "PARTITION": slurm.partition, "GPU_TYPE": slurm.gpu_type, "CPUS": str(slurm.cpus), "TIME": slurm.time,
        "TIME_BUDGET_H": f"{hours - MARGIN_H:.2f}", "MIN_GPU_GB": str(gpu_min_gb(slurm.gpu_type)),
        "MODEL": model.id, "SHAPING": grpo.shaping, "ITERATIONS": str(grpo.iterations),
        "DESCRIPTION": raw.get("description", ""),
    }
    print("\n".join(f"{k}={shlex.quote(v)}" for k, v in out.items()))


if __name__ == "__main__":
    main(sys.argv)
