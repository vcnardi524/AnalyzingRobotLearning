"""Inputs for analysis/cka_matrix.py on the 7B full-view runs, from hidden states that are already saved.

    python -m analysis.cka_inputs_7b      # -> results/probing_7b_all/s{0..4}/{states.jsonl, hidden/, results.json}

The 7B hidden states are split over two probe roots: results/probing (iterations 4, 12, 32 and one late checkpoint)
and results/probing_fine (1, 2, 8, 16, 24). This links both into one directory per training seed and writes the
results.json that cka_matrix reads (reward -> GRPO run directory). Links only: nothing is copied or changed.
"""

from __future__ import annotations

import json
import os

OUT = "results/probing_7b_all"
SEEDS = {"s0": "initial", "s1": "seed1", "s2": "seed2", "s3": "seed3", "s4": "seed4"}


def main():
    if os.path.exists(OUT):
        raise SystemExit(f"{OUT} exists; results are never overwritten")
    ref = open("results/probing/initial/states.jsonl").read()
    for seed, tag in SEEDS.items():
        src = [f"results/probing/{tag}", f"results/probing_fine/{tag}"]
        for s in src:
            if open(f"{s}/states.jsonl").read() != ref:
                raise SystemExit(f"{s}: probe states differ from results/probing/initial")
        runs = {r: f"results/grpo/pickupdist_7b_{r}" + ("" if tag == "initial" else f"_{tag}")
                for r in ("distance", "semantic")}
        for d in runs.values():
            if not os.path.exists(f"{d}/metrics.jsonl"):
                raise SystemExit(f"{d}/metrics.jsonl is missing")
        dst = f"{OUT}/{seed}"
        os.makedirs(f"{dst}/hidden")
        os.symlink(os.path.abspath(f"{src[0]}/states.jsonl"), f"{dst}/states.jsonl")
        for s in src:
            for f in sorted(os.listdir(f"{s}/hidden")):
                if f.endswith(".npy") and not os.path.lexists(f"{dst}/hidden/{f}"):
                    os.symlink(os.path.realpath(f"{s}/hidden/{f}"), f"{dst}/hidden/{f}")
        json.dump({"runs": runs, "view": "full", "sources": src}, open(f"{dst}/results.json", "w"), indent=1)
        print(dst, len(os.listdir(f"{dst}/hidden")), "models")


if __name__ == "__main__":
    main()
