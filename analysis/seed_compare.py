"""Reward effect vs seed effect: linear CKA between models from DIFFERENT probing runs on the same inputs.

    python -m analysis.seed_compare [--runs initial:80,seed1:64] [--out results/probing/seed_compare.json]

Each probing run (results/probing/<tag>, written by analysis.run) holds hidden states for one training
seed. Its states.jsonl must be identical across runs (same probe seeds + rng), which is checked. For
the last checkpoint of each run this compares, per layer:
  same reward, different seed   (distance_s0 vs distance_s1, semantic_s0 vs semantic_s1)
  different reward, same seed   (distance vs semantic within each seed)
  different reward and seed
If "same reward, different seed" is about as dissimilar as "different reward", single runs cannot
attribute representation differences to the reward.
"""

from __future__ import annotations

import argparse
import filecmp
import itertools
import json
import os

import numpy as np

from analysis.probes import linear_cka


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="initial:80,seed1:64", help="tag:final_iteration per training seed")
    p.add_argument("--out", default="results/probing/seed_compare.json")
    p.add_argument("--device", default="cpu")
    a = p.parse_args(argv)
    runs = [(t, int(i)) for t, i in (r.split(":") for r in a.runs.split(","))]
    first = os.path.join("results/probing", runs[0][0], "states.jsonl")
    for tag, _ in runs[1:]:
        if not filecmp.cmp(first, os.path.join("results/probing", tag, "states.jsonl"), shallow=False):
            raise SystemExit(f"probe states differ between {runs[0][0]} and {tag}; CKA across runs needs identical inputs")
    models = {f"{reward}_s{k}": (tag, f"{reward}_{it}") for k, (tag, it) in enumerate(runs) for reward in ("distance", "semantic")}

    def load(m):
        tag, name = models[m]
        return np.load(os.path.join("results/probing", tag, "hidden", f"{name}.npy"), mmap_mode="r")

    n_layers = load(next(iter(models))).shape[1]
    out = {"runs": runs, "models": models, "n_layers": n_layers, "cka": {}, "kind": {}}
    for x, y in itertools.combinations(models, 2):
        rx, sx = x.split("_")
        ry, sy = y.split("_")
        kind = ("same reward, different seed" if rx == ry else
                "different reward, same seed" if sx == sy else "different reward and seed")
        X, Y = load(x), load(y)
        out["cka"][f"{x}|{y}"] = [linear_cka(np.asarray(X[:, layer]), np.asarray(Y[:, layer]), a.device)
                                  for layer in range(n_layers)]
        out["kind"][f"{x}|{y}"] = kind
        print(f"{x:12s} vs {y:12s} ({kind:28s}) layers 18+: {np.mean(out['cka'][f'{x}|{y}'][18:]):.3f}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
