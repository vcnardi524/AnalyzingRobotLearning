"""Reward effect vs seed effect: linear CKA between models from DIFFERENT probing runs on the same inputs.
Analysis mode "seed_compare" (analysis/__main__.py); writes <out>/seed_compare.json.

Each probe run directory (sources, e.g. "results/probing/initial:80") holds hidden states for one training
seed. Its states.jsonl must be identical across runs (same probe seeds + rng), which is checked. For
the last checkpoint of each run this compares, per layer:
  same reward, different seed   (distance_s0 vs distance_s1, semantic_s0 vs semantic_s1)
  different reward, same seed   (distance vs semantic within each seed)
  different reward and seed
  trained vs base               (every model vs the untrained model; the only comparison with one reward,
                                 e.g. the partial-view runs)
If "same reward, different seed" is about as dissimilar as "different reward", single runs cannot
attribute representation differences to the reward.
"""

from __future__ import annotations

import filecmp
import itertools
import json
import os

import numpy as np

from analysis.probes import linear_cka


def run(sources: list[str], out: str, device: str = "cpu") -> str:
    """sources: "<probe run dir>:<final iteration>" per training seed. Returns the path of the JSON."""
    os.makedirs(out, exist_ok=True)
    out_json = os.path.join(out, "seed_compare.json")
    if os.path.exists(out_json):
        raise SystemExit(f"{out_json} exists; results are never overwritten")
    runs = [(d, int(i)) for d, _, i in (s.rpartition(":") for s in sources)]
    first = os.path.join(runs[0][0], "states.jsonl")
    for d, _ in runs[1:]:
        if not filecmp.cmp(first, os.path.join(d, "states.jsonl"), shallow=False):
            raise SystemExit(f"probe states differ between {runs[0][0]} and {d}; CKA across runs needs identical inputs")
    rewards = json.load(open(os.path.join(runs[0][0], "results.json"))).get("rewards", ["distance", "semantic"])
    models = {f"{reward}_s{k}": (d, f"{reward}_{it}") for k, (d, it) in enumerate(runs) for reward in rewards}

    def load(m):
        d, name = models[m]
        return np.load(os.path.join(d, "hidden", f"{name}.npy"), mmap_mode="r")

    n_layers = load(next(iter(models))).shape[1]
    res = {"runs": runs, "rewards": rewards, "models": models, "n_layers": n_layers, "cka": {}, "kind": {}}
    if os.path.exists(os.path.join(runs[0][0], "hidden", "base.npy")):  # every model vs the shared base model
        base = np.load(os.path.join(runs[0][0], "hidden", "base.npy"), mmap_mode="r")
        for m in models:
            X = load(m)
            res["cka"][f"base|{m}"] = [linear_cka(np.asarray(base[:, layer]), np.asarray(X[:, layer]), device)
                                       for layer in range(n_layers)]
            res["kind"][f"base|{m}"] = "trained vs base"
            print(f"{'base':12s} vs {m:12s} ({'trained vs base':28s}) layers 18+: {np.mean(res['cka'][f'base|{m}'][18:]):.3f}",
                  flush=True)
    for x, y in itertools.combinations(models, 2):
        rx, sx = x.split("_")
        ry, sy = y.split("_")
        kind = ("same reward, different seed" if rx == ry else
                "different reward, same seed" if sx == sy else "different reward and seed")
        X, Y = load(x), load(y)
        res["cka"][f"{x}|{y}"] = [linear_cka(np.asarray(X[:, layer]), np.asarray(Y[:, layer]), device)
                                  for layer in range(n_layers)]
        res["kind"][f"{x}|{y}"] = kind
        print(f"{x:12s} vs {y:12s} ({kind:28s}) layers 18+: {np.mean(res['cka'][f'{x}|{y}'][18:]):.3f}", flush=True)
    json.dump(res, open(out_json, "w"), indent=1)
    print("wrote", out_json)
    return out_json
