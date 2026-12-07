"""Re-probe SAVED hidden states (no model needed): all concepts incl. the harder semantic ones, plus
paired cluster-bootstrap tests between models. Analysis mode "reprobe" (analysis/__main__.py).

Reads <source>/states.jsonl and <source>/hidden/*.npy (written by a "probe" run) and writes
<out>/results_v2.json and <out>/probes_v2_*.png. The source run is never modified. Tests compare band-averaged probe scores
(default layers 19-28, where GRPO changed the representations most; see docs/probing.md) for:
  every checkpoint vs base, and every pair of rewards (distance_<it> vs semantic_<it>) at every iteration.
Works for full-view and partial-view probe runs (probe_data.with_all_labels picks the concepts).
"""

from __future__ import annotations

import glob
import itertools
import json
import os
import time

import numpy as np

from analysis import probe_data
from analysis.probes import paired_bootstrap, probe, seed_split
from runner.config import parse_seeds


def run(source: str, out: str, band: str = "19-28", device: str = "cuda", name: str = "v2") -> str:
    """Returns the path of the results JSON."""
    os.makedirs(out, exist_ok=True)
    out_json = os.path.join(out, f"results_{name}.json")
    if os.path.exists(out_json):
        raise SystemExit(f"{out_json} exists; results are never overwritten")
    t0 = time.time()

    states, concepts = probe_data.with_all_labels(probe_data.load(os.path.join(source, "states.jsonl")))
    hidden = {os.path.basename(f)[:-4]: np.load(f, mmap_mode="r") for f in sorted(glob.glob(os.path.join(source, "hidden", "*.npy")))}
    n_layers = next(iter(hidden.values())).shape[1]
    band = [layer for layer in parse_seeds(band) if layer < n_layers]
    seeds = np.array([s["seed"] for s in states])
    train, val, test = seed_split(seeds)
    print(f"{len(states)} states, {len(hidden)} checkpoints, {len(concepts)} concepts, band {band}", flush=True)

    scores, rows, ytest, groups = {}, {}, {}, {}
    for name, h in hidden.items():
        scores[name] = {}
        for c, meta in concepts.items():
            keep = np.array([s[c] is not None for s in states])
            y = [s[c] for s in states if s[c] is not None]
            res = [probe(np.asarray(h[keep, layer]), y, meta["kind"], meta.get("classes"), train[keep], val[keep],
                         test[keep], device=device, return_rows=True) for layer in range(n_layers)]
            rows[(name, c)] = np.stack([r.pop("rows") for r in res])
            if meta["kind"] == "regression":
                ytest[c] = res[0]["y_test"].astype(np.float64)
                for r in res:
                    r.pop("y_test")
            groups[c] = seeds[keep][test[keep]]
            scores[name][c] = res
        print(f"probed {name} ({time.time() - t0:.0f}s)", flush=True)

    its = sorted({int(k.split("_")[1]) for k in hidden if "_" in k})
    rewards = sorted({k.split("_")[0] for k in hidden if "_" in k}, key=lambda r: (r != "distance", r))
    pairs = [(f"{r}_{it}", "base") for r in rewards for it in its] + \
            [(f"{a}_{it}", f"{b}_{it}") for a, b in itertools.combinations(rewards, 2) for it in its]
    tests = {}
    for c, meta in concepts.items():
        for x, y_ in pairs:
            if x in hidden and y_ in hidden:
                tests[f"{c}|{x}-{y_}"] = paired_bootstrap(rows[(x, c)][band], rows[(y_, c)][band], groups[c],
                                                          meta["kind"], ytest.get(c))
    res = {"band": band, "n_states": len(states), "rewards": rewards, "concepts": concepts, "probes": scores, "tests": tests,
           "seconds": time.time() - t0}
    json.dump(res, open(out_json, "w"), indent=1)
    print(f"wrote {out_json}", flush=True)

    from analysis.plots import reprobe_plots

    for f in reprobe_plots(out_json):
        print("figure:", f)
    last = its[-1]
    print(f"\nband {band[0]}-{band[-1]} differences, 95% cluster-bootstrap CI (iteration {last}):")
    for c in concepts:
        line = []
        for x, y_ in [p for p in pairs if p[0].endswith(f"_{last}")]:
            t = tests.get(f"{c}|{x}-{y_}")
            if t:
                line.append(f"{x.split('_')[0][:4]}-{y_.split('_')[0][:4]} {t['diff']:+.3f} [{t['ci95'][0]:+.3f},{t['ci95'][1]:+.3f}]")
        print(f"  {c:<13} " + " | ".join(line))
    return out_json
