"""Re-probe SAVED hidden states (no model needed): all concepts incl. the harder semantic ones, plus
paired cluster-bootstrap tests between models.

    python -m analysis.reprobe --dir results/probing/<tag> [--band 19-28] [--name v2]

Reads <dir>/states.jsonl and <dir>/hidden/*.npy (written by analysis.run) and writes
<dir>/results_<name>.json and <dir>/probes_<name>_*.png. Tests compare band-averaged probe scores
(default layers 19-28, where GRPO changed the representations most; see docs/probing.md) for:
  every checkpoint vs base, and distance_<it> vs semantic_<it> at every iteration.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np

from analysis import probe_data
from analysis.probes import paired_bootstrap, probe, seed_split
from runner.config import parse_seeds


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", required=True)
    p.add_argument("--band", default="19-28")
    p.add_argument("--name", default="v2")
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)
    out_json = os.path.join(a.dir, f"results_{a.name}.json")
    if os.path.exists(out_json):
        raise SystemExit(f"{out_json} exists; use a new --name")
    t0 = time.time()

    states = probe_data.load(os.path.join(a.dir, "states.jsonl"))
    extra = [probe_data.extra_labels(s) for s in states]
    for s, e in zip(states, extra):
        s.update(e)
    concepts = {**probe_data.CONCEPTS, **probe_data.EXTRA_CONCEPTS}
    hidden = {os.path.basename(f)[:-4]: np.load(f, mmap_mode="r") for f in sorted(glob.glob(os.path.join(a.dir, "hidden", "*.npy")))}
    n_layers = next(iter(hidden.values())).shape[1]
    band = [layer for layer in parse_seeds(a.band) if layer < n_layers]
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
                         test[keep], device=a.device, return_rows=True) for layer in range(n_layers)]
            rows[(name, c)] = np.stack([r.pop("rows") for r in res])
            if meta["kind"] == "regression":
                ytest[c] = res[0]["y_test"].astype(np.float64)
                for r in res:
                    r.pop("y_test")
            groups[c] = seeds[keep][test[keep]]
            scores[name][c] = res
        print(f"probed {name} ({time.time() - t0:.0f}s)", flush=True)

    its = sorted({int(k.split("_")[1]) for k in hidden if "_" in k})
    pairs = [(f"{r}_{it}", "base") for r in ("distance", "semantic") for it in its] + \
            [(f"distance_{it}", f"semantic_{it}") for it in its]
    tests = {}
    for c, meta in concepts.items():
        for x, y_ in pairs:
            if x in hidden and y_ in hidden:
                tests[f"{c}|{x}-{y_}"] = paired_bootstrap(rows[(x, c)][band], rows[(y_, c)][band], groups[c],
                                                          meta["kind"], ytest.get(c))
    res = {"band": band, "n_states": len(states), "concepts": concepts, "probes": scores, "tests": tests,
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
        for x, y_ in ((f"distance_{last}", "base"), (f"semantic_{last}", "base"), (f"distance_{last}", f"semantic_{last}")):
            t = tests.get(f"{c}|{x}-{y_}")
            if t:
                line.append(f"{x.split('_')[0][:4]}-{y_.split('_')[0][:4]} {t['diff']:+.3f} [{t['ci95'][0]:+.3f},{t['ci95'][1]:+.3f}]")
        print(f"  {c:<13} " + " | ".join(line))


if __name__ == "__main__":
    main()
