"""Probing pipeline: probe states -> hidden states per checkpoint -> probes + CKA -> figures.

    python -m analysis.run --out results/probing/<tag> [--iterations 4,12,32,80] [--seeds 0-249]

Normally launched with ./probe.sh (Slurm, one GPU). Output (never overwritten):
    states.jsonl         probe inputs + labels
    hidden/<ckpt>.npy    (N, 29, 3584) float16 last-prompt-token states; ckpt = base | distance_<it> | semantic_<it>
    results.json         probe scores per checkpoint / concept / layer, CKA per model pair / layer
    *.png                figures (analysis/plots.py)
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from analysis import probe_data
from analysis.probes import linear_cka, probe, seed_split
from runner.config import parse_seeds

RUNS = {"distance": "results/grpo/pickupdist_7b_distance", "semantic": "results/grpo/pickupdist_7b_semantic"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--iterations", default="4,12,32,80", help="'auto' = 4,12,32 + last common checkpoint")
    p.add_argument("--seeds", default="0-249")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--with-reprobe", action="store_true", help="afterwards run analysis.reprobe (v2 concepts + "
                                                                "bootstrap tests) on the same directory")
    p.add_argument("--run-suffix", default="", help="probe results/grpo/pickupdist_7b_{distance,semantic}<suffix> "
                                                     "(e.g. _seed1); the model names stay distance_<it>/semantic_<it>")
    a = p.parse_args(argv)
    if os.path.exists(os.path.join(a.out, "results.json")):
        raise SystemExit(f"{a.out} already has results; use a new --out")
    os.makedirs(os.path.join(a.out, "hidden"), exist_ok=True)
    if a.iterations == "auto":  # 4, 12, 32 + the last checkpoint BOTH runs have (runs can stop early)
        def kept(root):
            d = os.path.join(root + a.run_suffix, "checkpoints")
            return {int(n[5:]) for n in os.listdir(d) if n.startswith("iter_")}
        common = kept(RUNS["distance"]) & kept(RUNS["semantic"])
        iterations = sorted({i for i in (4, 12, 32) if i in common} | {max(common)})
    else:
        iterations = parse_seeds(a.iterations)
    print(f"iterations: {iterations}", flush=True)
    t0 = time.time()

    # 1. probe inputs
    states = probe_data.build(range(min(parse_seeds(a.seeds)), max(parse_seeds(a.seeds)) + 1))
    probe_data.save(states, os.path.join(a.out, "states.jsonl"))
    print(f"{len(states)} probe states ({time.time() - t0:.0f}s)", flush=True)

    # 2. hidden states: base (adapter disabled) + every requested checkpoint of both runs
    from analysis.extract import last_token_states, load_base, with_adapters

    model, tok, revision = load_base(a.model)
    adapters = {f"{run}_{it}": os.path.join(root + a.run_suffix, "checkpoints", f"iter_{it:04d}")
                for run, root in RUNS.items() for it in iterations}
    missing = [d for d in adapters.values() if not os.path.exists(os.path.join(d, "adapter_model.safetensors"))]
    if missing:
        raise SystemExit(f"missing checkpoints: {missing}")
    pm = with_adapters(model, adapters)
    hidden = {}
    with pm.disable_adapter():
        hidden["base"] = last_token_states(pm, tok, states, a.batch_size)
    for name in adapters:
        pm.set_adapter(name)
        hidden[name] = last_token_states(pm, tok, states, a.batch_size)
        print(f"extracted {name} ({time.time() - t0:.0f}s)", flush=True)
    for name, h in hidden.items():
        np.save(os.path.join(a.out, "hidden", f"{name}.npy"), h)
    del pm, model
    import torch

    torch.cuda.empty_cache()

    # 3. probes per checkpoint x concept x layer
    seeds = np.array([s["seed"] for s in states])
    train, val, test = seed_split(seeds)
    n_layers = next(iter(hidden.values())).shape[1]
    results = {"model": a.model, "runs": {r: root + a.run_suffix for r, root in RUNS.items()}, "model_revision": revision, "iterations": iterations, "n_states": len(states),
               "n_layers": n_layers, "concepts": probe_data.CONCEPTS, "probes": {}, "cka": {},
               "split": {"train": int(train.sum()), "val": int(val.sum()), "test": int(test.sum())}}
    for name, h in hidden.items():
        results["probes"][name] = {}
        for c, meta in probe_data.CONCEPTS.items():
            keep = np.array([s[c] is not None for s in states])
            y = [s[c] for s in states if s[c] is not None]
            results["probes"][name][c] = [
                probe(h[keep, layer], y, meta["kind"], meta.get("classes"), train[keep], val[keep], test[keep])
                for layer in range(n_layers)]
        best = {c: max(r["test"] for r in v) for c, v in results["probes"][name].items()}
        print(f"probes {name}: best-layer scores {json.dumps({k: round(v, 3) for k, v in best.items()})}", flush=True)

    # 4. CKA between models, per layer
    pairs = [("base", f"{r}_{it}") for r in RUNS for it in iterations] + \
            [(f"distance_{it}", f"semantic_{it}") for it in iterations]
    for x, y in pairs:
        results["cka"][f"{x}|{y}"] = [linear_cka(hidden[x][:, layer], hidden[y][:, layer]) for layer in range(n_layers)]
    results["seconds"] = time.time() - t0
    path = os.path.join(a.out, "results.json")
    json.dump(results, open(path, "w"), indent=1)

    from analysis.plots import all_plots

    for f in all_plots(path):
        print("figure:", f)
    print(f"done in {time.time() - t0:.0f}s")
    if a.with_reprobe:
        from analysis import reprobe

        reprobe.main(["--dir", a.out])


if __name__ == "__main__":
    main()
