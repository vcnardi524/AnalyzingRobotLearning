"""Analysis task: representation probing of the GRPO checkpoints (docs/probing.md).

Normally run by runner/run.py from a job spec (./run.sh <experiment> with "task": "analysis"). Every
analysis run is its own job and writes into its own run directory (sources are only read). Modes
(analysis/config.py):

  probe         probe states -> hidden states of base + every checkpoint -> probes + CKA -> figures
                    states.jsonl         probe inputs + labels
                    hidden/<ckpt>.npy    (N, 29, 3584) float16 last-prompt-token states; ckpt = base | distance_<it> | semantic_<it>
                    results.json         probe scores per checkpoint / concept / layer, CKA per model pair / layer
                    *.png                figures (analysis/plots.py)
  reprobe       re-probe a probe run's saved hidden states: harder concepts + cluster-bootstrap tests
                (analysis/reprobe.py) -> results_v2.json, probes_v2_*.png
  seed_compare  CKA between the models of probe runs from different training seeds
                (analysis/seed_compare.py) -> seed_compare.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import numpy as np

from analysis import probe_data
from analysis.config import REWARDS, AnalysisConfig
from analysis.probes import linear_cka, probe, seed_split
from runner.config import ModelConfig, from_dict, parse_seeds


def probe_run(cfg: AnalysisConfig, model_cfg: ModelConfig, out: str, seed: int) -> None:
    if os.path.exists(os.path.join(out, "results.json")):
        raise SystemExit(f"{out} already has results; results are never overwritten")
    os.makedirs(os.path.join(out, "hidden"), exist_ok=True)
    if cfg.iterations == "auto":  # 4, 12, 32 + the last checkpoint BOTH runs kept (runs can stop early)
        def kept(d):
            return {int(n[5:]) for n in os.listdir(os.path.join(d, "checkpoints")) if n.startswith("iter_")}
        common = kept(cfg.train_runs["distance"]) & kept(cfg.train_runs["semantic"])
        iterations = sorted({i for i in (4, 12, 32) if i in common} | {max(common)})
    else:
        iterations = parse_seeds(cfg.iterations)
    probe_seeds = parse_seeds(cfg.seeds)
    t0 = time.time()

    # 1. probe inputs
    states = probe_data.build(range(min(probe_seeds), max(probe_seeds) + 1), rng_seed=seed)
    probe_data.save(states, os.path.join(out, "states.jsonl"))
    print(f"{len(states)} probe states ({time.time() - t0:.0f}s)", flush=True)

    # 2. hidden states: base (adapter disabled) + every requested checkpoint of both runs
    from analysis.extract import last_token_states, load_base, with_adapters

    model, tok, revision = load_base(model_cfg.id, model_cfg.dtype)
    adapters = {f"{run}_{it}": os.path.join(cfg.train_runs[run], "checkpoints", f"iter_{it:04d}")
                for run in REWARDS for it in iterations}
    missing = [d for d in adapters.values() if not os.path.exists(os.path.join(d, "adapter_model.safetensors"))]
    if missing:
        raise SystemExit(f"missing checkpoints: {missing}")
    pm = with_adapters(model, adapters)
    hidden = {}
    with pm.disable_adapter():
        hidden["base"] = last_token_states(pm, tok, states, cfg.batch_size)
    for name in adapters:
        pm.set_adapter(name)
        hidden[name] = last_token_states(pm, tok, states, cfg.batch_size)
        print(f"extracted {name} ({time.time() - t0:.0f}s)", flush=True)
    for name, h in hidden.items():
        np.save(os.path.join(out, "hidden", f"{name}.npy"), h)
    del pm, model
    import torch

    torch.cuda.empty_cache()

    # 3. probes per checkpoint x concept x layer
    seeds = np.array([s["seed"] for s in states])
    train, val, test = seed_split(seeds)
    n_layers = next(iter(hidden.values())).shape[1]
    results = {"model": model_cfg.id, "runs": dict(cfg.train_runs), "model_revision": revision, "iterations": iterations, "n_states": len(states),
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
    pairs = [("base", f"{r}_{it}") for r in REWARDS for it in iterations] + \
            [(f"distance_{it}", f"semantic_{it}") for it in iterations]
    for x, y in pairs:
        results["cka"][f"{x}|{y}"] = [linear_cka(hidden[x][:, layer], hidden[y][:, layer]) for layer in range(n_layers)]
    results["seconds"] = time.time() - t0
    path = os.path.join(out, "results.json")
    json.dump(results, open(path, "w"), indent=1)

    from analysis.plots import all_plots

    for f in all_plots(path):
        print("figure:", f)
    print(f"done in {time.time() - t0:.0f}s")


# Standalone analysis modules (each also runs as `python -m analysis.<module> --help`), exposed as modes.
WRAPPED = {"extract": "analysis.extract_all", "perturb": "analysis.perturb", "update_subspace": "analysis.update_subspace",
           "reward_signature": "analysis.reward_signature", "compare": "analysis.compare", "report": "analysis.report",
           "probe_geometry": "analysis.probe_geometry",
           "full_gpu": "analysis.full.gpu", "full_analyze": "analysis.full.analyze",
           "full_partial": "analysis.full.partial", "full_stitch": "analysis.full.stitch",
           "full_steer": "analysis.full.steer", "full_hints": "analysis.full.hints"}


def run_wrapped(mode: str, options: dict, out: str) -> None:
    import importlib

    argv = [x for k, v in options.items() for x in (f"--{k.replace('_', '-')}", v)] + ["--out", out]
    print(f"+ python -m {WRAPPED[mode]} {' '.join(argv)}", flush=True)
    importlib.import_module(WRAPPED[mode]).main(argv)


def run_one(entry: dict) -> None:
    where = f"run {entry['name']}"
    cfg = from_dict(AnalysisConfig, entry["analysis"], f"{where}: analysis")
    out = entry["run_dir"]
    if cfg.mode in WRAPPED:
        run_wrapped(cfg.mode, cfg.options, out)
    elif cfg.mode == "probe":
        probe_run(cfg, from_dict(ModelConfig, entry["model"], f"{where}: model"), out, entry["seed"])
    elif cfg.mode == "reprobe":
        from analysis import reprobe

        reprobe.run(cfg.source, out, cfg.band, cfg.device)
    else:
        from analysis import seed_compare

        seed_compare.run(cfg.sources, out, cfg.device)


def run_job(spec: dict) -> int:
    """Run the spec's runs (analysis jobs hold one run each). Returns the number of failed runs."""
    if spec.get("resume"):
        raise SystemExit("analysis runs cannot be resumed; use --tag for a new copy")
    failed = 0
    for entry in spec["runs"]:
        try:
            run_one(entry)
        except Exception:
            failed += 1
            os.makedirs(entry["run_dir"], exist_ok=True)
            with open(os.path.join(entry["run_dir"], "error.txt"), "w") as f:
                f.write(traceback.format_exc())
            traceback.print_exc()
    return failed


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m analysis", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spec", required=True, help="job spec written by run.sh (normally run via runner/run.py)")
    args = p.parse_args(argv)
    sys.exit(run_job(json.load(open(args.spec))))


if __name__ == "__main__":
    main()
