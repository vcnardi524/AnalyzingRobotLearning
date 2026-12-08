"""Analysis task: representation probing of the GRPO checkpoints (docs/probing.md).

Normally run by runner/run.py from a job spec (./run.sh <experiment> with "task": "analysis"). Every
analysis run is its own job and writes into its own run directory (sources are only read). Modes
(analysis/config.py):

  probe         probe states -> hidden states of base + every checkpoint -> probes + CKA -> figures
                    states.jsonl         probe inputs + labels (view full: analysis/probe_data.py;
                                         view partial: analysis/probe_data_partial.py)
                    hidden/<ckpt>.npy    (N, layers + 1, hidden) float16 last-prompt-token states (7B: 29 x 3584,
                                         1.5B: 29 x 1536); ckpt = base | <reward>_<it> for every train_runs reward
                    results.json         probe scores per checkpoint / concept / layer, CKA per model pair / layer
                    *.png                figures (analysis/plots.py)
  reprobe       re-probe a probe run's saved hidden states: harder concepts + cluster-bootstrap tests
                (analysis/reprobe.py) -> results_v2.json, probes_v2_*.png
  seed_compare  CKA between the models of probe runs from different training seeds
                (analysis/seed_compare.py) -> seed_compare.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
import traceback

import numpy as np

from analysis import probe_data
from analysis.config import AnalysisConfig
from analysis.probes import linear_cka, probe, seed_split
from runner.config import ModelConfig, from_dict, parse_seeds


def probe_run(cfg: AnalysisConfig, model_cfg: ModelConfig, out: str, seed: int) -> None:
    if os.path.exists(os.path.join(out, "results.json")):
        raise SystemExit(f"{out} already has results; results are never overwritten")
    os.makedirs(os.path.join(out, "hidden"), exist_ok=True)
    rewards = list(cfg.train_runs)
    if cfg.iterations == "auto":  # 4, 12, 32 + the last checkpoint EVERY run kept (runs can stop early)
        def kept(d):
            return {int(n[5:]) for n in os.listdir(os.path.join(d, "checkpoints")) if n.startswith("iter_")}
        common = set.intersection(*(kept(cfg.train_runs[r]) for r in rewards))
        iterations = sorted({i for i in (4, 12, 32) if i in common} | {max(common)})
    else:
        iterations = parse_seeds(cfg.iterations)
    probe_seeds = parse_seeds(cfg.seeds)
    t0 = time.time()

    # 1. probe inputs
    seed_range = range(min(probe_seeds), max(probe_seeds) + 1)
    if cfg.view == "partial":
        from analysis import probe_data_partial

        states = probe_data_partial.build(seed_range, rng_seed=seed, history_len=cfg.history_len,
                                          answer_example=cfg.answer_example)
        concepts = probe_data_partial.PROBE_CONCEPTS
    else:
        states = probe_data.build(seed_range, rng_seed=seed, answer_example=cfg.answer_example)
        concepts = probe_data.CONCEPTS
    probe_data.save(states, os.path.join(out, "states.jsonl"))
    print(f"{len(states)} probe states ({cfg.view} view, {time.time() - t0:.0f}s)", flush=True)

    # 2. hidden states: base (adapter disabled) + every requested checkpoint of both runs
    from analysis.extract import last_token_states, load_base, with_adapters

    model, tok, revision = load_base(model_cfg.id, model_cfg.dtype)
    adapters = {f"{run}_{it}": os.path.join(cfg.train_runs[run], "checkpoints", f"iter_{it:04d}")
                for run in rewards for it in iterations}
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
    results = {"model": model_cfg.id, "runs": dict(cfg.train_runs), "rewards": rewards, "view": cfg.view,
               "answer_example": cfg.answer_example, "model_revision": revision, "iterations": iterations,
               "n_states": len(states), "n_layers": n_layers, "concepts": concepts, "probes": {}, "cka": {},
               "split": {"train": int(train.sum()), "val": int(val.sum()), "test": int(test.sum())}}
    for name, h in hidden.items():
        results["probes"][name] = {}
        for c, meta in concepts.items():
            keep = np.array([s[c] is not None for s in states])
            y = [s[c] for s in states if s[c] is not None]
            results["probes"][name][c] = [
                probe(h[keep, layer], y, meta["kind"], meta.get("classes"), train[keep], val[keep], test[keep])
                for layer in range(n_layers)]
        best = {c: max(r["test"] for r in v) for c, v in results["probes"][name].items()}
        print(f"probes {name}: best-layer scores {json.dumps({k: round(v, 3) for k, v in best.items()})}", flush=True)

    # 4. CKA between models, per layer
    pairs = [("base", f"{r}_{it}") for r in rewards for it in iterations] + \
            [(f"{a}_{it}", f"{b}_{it}") for a, b in itertools.combinations(rewards, 2) for it in iterations]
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
           "probe_geometry": "analysis.probe_geometry", "cka_matrix": "analysis.cka_matrix",
           "full_gpu": "analysis.full.gpu", "full_analyze": "analysis.full.analyze",
           "full_partial": "analysis.full.partial", "full_stitch": "analysis.full.stitch",
           "full_steer": "analysis.full.steer", "full_hints": "analysis.full.hints",
           "full_gradients": "analysis.full.gradients", "full_hint_conflict": "analysis.full.hint_conflict"}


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
