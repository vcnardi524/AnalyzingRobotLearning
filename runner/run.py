"""Run experiments: load a model once, play every seed x K rollouts of each run, save the results.

Two ways in:

  # ad-hoc (debugging): one run from command-line flags, written to runs/<timestamp>_<tag>/
  python -m runner.run --model-backend hf --model-device cpu --seeds 0 --env-max-steps 20
  python -m runner.run --seeds 0-3 --k 8 --temperature 1.0 --reasoning
  python -m runner.run --help          # every setting, generated from runner/config.py

  # versioned: ./run.sh <config> writes a job spec and the Slurm job calls
  python -m runner.run --job-spec results/<experiment>/_jobs/<job>/spec.json

Every run directory gets config.json (all settings, versions, git), episodes.jsonl and metrics.json.
A job runs its runs in order on ONE loaded model; a failing run writes error.txt and the job moves
on. The exit code of a job is the number of failed runs.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
import traceback
import warnings
from dataclasses import asdict
from importlib.metadata import version

warnings.filterwarnings("ignore", message=".*Overriding environment.*")

from environments.minigrid_wrapper import MiniGridEnv  # noqa: E402
from environments.observation_encoder import ENCODER_VERSION  # noqa: E402
from evaluation.metrics import compute_metrics, format_summary  # noqa: E402
from evaluation.run_episode import EpisodeConfig, run_group, save_episodes  # noqa: E402
from policy.llm import GenConfig, HFPolicy, RandomPolicy, VLLMPolicy  # noqa: E402
from policy.prompt import PROMPT_VERSION  # noqa: E402
from runner import config as C  # noqa: E402


def git_info() -> dict:
    def run(*cmd):
        try:
            return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return None
    return {"commit": run("git", "rev-parse", "HEAD"), "dirty": bool(run("git", "status", "--porcelain"))}


def package_versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for pkg in ("minigrid", "gymnasium", "torch", "transformers", "vllm"):
        try:
            out[pkg] = version(pkg)
        except Exception:
            out[pkg] = None
    return out


def gen_config(run: C.RunConfig) -> GenConfig:
    return GenConfig(run.temperature, run.top_p, run.max_new_tokens, run.reasoning)


def episode_config(env: C.EnvConfig, run: C.RunConfig) -> EpisodeConfig:
    return EpisodeConfig(max_steps=env.max_steps, history_len=env.history_len, max_retries=env.max_retries,
                         allowed_actions=tuple(env.allowed_actions), reasoning=run.reasoning,
                         obs_format=env.obs_format, history_format=env.history_format)


def make_policy(model: C.ModelConfig, run: C.RunConfig):
    """The expensive part (model load). Depends only on ModelConfig, so runs can share it."""
    if model.backend == "vllm":
        return VLLMPolicy(model.id, gen_config(run), dtype=model.dtype, revision=model.revision,
                          gpu_memory_utilization=model.gpu_memory_utilization,
                          max_model_len=model.max_model_len, seed=run.seed)
    if model.backend == "hf":
        return HFPolicy(model.id, gen_config(run), device=model.device, dtype=model.dtype, revision=model.revision)
    return RandomPolicy(C.ALL_ACTIONS)


def run_one(name: str, model: C.ModelConfig, env: C.EnvConfig, run: C.RunConfig, run_dir: str, policy) -> dict:
    """One run: every env seed x K rollouts, written to run_dir."""
    random.seed(run.seed)
    seeds = C.parse_seeds(run.seeds)
    if model.backend == "random":
        policy = RandomPolicy(tuple(env.allowed_actions))
    else:
        policy.gen = gen_config(run)  # per-run sampling / CoT settings on a shared engine
    ep_cfg = episode_config(env, run)

    os.makedirs(run_dir, exist_ok=True)
    if os.path.exists(os.path.join(run_dir, "episodes.jsonl")):
        raise FileExistsError(f"{run_dir} already has episodes.jsonl; results are never overwritten")
    record = {
        "name": name,
        "model": asdict(model), "env": asdict(env), "run": asdict(run),
        "seeds": seeds,
        "policy": policy.describe(),
        "episode_config": asdict(ep_cfg),
        "prompt_version": PROMPT_VERSION,
        "encoder_version": ENCODER_VERSION,
        "versions": package_versions(),
        "git": git_info(),
    }
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(record, f, indent=2)

    episodes_path = os.path.join(run_dir, "episodes.jsonl")
    all_trajs = []
    t0 = time.perf_counter()
    for seed in seeds:
        trajs = run_group(lambda: MiniGridEnv(env.id, full_obs=env.obs_format in C.FULL_OBS_FORMATS), policy, env_seed=seed, k=run.k, cfg=ep_cfg,
                          sample_seed_base=run.seed + 1000 * seed, group_id=f"seed{seed}")
        save_episodes(episodes_path, trajs)
        all_trajs.extend(trajs)
        for t in trajs:
            s = t["summary"]
            print(f"seed {seed} rollout {t['meta']['rollout_idx']}: {s['termination_reason']:<19} "
                  f"len={s['length']:<3} reward={s['total_reward']:.3f} invalid={s['invalid_count']} "
                  f"time={s['episode_latency_s']:.2f}s", flush=True)

    metrics = compute_metrics(all_trajs)
    metrics["wall_time_s"] = time.perf_counter() - t0
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("\n" + format_summary(metrics))
    print(f"wall time:           {metrics['wall_time_s']:.1f}s")
    print(f"saved to:            {run_dir}")
    return metrics


def run_job(spec_path: str) -> int:
    """Run a job spec's runs in order on ONE model engine. Returns the number of failed runs."""
    spec = json.load(open(spec_path))
    model = C.from_dict(C.ModelConfig, spec["model"], f"{spec_path}: model")
    runs = [(r["name"], C.from_dict(C.EnvConfig, r["env"], f"{r['name']}: env"),
             C.from_dict(C.RunConfig, r["run"], f"{r['name']}: run"), r["run_dir"]) for r in spec["runs"]]

    t0 = time.perf_counter()
    policy = make_policy(model, runs[0][2])
    print(f"engine ready after {time.perf_counter() - t0:.1f}s; {len(runs)} run(s): "
          + ", ".join(n for n, *_ in runs), flush=True)
    failed = []
    for i, (name, env, run, run_dir) in enumerate(runs, 1):
        print(f"\n===== run {i}/{len(runs)}: {name} -> {run_dir}", flush=True)
        try:
            run_one(name, model, env, run, run_dir, policy)
        except Exception:
            failed.append(name)
            os.makedirs(run_dir, exist_ok=True)
            with open(os.path.join(run_dir, "error.txt"), "w") as f:
                f.write(traceback.format_exc())
            traceback.print_exc()
            print(f"===== run {name} FAILED (see {run_dir}/error.txt); continuing", flush=True)
    print(f"\njob finished in {time.perf_counter() - t0:.1f}s; {len(runs) - len(failed)}/{len(runs)} runs ok"
          + (f"; failed: {', '.join(failed)}" if failed else ""))
    return len(failed)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--job-spec", default=None, help="JSON job spec written by run.sh (ignores the other flags)")
    p.add_argument("--out", default="runs", help="ad-hoc runs go to <out>/<timestamp>_<tag>/")
    p.add_argument("--run-dir", default=None, help="write exactly here instead")
    p.add_argument("--tag", default=None, help="name for an ad-hoc run")
    C.add_arguments(p)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.job_spec:
        sys.exit(run_job(args.job_spec))
    try:
        model, env, run = C.from_args(args)
    except C.ConfigError as e:
        sys.exit(str(e))
    tag = args.tag or f"{model.backend}_{env.obs_format}_{'cot' if run.reasoning else 'act'}_k{run.k}"
    run_dir = args.run_dir or os.path.join(args.out, time.strftime("%Y%m%d-%H%M%S") + "_" + tag)
    try:
        return run_one(tag, model, env, run, run_dir, make_policy(model, run))
    except FileExistsError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
