"""GRPO training loop (UNTESTED SKELETON -- do not expect this to run yet; see docs/grpo_plan.md).

    python -m training.train configs/grpo/grpo_v0.json [--out train_runs] [--tag NAME]

Output layout (one directory per training run, never overwritten):

    <out>/<timestamp>_<tag>/
        config.json                  resolved settings, versions, git
        metrics.jsonl                one line per iteration (rollout, advantage, update, eval stats)
        rollouts/iter_0001.jsonl     training trajectories (episodes.jsonl format)
        eval/iter_0010.jsonl         greedy eval trajectories
        checkpoints/iter_0000/       untrained adapter = the pretrained model (analysis reference point)
        checkpoints/iter_NNNN/       LoRA adapter after iteration N (every save_every iterations)
        checkpoints/latest/          adapter the rollout engine uses when N is not a save point
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict

from environments.observation_encoder import ENCODER_VERSION
from evaluation.metrics import compute_metrics
from evaluation.run_episode import save_episodes
from policy.prompt import PROMPT_VERSION
from runner.config import ConfigError
from runner.run import git_info, package_versions
from training import config as TC
from training.advantages import assign_advantages
from training.samples import build_samples


def _append_jsonl(path: str, record: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def train(config_path: str, out_root: str = "train_runs", tag: str | None = None) -> None:
    from training.learner import Learner
    from training.rollouts import LoRAVLLMPolicy, collect, evaluate

    model_cfg, env_cfg, grpo, seed, raw = TC.load(config_path)
    tag = tag or os.path.splitext(os.path.basename(config_path))[0]
    run_dir = os.path.join(out_root, time.strftime("%Y%m%d-%H%M%S") + "_" + tag)
    if os.path.exists(run_dir):
        raise FileExistsError(run_dir)
    for sub in ("rollouts", "eval", "checkpoints"):
        os.makedirs(os.path.join(run_dir, sub))
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({"config_file": config_path, "raw": raw, "model": asdict(model_cfg), "env": asdict(env_cfg),
                   "grpo": asdict(grpo), "seed": seed, "prompt_version": PROMPT_VERSION,
                   "encoder_version": ENCODER_VERSION, "versions": package_versions(), "git": git_info()},
                  f, indent=2)
    metrics_path = os.path.join(run_dir, "metrics.jsonl")
    ckpt = lambda name: os.path.join(run_dir, "checkpoints", name)  # noqa: E731

    # 1. Models. The learner owns the trainable weights; vLLM only ever runs a saved adapter.
    learner = Learner(model_cfg, grpo, seed=seed)
    policy = LoRAVLLMPolicy(model_cfg, grpo, seed=seed)
    policy.load_adapter(learner.save_checkpoint(ckpt("iter_0000")), iteration=0)

    # 2. Iteration 0 eval: should match the baseline (same seeds, greedy). If it does not, the
    #    LoRA/vLLM path changed behaviour and nothing after this is trustworthy.
    if grpo.eval_every:
        trajs, m = evaluate(policy, env_cfg, grpo, 0)
        save_episodes(os.path.join(run_dir, "eval", "iter_0000.jsonl"), trajs)
        _append_jsonl(metrics_path, {"iteration": 0, "eval": m})

    for it in range(1, grpo.iterations + 1):
        t0 = time.perf_counter()
        record: dict = {"iteration": it}

        # 3. Collect K rollouts per seed with the current policy.
        trajs = collect(policy, env_cfg, grpo, it, seed)
        save_episodes(os.path.join(run_dir, "rollouts", f"iter_{it:04d}.jsonl"), trajs)
        record["rollouts"] = compute_metrics(trajs)

        # 4. Group-relative advantages -> one sample per model call.
        advantages, record["advantages"] = assign_advantages(trajs, grpo.reward, grpo.advantage_scale)
        samples = build_samples(trajs, advantages, grpo.invalid_attempts, grpo.drop_zero_advantage)
        record["n_samples"] = len(samples)

        # 5. Update (skipped when every group had identical rewards: zero gradient anyway).
        if samples:
            if grpo.recompute_old_logprobs:
                record["old_logprobs"] = learner.fill_old_logprobs(samples)
            record["update"] = learner.update(samples, it)

            # 6. Sync the rollout engine to the new weights (every iteration: GRPO is on-policy).
            keep = grpo.save_every and it % grpo.save_every == 0
            path = learner.save_checkpoint(ckpt(f"iter_{it:04d}" if keep else "latest"))
            policy.load_adapter(path, iteration=it)

        # 7. Greedy eval on the fixed eval seeds.
        if grpo.eval_every and it % grpo.eval_every == 0:
            eval_trajs, record["eval"] = evaluate(policy, env_cfg, grpo, it)
            save_episodes(os.path.join(run_dir, "eval", f"iter_{it:04d}.jsonl"), eval_trajs)

        record["wall_time_s"] = time.perf_counter() - t0
        _append_jsonl(metrics_path, record)
        a = record["advantages"]
        print(f"iter {it}: success {a['success_rate']:.3f}  reward {a['reward_mean']:.3f}  "
              f"zero-signal groups {a['n_zero_signal_groups']}/{a['n_groups']}  samples {len(samples)}  "
              f"loss {record.get('update', {}).get('loss', float('nan')):.4f}  "
              f"{record['wall_time_s']:.0f}s", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--out", default="train_runs")
    p.add_argument("--tag", default=None)
    args = p.parse_args(argv)
    try:
        train(args.config, args.out, args.tag)
    except (ConfigError, FileExistsError) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
