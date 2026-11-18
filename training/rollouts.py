"""Rollout collection with the CURRENT policy, reusing the baseline loop unchanged (UNTESTED SKELETON).

Trajectories come out in exactly the episodes.jsonl format documented in the README, so
everything that reads baseline results (metrics, notebooks, later analysis) also reads training
rollouts.
"""

from __future__ import annotations

import random

from environments.minigrid_wrapper import MiniGridEnv
from evaluation.metrics import compute_metrics
from evaluation.run_episode import EpisodeConfig, run_group
from policy.llm import GenConfig, VLLMPolicy
from runner.config import EnvConfig, ModelConfig, parse_seeds
from training.config import GRPOConfig


class LoRAVLLMPolicy(VLLMPolicy):
    """VLLMPolicy that generates with the latest LoRA adapter.

    Weight sync plan: after every update the learner saves its adapter to disk, and
    ``load_adapter`` points generation at it with a NEW LoRARequest id. vLLM treats a new id as a
    new adapter and loads it, which is cheap at rank 16. This avoids pushing full weights into
    vLLM's worker processes, which is fragile and version-specific.

    TODO (the two small changes to policy/llm.py this needs; kept out of the baseline for now):
      1. VLLMPolicy.__init__: pass ``enable_lora=True, max_lora_rank=<grpo.lora_rank>`` to ``LLM(...)``
         (e.g. via an ``engine_kwargs`` argument), plus ``gpu_memory_utilization=grpo.vllm_gpu_memory_utilization``
         so vLLM leaves room on the GPU for the training model.
      2. VLLMPolicy.act_batch: pass ``lora_request=self.lora_request`` to ``self.llm.generate``
         (None = base model, so the baseline behaves exactly as today).
    Also check that vLLM 0.18.1 supports LoRA on sm_70 (V100), or fall back to merging the
    adapter and restarting the engine every N iterations (slow but simple).
    """

    def __init__(self, model_cfg: ModelConfig, grpo: GRPOConfig, seed: int):
        raise NotImplementedError("needs the two VLLMPolicy changes described in the class docstring")

    def load_adapter(self, path: str, iteration: int) -> None:
        from vllm.lora.request import LoRARequest

        # ids must be unique and > 0; iteration 0 is the untrained adapter (B = 0 -> same as base)
        self.lora_request = LoRARequest(f"iter{iteration}", iteration + 1, path)


def episode_config(env: EnvConfig, reasoning: bool) -> EpisodeConfig:
    return EpisodeConfig(max_steps=env.max_steps, history_len=env.history_len, max_retries=env.max_retries,
                         allowed_actions=tuple(env.allowed_actions), reasoning=reasoning,
                         obs_format=env.obs_format, history_format=env.history_format)


def train_seeds(grpo: GRPOConfig, iteration: int, seed: int) -> list[int]:
    """Fresh env seeds for each iteration, drawn from the training pool (disjoint from eval)."""
    rng = random.Random(seed * 1_000_003 + iteration)
    start = grpo.train_seed_start
    return sorted(rng.sample(range(start, start + grpo.train_seed_pool), grpo.seeds_per_iteration))


def collect(policy, env: EnvConfig, grpo: GRPOConfig, iteration: int, seed: int) -> list[dict]:
    """K sampled rollouts for each of this iteration's env seeds.

    group_id = "it<iteration>_seed<env seed>" so groups never merge across iterations.

    TODO (throughput): run_group steps the K rollouts of ONE seed in lockstep, so a vLLM batch is
    only K prompts. Generalising it to step all seeds_per_iteration * K rollouts together (128 by
    default) would make each vLLM call far better utilised.
    """
    policy.gen = GenConfig(temperature=grpo.temperature, top_p=grpo.top_p, reasoning=grpo.reasoning)
    cfg = episode_config(env, grpo.reasoning)
    trajs = []
    for s in train_seeds(grpo, iteration, seed):
        trajs += run_group(lambda: MiniGridEnv(env.id), policy, env_seed=s, k=grpo.k, cfg=cfg,
                           sample_seed_base=seed + 1000 * s + 10_000_000 * iteration,
                           group_id=f"it{iteration}_seed{s}")
    return trajs


def evaluate(policy, env: EnvConfig, grpo: GRPOConfig, iteration: int) -> tuple[list[dict], dict]:
    """Greedy, K=1, on eval_seeds: the same protocol as configs/baseline_v1.json act_greedy / cot_greedy,
    so iteration 0 should reproduce the baseline number."""
    policy.gen = GenConfig(temperature=0.0, reasoning=grpo.reasoning)
    cfg = episode_config(env, grpo.reasoning)
    trajs = []
    for s in parse_seeds(grpo.eval_seeds):
        trajs += run_group(lambda: MiniGridEnv(env.id), policy, env_seed=s, k=1, cfg=cfg,
                           group_id=f"eval_it{iteration}_seed{s}")
    return trajs, compute_metrics(trajs)
