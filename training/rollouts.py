"""Rollout collection with the CURRENT policy, reusing the baseline loop.

Trajectories come out in exactly the episodes.jsonl format documented in docs/environment_and_prompts.md, plus
``step["info"]`` with the shaped-reward terms. Everything that reads baseline results also reads
training rollouts.
"""

from __future__ import annotations

import random
from dataclasses import replace

from evaluation.metrics import compute_metrics
from evaluation.run_episode import EpisodeConfig, run_groups
from policy.llm import GenConfig, VLLMPolicy
from runner.config import FULL_OBS_FORMATS, EnvConfig, ModelConfig, parse_seeds
from training.config import GRPOConfig
from training.rewards import ShapedEnv


class LoRAVLLMPolicy(VLLMPolicy):
    """VLLMPolicy that generates with the latest LoRA adapter.

    Weight sync: after every update the learner saves its adapter to disk, and ``load_adapter``
    points generation at it with a NEW LoRARequest id. vLLM treats a new id as a new adapter and
    loads it from disk. This avoids pushing full weights into vLLM's worker processes, which is
    fragile and version-specific.
    """

    def __init__(self, model_cfg: ModelConfig, grpo: GRPOConfig, seed: int):
        super().__init__(model_cfg.id, GenConfig(), dtype=model_cfg.dtype, revision=model_cfg.revision,
                         gpu_memory_utilization=grpo.vllm_gpu_memory_utilization,
                         max_model_len=model_cfg.max_model_len, seed=seed,
                         extra_engine_kwargs={"enable_lora": True, "max_lora_rank": grpo.lora_rank,
                                              "max_loras": 1})

    def load_adapter(self, path: str, iteration: int) -> None:
        from vllm.lora.request import LoRARequest

        # ids must be unique and > 0. Iteration 0 is the untrained adapter (LoRA B = 0 -> same as base).
        self.lora_request = LoRARequest(f"iter{iteration}", iteration + 1, path)


def episode_config(env: EnvConfig, reasoning: bool) -> EpisodeConfig:
    return EpisodeConfig(max_steps=env.max_steps, history_len=env.history_len, max_retries=env.max_retries,
                         allowed_actions=tuple(env.allowed_actions), reasoning=reasoning,
                         obs_format=env.obs_format, history_format=env.history_format,
                         answer_example=env.answer_example)


def env_factory(env: EnvConfig, grpo: GRPOConfig):
    return lambda: ShapedEnv(env.id, grpo.shaping, grpo.shaping_coef, full_obs=env.obs_format in FULL_OBS_FORMATS)


def train_seeds(grpo: GRPOConfig, iteration: int, seed: int) -> list[int]:
    """Fresh env seeds for each iteration, drawn from the training pool (disjoint from eval)."""
    rng = random.Random(seed * 1_000_003 + iteration)
    start = grpo.train_seed_start
    return sorted(rng.sample(range(start, start + grpo.train_seed_pool), grpo.seeds_per_iteration))


def collect(policy, env: EnvConfig, grpo: GRPOConfig, iteration: int, seed: int) -> list[dict]:
    """K sampled rollouts for each of this iteration's env seeds, all stepped together, so each
    vLLM call batches up to seeds_per_iteration * K prompts.

    group_id = "it<iteration>_seed<env seed>" so groups never merge across iterations.
    """
    policy.gen = GenConfig(temperature=grpo.temperature, top_p=grpo.top_p, reasoning=grpo.reasoning)
    groups = [(s, f"it{iteration}_seed{s}", seed + 1000 * s + 10_000_000 * iteration + 100_003 * grpo.sampling_seed_offset)
              for s in train_seeds(grpo, iteration, seed)]
    return run_groups(env_factory(env, grpo), policy, groups, grpo.k, episode_config(env, grpo.reasoning))


def level_env(env: EnvConfig, env_id: str, max_steps: int | None) -> EnvConfig:
    """``env`` with another level (curriculum stages, eval levels); max_steps None keeps env.max_steps."""
    return replace(env, id=env_id, max_steps=max_steps if max_steps is not None else env.max_steps)


def evaluate(policy, env: EnvConfig, grpo: GRPOConfig, iteration: int, tag: str = "") -> tuple[list[dict], dict]:
    """Greedy, K=1, on eval_seeds (the baseline protocol). Iteration 0 = the pretrained model.
    tag (e.g. the level name) goes into the group ids, so evals of different levels never share one."""
    policy.gen = GenConfig(temperature=0.0, reasoning=grpo.reasoning)
    prefix = f"eval_{tag}_it{iteration}" if tag else f"eval_it{iteration}"
    groups = [(s, f"{prefix}_seed{s}", 0) for s in parse_seeds(grpo.eval_seeds)]
    trajs = run_groups(env_factory(env, grpo), policy, groups, 1, episode_config(env, grpo.reasoning))
    return trajs, compute_metrics(trajs)
