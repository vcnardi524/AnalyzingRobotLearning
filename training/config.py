"""GRPO settings and their defaults, defined once (same pattern as runner/config.py).

Standard library only. A GRPO config file looks like a baseline config with a "grpo" section
instead of "runs" (see configs/grpo/grpo_v0.json):

    {"description": "...", "notes": "...", "seed": 0,
     "model": {...ModelConfig...}, "env": {...EnvConfig...}, "grpo": {...GRPOConfig...}}

Not wired into slurms/resolve.py / run.sh yet (they would reject the "grpo" key). Until then,
training is launched with ``python -m training.train <config>``. See docs/grpo_plan.md, "Integration".
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from runner.config import (ConfigError, EnvConfig, ModelConfig, _check_choices, _opt, from_dict,
                           parse_seeds)

REWARD_SOURCES = ("env", "success")
ADVANTAGE_SCALES = ("group_std", "none")
LOSS_AGGREGATIONS = ("token_mean", "sequence_mean")
INVALID_ATTEMPT_POLICIES = ("episode_advantage", "drop")
ADAPTERS = ("lora", "full")


@dataclass
class GRPOConfig:
    # ---------------------------------------------------------------- rollouts (one iteration)
    iterations: int = _opt(200, "collect -> update cycles", kind=int)
    seeds_per_iteration: int = _opt(16, "env seeds (task conditions) per iteration = GRPO groups", kind=int)
    k: int = _opt(8, "rollouts per env seed (GRPO group size)", kind=int)
    train_seed_start: int = _opt(100_000, "train env seeds come from [start, start + pool), disjoint "
                                          "from the eval seeds", kind=int)
    train_seed_pool: int = _opt(100_000, "size of the training seed pool", kind=int)
    temperature: float = _opt(1.0, "must be 1.0: stored logprobs are raw (untempered), see validate()",
                              kind=float)
    top_p: float = _opt(1.0, "must be 1.0 for the same reason", kind=float)
    reasoning: bool = _opt(False, "chain of thought during training rollouts", kind=bool)

    # ---------------------------------------------------------------- reward / advantage
    reward: str = _opt("env", "env: BabyAI reward 1 - 0.9*steps/max_steps on success, else 0; "
                              "success: 1/0", kind=str, choices=REWARD_SOURCES)
    advantage_scale: str = _opt("group_std", "group_std: (r - mean)/std (GRPO); none: r - mean "
                                             "(Dr. GRPO)", kind=str, choices=ADVANTAGE_SCALES)
    drop_zero_advantage: bool = _opt(True, "skip trajectories whose advantage is 0 (all-same groups)",
                                     kind=bool)
    invalid_attempts: str = _opt("episode_advantage", "invalid (unparseable) attempts: train on them "
                                 "with the episode's advantage, or drop them", kind=str,
                                 choices=INVALID_ATTEMPT_POLICIES)

    # ---------------------------------------------------------------- what gets trained
    adapter: str = _opt("lora", "lora: train a LoRA adapter (fits a V100, cheap checkpoints); "
                                "full: all weights (not implemented)", kind=str, choices=ADAPTERS)
    lora_rank: int = _opt(16, kind=int)
    lora_alpha: int = _opt(32, kind=int)
    lora_target_modules: list = _opt(help="modules LoRA is applied to",
                                     factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj",
                                                      "gate_proj", "up_proj", "down_proj"],
                                     kind="str_list")

    # ---------------------------------------------------------------- optimisation
    learning_rate: float = _opt(1e-5, kind=float)
    ppo_epochs: int = _opt(1, "passes over one iteration's samples (1 = strictly on-policy)", kind=int)
    minibatch_size: int = _opt(64, "samples (model calls) per optimizer step", kind=int)
    micro_batch_size: int = _opt(2, "samples per forward/backward; prompts are up to ~4k tokens", kind=int)
    clip_eps: float = _opt(0.2, "PPO/GRPO ratio clip", kind=float)
    kl_coef: float = _opt(0.04, "KL penalty to the frozen reference model (0 disables it and the "
                                "reference forward pass)", kind=float)
    loss_aggregation: str = _opt("token_mean", "token_mean: every completion token weighs the same "
                                 "(DAPO); sequence_mean: every model call weighs the same (GRPO paper)",
                                 kind=str, choices=LOSS_AGGREGATIONS)
    max_grad_norm: float = _opt(1.0, kind=float)
    recompute_old_logprobs: bool = _opt(True, "recompute old logprobs with the training model instead "
                                        "of trusting vLLM's (fp16 numerics differ between engines)",
                                        kind=bool)
    gradient_checkpointing: bool = _opt(True, kind=bool)

    # ---------------------------------------------------------------- eval / checkpoints / engine
    eval_every: int = _opt(10, "greedy eval on eval_seeds every N iterations (0 = never)", kind=int)
    eval_seeds: str = _opt("0-19", "same seeds as configs/baseline_v1.json, so curves start at the "
                                   "baseline number", kind=str)
    save_every: int = _opt(1, "keep a permanent checkpoint every N iterations (for the "
                              "representation analysis); the rollout engine is synced every iteration",
                           kind=int)
    vllm_gpu_memory_utilization: float = _opt(0.3, "vLLM shares the GPU with the training model", kind=float)

    def validate(self, where: str) -> None:
        _check_choices(self, where)
        if self.k < 2:
            raise ConfigError(f"{where}: k must be >= 2 (a group of 1 has advantage 0)")
        if self.temperature != 1.0 or self.top_p != 1.0:
            # policy/llm.py records RAW logprobs (no temperature / top-p). They equal the sampling
            # distribution only at T=1, top_p=1. Supporting other values means recomputing logprobs
            # under logits/T and handling the top-p truncation -- not worth it for now.
            raise ConfigError(f"{where}: temperature and top_p must both be 1.0 for training")
        if self.minibatch_size < 1 or self.micro_batch_size < 1 or self.ppo_epochs < 1:
            raise ConfigError(f"{where}: minibatch_size, micro_batch_size and ppo_epochs must be >= 1")
        if self.clip_eps <= 0 or self.kl_coef < 0 or self.learning_rate <= 0:
            raise ConfigError(f"{where}: clip_eps and learning_rate must be > 0, kl_coef >= 0")
        if self.seeds_per_iteration > self.train_seed_pool:
            raise ConfigError(f"{where}: seeds_per_iteration exceeds train_seed_pool")
        eval_seeds = set(parse_seeds(self.eval_seeds))
        if any(self.train_seed_start <= s < self.train_seed_start + self.train_seed_pool for s in eval_seeds):
            raise ConfigError(f"{where}: eval_seeds overlap the training seed pool")
        if not 0 < self.vllm_gpu_memory_utilization < 1:
            raise ConfigError(f"{where}: vllm_gpu_memory_utilization must be in (0, 1)")


TOP = {"description", "notes", "seed", "model", "env", "grpo"}


def load(path: str | Path) -> tuple[ModelConfig, EnvConfig, GRPOConfig, int, dict]:
    """Read and validate a GRPO config. Returns (model, env, grpo, seed, raw dict)."""
    try:
        raw = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise ConfigError(f"{path}: {e}") from None
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be an object")
    if set(raw) - TOP:
        raise ConfigError(f"{path}: unknown top-level key(s) {sorted(set(raw) - TOP)} (allowed: {sorted(TOP)})")
    if not isinstance(raw.get("seed"), int):
        raise ConfigError(f'{path}: "seed" (int) is required')
    model = from_dict(ModelConfig, raw.get("model"), f"{path}: model")
    if model.backend != "vllm":
        raise ConfigError(f"{path}: model.backend must be vllm for training rollouts")
    env = from_dict(EnvConfig, raw.get("env"), f"{path}: env")
    grpo = from_dict(GRPOConfig, raw.get("grpo"), f"{path}: grpo")
    return model, env, grpo, raw["seed"], raw
