"""GRPO settings and their defaults, defined once (same pattern as runner/config.py).

Standard library only (slurms/resolve.py validates experiments on the login node with ``python3 -I``).
A training experiment is an experiments/<name>.json with "task": "training":

    {"description": "...", "notes": "...", "task": "training", "seed": 0,
     "model": {...ModelConfig...}, "env": {...EnvConfig...},
     "grpo":  {...GRPOConfig...},  "slurm": {...SlurmConfig...},
     "runs": [{"name": "distance", "grpo": {"shaping": "distance"}}, ...]}

Every run is its own Slurm job (one GPU). A run may override "seed", "model", "env", "grpo" and "slurm".
Launch with ./run.sh <name>; see docs/grpo_plan.md.
"""

from __future__ import annotations

from dataclasses import dataclass

from runner.config import FULL_OBS_FORMATS, ConfigError, EnvConfig, ModelConfig, SlurmConfig, _check_choices, _opt, parse_seeds

REWARD_SOURCES = ("env", "success", "shaped")
SHAPINGS = ("none", "distance", "semantic")  # implemented in training/rewards.py
ADVANTAGE_MODES = ("episode", "gigpo")
ADVANTAGE_SCALES = ("group_std", "none")
LOSS_AGGREGATIONS = ("token_mean", "sequence_mean")
INVALID_ATTEMPT_POLICIES = ("penalize", "drop", "episode_advantage")
ADAPTERS = ("lora", "full")


@dataclass
class GRPOConfig:
    # ---------------------------------------------------------------- rollouts (one iteration)
    iterations: int = _opt(80, "collect -> update cycles", kind=int)
    seeds_per_iteration: int = _opt(8, "env seeds (task conditions) per iteration = GRPO groups", kind=int)
    k: int = _opt(8, "rollouts per env seed (GRPO group size)", kind=int)
    train_seed_start: int = _opt(100_000, "train env seeds come from [start, start + pool), disjoint "
                                          "from the eval seeds", kind=int)
    train_seed_pool: int = _opt(100_000, "size of the training seed pool", kind=int)
    temperature: float = _opt(1.0, "must be 1.0: stored logprobs are raw (untempered), see validate()",
                              kind=float)
    top_p: float = _opt(1.0, "must be 1.0 for the same reason", kind=float)
    reasoning: bool = _opt(False, "chain of thought during training rollouts", kind=bool)

    # ---------------------------------------------------------------- reward / advantage
    shaping: str = _opt("none", "dense reward shaping (training/rewards.py)", kind=str, choices=SHAPINGS)
    shaping_coef: float = _opt(1.0, "multiplies the shaping term", kind=float)
    reward: str = _opt("shaped", "episode return for the episode-level advantage: env (BabyAI sparse "
                                 "reward), success (1/0) or shaped (env + shaping)", kind=str,
                       choices=REWARD_SOURCES)
    advantage_mode: str = _opt("gigpo", "episode: one advantage per episode (GRPO); gigpo: + step-level "
                                        "advantage among identical states (needs a full observation format)",
                               kind=str, choices=ADVANTAGE_MODES)
    step_gamma: float = _opt(0.95, "gigpo: discount for step-level returns-to-go", kind=float)
    step_weight: float = _opt(1.0, "gigpo: weight of the step-level advantage", kind=float)
    advantage_scale: str = _opt("group_std", "group_std: (r - mean)/std (GRPO); none: r - mean "
                                             "(Dr. GRPO)", kind=str, choices=ADVANTAGE_SCALES)
    drop_zero_advantage: bool = _opt(True, "skip samples whose advantage is exactly 0", kind=bool)
    invalid_attempts: str = _opt("penalize", "invalid (unparseable) attempts. penalize (default): train on them "
                                 "with advantage -invalid_penalty, whatever the episode's outcome, so malformed "
                                 "outputs are always pushed down and never up. drop: don't train on them (the "
                                 "2026-11-21 1.5B pilot went from 5 to 53 percent invalid in two updates: nothing "
                                 "pushes them down). episode_advantage: the step's advantage (7B runs before "
                                 "2026-11-20; it REINFORCES malformed outputs in successful episodes, since a "
                                 "retry costs no env step)", kind=str, choices=INVALID_ATTEMPT_POLICIES)
    invalid_penalty: float = _opt(1.0, "penalize: invalid attempts get advantage -invalid_penalty (1.0 = one "
                                       "group standard deviation with advantage_scale group_std)", kind=float)

    # ---------------------------------------------------------------- what gets trained
    adapter: str = _opt("lora", "lora: train a LoRA adapter; full: all weights (not implemented)",
                        kind=str, choices=ADAPTERS)
    lora_rank: int = _opt(64, "higher rank = more room for the representations to move", kind=int)
    lora_alpha: int = _opt(128, kind=int)
    lora_target_modules: list = _opt(help="modules LoRA is applied to",
                                     factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj",
                                                      "gate_proj", "up_proj", "down_proj"],
                                     kind="str_list")

    # ---------------------------------------------------------------- optimisation
    learning_rate: float = _opt(2e-5, kind=float)
    ppo_epochs: int = _opt(1, "passes over one iteration's samples (1 = strictly on-policy)", kind=int)
    minibatch_size: int = _opt(128, "samples (model calls) per optimizer step", kind=int)
    micro_batch_size: int = _opt(8, "samples per forward/backward", kind=int)
    clip_eps: float = _opt(0.2, "PPO/GRPO ratio clip", kind=float)
    kl_coef: float = _opt(0.0, "KL penalty to the frozen pretrained model (0 also skips the reference "
                               "forward pass; a KL anchor would also limit representation change)",
                          kind=float)
    loss_aggregation: str = _opt("token_mean", "token_mean: every completion token weighs the same "
                                 "(DAPO); sequence_mean: every model call weighs the same (GRPO paper)",
                                 kind=str, choices=LOSS_AGGREGATIONS)
    max_grad_norm: float = _opt(1.0, kind=float)
    recompute_old_logprobs: bool = _opt(True, "recompute old logprobs with the training model instead "
                                        "of trusting vLLM's (numerics differ between engines)", kind=bool)
    gradient_checkpointing: bool = _opt(True, kind=bool)
    max_update_samples: int | None = _opt(None, "cap on the samples (model calls) one update trains on; null = "
                                          "no cap. Above it, every positive-advantage sample is kept and the rest "
                                          "are randomly subsampled, with their loss weighted up by (available / "
                                          "kept) so the update matches the uncapped one on average "
                                          "(training/samples.py cap_samples). Bounds the update time on "
                                          "long-episode levels (576-step mazes)", kind="opt_int")

    # ---------------------------------------------------------------- curriculum (training/curriculum.py)
    curriculum: list = _opt(help="stages, one level each, trained in order: [{\"id\": env id, optional "
                            "\"max_steps\", \"threshold\", \"min_iterations\", \"max_iterations\", "
                            "\"seeds_per_iteration\"}, ...]. Empty = no curriculum: train on env.id. With a "
                            "curriculum, env.id is not used and iterations is the whole run's budget",
                            factory=list, kind="dict_list")
    stage_threshold: float = _opt(0.7, "move to the next stage once the mean SAMPLED success of the last "
                                       "stage_window iterations reaches this", kind=float)
    stage_window: int = _opt(3, "iterations averaged for the threshold (3 x 64 episodes: about +-3 percent)",
                             kind=int)
    stage_min_iterations: int = _opt(3, "iterations a stage gets at least, before it can pass", kind=int)
    stage_max_iterations: int = _opt(40, "iterations after which a stage that has not passed counts as stalled",
                                     kind=int)
    on_stage_stall: str = _opt("stop", "a stalled stage (max iterations, or max_no_signal_iterations in a row "
                               "with nothing to train on): stop (default) = end the run (exit 5); advance = go "
                               "on to the next stage", kind=str, choices=("stop", "advance"))
    stage_checkpoint_schedule: str = _opt("1,2,4,8,16,32", "curriculum: iterations within each stage (1 = its "
                                          "first) whose adapter is kept; every stage's last iteration is kept "
                                          "too", kind=str)
    stage_eval_every: int = _opt(8, "curriculum: greedy eval on the current level + eval_envs every N "
                                    "iterations within a stage (0 = only at stage ends)", kind=int)
    eval_envs: list = _opt(help="curriculum: levels evaluated at EVERY eval besides the stage levels, e.g. the "
                           "test level: [{\"id\": env id, optional \"max_steps\"}]. At iteration 0 and at each "
                           "stage end, the eval covers every stage up to the next one plus these",
                           factory=list, kind="dict_list")

    # ---------------------------------------------------------------- eval / checkpoints / engine
    eval_seeds: str = _opt("0-49", "greedy eval seeds (disjoint from training)", kind=str)
    save_rollouts: str = _opt("latest", "training episodes (rollouts/iter_NNNN.jsonl, ~20 KB per step: every "
                              "prompt is stored as messages, text and token ids). latest (default) = keep only the "
                              "newest iteration's file; all = keep every iteration (~50 MB per PickupDist "
                              "iteration, ~600 MB per 576-step maze iteration); none = don't write them. Their "
                              "per-iteration summary (success, lengths, actions, invalid rate) is in metrics.jsonl "
                              "either way", kind=str, choices=("latest", "all", "none"))
    episode_files: str = _opt("slim", "format of the saved episode files (rollouts/ and eval/): slim (default) = "
                              "without the stored prompts (each prompt is stored 3 ways: ~90 percent of the "
                              "file; rebuildable from the saved observations) and gzipped (.jsonl.gz), ~10-20x "
                              "smaller; full = everything, plain .jsonl (evaluation/run_episode.py "
                              "slim_episode)", kind=str, choices=("slim", "full"))
    checkpoint_schedule: str = _opt("0,1,2,4,8,12,16,24,32,48,64,80",
                                    "iterations whose LoRA adapter is kept for the representation "
                                    "analysis, with a greedy eval at each; denser early, where "
                                    "representations move most. The final iteration is always added.",
                                    kind=str)
    vllm_gpu_memory_utilization: float = _opt(0.35, "fraction of the GPU vLLM may take; the training "
                                              "model shares the same GPU", kind=float)
    max_no_signal_iterations: int = _opt(3, "stop the run (exit 4) after this many CONSECUTIVE iterations "
                                         "with no trainable sample (every advantage 0, e.g. a collapsed policy) "
                                         "instead of burning GPU time; 0 = never", kind=int)
    # ---------------------------------------------------------------- branching / controlled replicates
    init_from: str | None = _opt(None, "start from this checkpoint dir (adapter + optimizer state if present) instead "
                                       "of the base model: the branching design forks several runs from one warm-up",
                                 kind="opt_str")
    init_iteration: int = _opt(0, "iteration number of init_from; training continues at init_iteration + 1 so the "
                                  "training rooms continue the same schedule", kind=int)
    sampling_seed_offset: int = _opt(0, "changes ONLY the rollout sampling seeds (not the training rooms, not the init): "
                                        "isolates sampling noise", kind=int)
    time_budget_h: float = _opt(0.0, "stop cleanly (resumable) once the next iteration would not fit; "
                                     "0 = no limit. run.sh sets it from slurm.time minus TIME_MARGIN_H", kind=float)

    def validate(self, where: str) -> None:
        _check_choices(self, where)
        if self.k < 2:
            raise ConfigError(f"{where}: k must be >= 2 (a group of 1 has advantage 0)")
        if self.temperature != 1.0 or self.top_p != 1.0:
            # policy/llm.py records RAW logprobs (no temperature / top-p); they equal the sampling
            # distribution only at T=1, top_p=1.
            raise ConfigError(f"{where}: temperature and top_p must both be 1.0 for training")
        if self.minibatch_size < 1 or self.micro_batch_size < 1 or self.ppo_epochs < 1:
            raise ConfigError(f"{where}: minibatch_size, micro_batch_size and ppo_epochs must be >= 1")
        if self.clip_eps <= 0 or self.kl_coef < 0 or self.learning_rate <= 0:
            raise ConfigError(f"{where}: clip_eps and learning_rate must be > 0, kl_coef >= 0")
        if self.invalid_penalty <= 0:
            raise ConfigError(f"{where}: invalid_penalty must be > 0")
        if not 0 < self.step_gamma <= 1:
            raise ConfigError(f"{where}: step_gamma must be in (0, 1]")
        if self.seeds_per_iteration > self.train_seed_pool:
            raise ConfigError(f"{where}: seeds_per_iteration exceeds train_seed_pool")
        try:
            eval_seeds = set(parse_seeds(self.eval_seeds))
            self.checkpoints()
        except ValueError:
            raise ConfigError(f"{where}: eval_seeds / checkpoint_schedule must look like '0-49' or '0,1,2'") from None
        if any(self.train_seed_start <= s < self.train_seed_start + self.train_seed_pool for s in eval_seeds):
            raise ConfigError(f"{where}: eval_seeds overlap the training seed pool")
        if not 0 < self.vllm_gpu_memory_utilization < 1:
            raise ConfigError(f"{where}: vllm_gpu_memory_utilization must be in (0, 1)")
        if (self.init_from is None) != (self.init_iteration == 0) or self.init_iteration >= self.iterations:
            raise ConfigError(f"{where}: init_from and init_iteration go together, and init_iteration < iterations")
        if self.shaping != "none" and self.reward != "shaped" and self.advantage_mode == "episode":
            raise ConfigError(f"{where}: shaping {self.shaping!r} has no effect with reward={self.reward!r} "
                              f"and advantage_mode='episode'")
        if self.max_update_samples is not None and self.max_update_samples < self.minibatch_size:
            raise ConfigError(f"{where}: max_update_samples must be >= minibatch_size (or null for no cap)")
        if self.stage_window < 1 or self.stage_eval_every < 0:
            raise ConfigError(f"{where}: stage_window must be >= 1 and stage_eval_every >= 0")
        try:
            self.stages()
            self.eval_env_list()
            self.stage_checkpoints()
        except ValueError as e:
            raise ConfigError(f"{where}: {e}") from None
        if self.eval_envs and not self.curriculum:
            raise ConfigError(f"{where}: eval_envs is for curriculum runs (a single-level run evaluates env.id)")
        if self.curriculum and self.shaping != "none":
            raise ConfigError(f"{where}: a curriculum needs shaping 'none' (training/rewards.py shapes PickupDist-"
                              f"style single-object missions only; door and PutNext levels have no such target)")

    def checkpoints(self) -> set[int]:
        return {i for i in parse_seeds(self.checkpoint_schedule) if i <= self.iterations} | {0, self.iterations}

    # ---------------------------------------------------------------- curriculum helpers
    def stages(self):
        from training.curriculum import parse_stages

        return parse_stages(self.curriculum, self.stage_threshold, self.stage_min_iterations,
                            self.stage_max_iterations)

    def eval_env_list(self):
        from training.curriculum import parse_eval_envs

        return parse_eval_envs(self.eval_envs)

    def stage_checkpoints(self) -> set[int]:
        out = set(parse_seeds(self.stage_checkpoint_schedule))
        if 0 in out:
            raise ValueError("stage_checkpoint_schedule counts from 1 (a stage's first iteration); "
                             "a stage's start is the previous stage's end, which is always kept")
        return out


TIME_MARGIN_H = 0.5  # stop this long before the Slurm limit, so checkpoints are written before a kill


def check_run(model: ModelConfig, env: EnvConfig, grpo: GRPOConfig, where: str) -> None:
    """Cross-section rules for one training run (each section is already valid on its own)."""
    if model.backend != "vllm":
        raise ConfigError(f"{where}: model.backend must be vllm for training rollouts")
    # GiGPO groups steps by their observation text (training/advantages.py). With a full view that text IS the
    # environment state, so steps from the same state are comparable even when their prompts carry different
    # histories (e.g. history_format "actions"). A partial view is not the state: two identical 7x7 views can be
    # different rooms, so the step-level comparison would be wrong.
    if grpo.advantage_mode == "gigpo" and env.obs_format not in FULL_OBS_FORMATS:
        raise ConfigError(f"{where}: advantage_mode gigpo needs a full observation format {FULL_OBS_FORMATS} "
                          f"(steps are grouped by observation, which must be the whole state); use 'episode'")
    # Shaping (training/rewards.py) is computed from the true env state, never from the observation, so it
    # works with partial views too; with a partial view the policy just can't always see what it is rewarded for.


def check_slurm(slurm: SlurmConfig, where: str) -> None:
    """Resources for one training job: one GPU, and long enough for the stop margin."""
    if slurm.gpus != 1:
        raise ConfigError(f"{where}: slurm.gpus must be 1 (training uses one GPU)")
    if time_budget_h(slurm) <= 0:
        raise ConfigError(f"{where}: slurm.time must be longer than {TIME_MARGIN_H} h (the stop margin)")


def time_budget_h(slurm: SlurmConfig) -> float:
    """Hours the training loop may use: the Slurm limit minus the margin (it then stops resumably)."""
    from runner.config import time_to_hours

    return time_to_hours(slurm.time) - TIME_MARGIN_H
