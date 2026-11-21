"""Turn trajectories into training samples. Standard library only.

The baseline is stateless: every model call is a fresh (system, user) prompt that already contains
the history (previous views + actions). So each model call is its own independent sequence:

    prompt_token_ids  (observations, history: env-provided, never trained on)
    + completion_token_ids  (what the policy generated: these are the GRPO "actions")

No multi-turn masking inside a sequence is needed: the loss mask is simply "completion tokens".
One episode of T steps gives T samples (more if some steps had retries), all with the episode's
advantage.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StepSample:
    prompt_token_ids: list[int]
    completion_token_ids: list[int]
    advantage: float
    rollout_logprobs: list[float] | None  # from the rollout engine (vLLM, raw logprobs)
    old_logprobs: list[float] | None      # what the ratio uses; = rollout_logprobs unless recomputed
    group_id: str
    rollout_idx: int
    t: int
    attempt: int
    parse_ok: bool

    @property
    def n_completion(self) -> int:
        return len(self.completion_token_ids)


def build_samples(trajectories: list[dict], advantages: list,
                  invalid_attempts: str = "drop",
                  drop_zero_advantage: bool = True) -> list[StepSample]:
    """One sample per recorded model call (attempt).

    advantages: one entry per trajectory, either a float (same advantage for every step: plain GRPO)
    or a list with one float per recorded step (GiGPO). Retries of a step share that step's value.

    invalid_attempts:
      "drop"               (default) only train on attempts that parsed. The valid retry that follows
                           an invalid output is still trained on.
      "episode_advantage"  train on unparseable outputs too, with the step's advantage. A failed episode
                           then pushes its malformed outputs down, but a SUCCESSFUL one pushes them up:
                           a retry does not step the env, so an episode with a malformed output gets the
                           same return as the same episode without it.
    """
    if len(trajectories) != len(advantages):
        raise ValueError("one advantage per trajectory")
    if invalid_attempts not in ("episode_advantage", "drop"):
        raise ValueError(f"unknown invalid_attempts policy {invalid_attempts!r}")
    samples = []
    for traj, adv in zip(trajectories, advantages):
        per_step = list(adv) if isinstance(adv, (list, tuple)) else [adv] * len(traj["steps"])
        if len(per_step) != len(traj["steps"]):
            raise ValueError("per-step advantages must have one value per recorded step")
        meta = traj["meta"]
        for step, step_adv in zip(traj["steps"], per_step):
            if drop_zero_advantage and step_adv == 0.0:
                continue
            for j, a in enumerate(step["attempts"]):
                if not a["parse_ok"] and invalid_attempts == "drop":
                    continue
                if a["prompt_token_ids"] is None or a["token_ids"] is None:
                    raise ValueError("trajectory has no token ids; it was not produced by an LLM backend")
                if not a["token_ids"]:
                    continue  # empty completion: nothing to train
                samples.append(StepSample(
                    prompt_token_ids=list(a["prompt_token_ids"]),
                    completion_token_ids=list(a["token_ids"]),
                    advantage=float(step_adv),
                    rollout_logprobs=a["logprobs"],
                    old_logprobs=a["logprobs"],
                    group_id=meta["group_id"],
                    rollout_idx=meta["rollout_idx"],
                    t=step["t"],
                    attempt=j,
                    parse_ok=a["parse_ok"],
                ))
    return samples


def minibatches(samples: list[StepSample], size: int) -> list[list[StepSample]]:
    return [samples[i:i + size] for i in range(0, len(samples), size)]
