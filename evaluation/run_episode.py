"""The interaction loop: policy <-> MiniGrid, recording a GRPO-ready trajectory.

``run_group`` runs K independent rollouts from the *same* task condition (same
env id + env seed). At every step it collects the prompts of all still-active
rollouts and sends them to the policy in one batched call. ``run_episode`` is
just ``k=1``. ``run_groups`` does the same for several env seeds at once (all
seeds x K rollouts share each batched call), which is what GRPO training uses.
No advantages or policy updates are computed here.

Invalid-output policy (consistent everywhere): if the output does not parse to
an allowed action, the env is NOT stepped; the model is re-prompted with a
correction note, up to ``max_retries`` times for that step. If it is still
invalid the episode ends with termination_reason "invalid_termination".
All attempts (valid or not) are recorded.

Termination reasons:
  success              env terminated with reward > 0 (env is authoritative)
  env_terminated       env terminated with reward == 0 (task failure)
  env_truncated        env hit its own step limit
  step_limit           our configured max_steps cap was reached first
  invalid_termination  too many invalid outputs at one step
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from typing import Callable

from environments.minigrid_wrapper import AgentObs, MiniGridEnv
from environments.observation_encoder import encode
from policy.action_parser import ALL_ACTIONS, parse
from policy.llm import Policy, PolicyOutput, PolicyRequest
from policy.prompt import build_messages, correction_message
from runner.config import EnvConfig, RunConfig


@dataclass
class EpisodeConfig:
    """Per-episode settings. Defaults (and documentation) come from runner/config.py."""
    max_steps: int = EnvConfig.max_steps
    history_len: int | None = EnvConfig.history_len
    max_retries: int = EnvConfig.max_retries
    allowed_actions: tuple[str, ...] = ALL_ACTIONS
    reasoning: bool = RunConfig.reasoning
    obs_format: str = EnvConfig.obs_format
    history_format: str = EnvConfig.history_format
    answer_example: str = EnvConfig.answer_example


def request_seed(sample_seed: int, t: int, attempt: int) -> int:
    """Deterministic per-request sampling seed."""
    return (sample_seed * 1_000_003 + t * 1_009 + attempt) % (2**31 - 1)


class _Rollout:
    def __init__(self, env: MiniGridEnv, env_seed: int, rollout_idx: int, sample_seed: int, group_id: str,
                 obs_format: str, history_format: str):
        self.env = env
        self.obs_format = obs_format
        self.obs: AgentObs = env.reset(env_seed)
        self.obs_text = encode(self.obs, obs_format)
        self.history: list[tuple[str, str]] = []  # (obs_text the agent saw, action it took)
        self.attempts: list[dict] = []
        self.correction: str | None = None
        self.sample_seed = sample_seed
        self.done = False
        self.t0 = time.perf_counter()
        self.traj = {
            "meta": {
                "env_id": env.env_id,
                "env_kwargs": env.env_kwargs,
                "env_max_steps": env.max_steps,
                "env_seed": env_seed,
                "group_id": group_id,
                "rollout_idx": rollout_idx,
                "sample_seed": sample_seed,
                "instruction": self.obs.mission,
                "obs_format": obs_format,
                "history_format": history_format,
                "initial_obs_text": self.obs_text,
                "initial_debug_state": env.debug_state(),  # logging only; never shown to the policy
            },
            "steps": [],
            "summary": None,
        }

    @property
    def t(self) -> int:
        return len(self.traj["steps"])


def _attempt_record(messages, out: PolicyOutput, res) -> dict:
    return {
        "messages": messages,
        "prompt_text": out.prompt_text,
        "prompt_token_ids": out.prompt_token_ids,
        "raw_output": out.text,
        "thought": res.thought,
        "token_ids": out.token_ids,
        "logprobs": out.logprobs,
        "finish_reason": out.finish_reason,
        "n_prompt_tokens": out.n_prompt_tokens,
        "n_completion_tokens": out.n_completion_tokens,
        "latency_s": out.latency_s,
        "batch_size": out.batch_size,
        "parse_ok": res.ok,
        "parse_error": res.error,
        "action_name": res.action_name,
    }


def _finish(r: _Rollout, reason: str) -> None:
    steps = r.traj["steps"]
    attempts = [a for s in steps for a in s["attempts"]]
    r.traj["summary"] = {
        "success": reason == "success",
        "termination_reason": reason,
        "length": sum(1 for s in steps if s["action_id"] is not None),
        "total_reward": sum(s["reward"] for s in steps),
        "invalid_count": sum(1 for a in attempts if not a["parse_ok"]),
        "n_attempts": len(attempts),
        "episode_latency_s": time.perf_counter() - r.t0,
        "model_latency_s": sum(a["latency_s"] for a in attempts),
        "n_prompt_tokens": sum(a["n_prompt_tokens"] or 0 for a in attempts),
        "n_completion_tokens": sum(a["n_completion_tokens"] or 0 for a in attempts),
    }
    r.done = True


def run_group(
    env_factory: Callable[[], MiniGridEnv],
    policy: Policy,
    env_seed: int,
    k: int = 1,
    cfg: EpisodeConfig | None = None,
    sample_seed_base: int = 0,
    group_id: str | None = None,
) -> list[dict]:
    return run_groups(env_factory, policy, [(env_seed, group_id or uuid.uuid4().hex[:12], sample_seed_base)],
                      k, cfg)


def run_groups(
    env_factory: Callable[[], MiniGridEnv],
    policy: Policy,
    groups: list[tuple[int, str, int]],
    k: int = 1,
    cfg: EpisodeConfig | None = None,
) -> list[dict]:
    """K rollouts for each (env_seed, group_id, sample_seed_base), all stepped in lockstep.

    Rollout i of a group samples with seed sample_seed_base + i, exactly as in run_group, so a group
    gives the same trajectories whether it runs alone or batched with others (up to batch-dependent
    GPU numerics, see docs/running_experiments.md on reproducibility).
    """
    cfg = cfg or EpisodeConfig()
    rollouts = [_Rollout(env_factory(), env_seed, i, base + i, group_id, cfg.obs_format, cfg.history_format)
                for env_seed, group_id, base in groups for i in range(k)]

    while True:
        active = [r for r in rollouts if not r.done]
        if not active:
            break
        requests, messages = [], []
        for r in active:
            msgs = build_messages(r.obs.mission, r.obs_text, r.history, r.t, cfg.allowed_actions,
                                  cfg.reasoning, cfg.history_len, r.correction, cfg.obs_format,
                                  cfg.history_format, cfg.answer_example)
            messages.append(msgs)
            requests.append(PolicyRequest(msgs, request_seed(r.sample_seed, r.t, len(r.attempts))))
        outputs = policy.act_batch(requests)

        for r, msgs, out in zip(active, messages, outputs):
            res = parse(out.text, cfg.allowed_actions)
            r.attempts.append(_attempt_record(msgs, out, res))
            step = {"t": r.t, "obs_text": r.obs_text, "attempts": r.attempts,
                    "action_name": None, "action_id": None, "reward": 0.0,
                    "terminated": False, "truncated": False,
                    "latency_s": sum(a["latency_s"] for a in r.attempts)}

            if not res.ok:
                if len(r.attempts) <= cfg.max_retries:
                    r.correction = correction_message(out.text, res.error, cfg.reasoning, cfg.answer_example)
                    continue
                r.traj["steps"].append(step)  # no env step taken
                _finish(r, "invalid_termination")
                continue

            result = r.env.step(res.action_id)
            step.update(action_name=res.action_name, action_id=res.action_id, reward=result.reward,
                        terminated=result.terminated, truncated=result.truncated)
            if result.info:
                step["info"] = result.info  # e.g. shaped-reward terms (training/rewards.py)
            r.traj["steps"].append(step)
            r.history.append((r.obs_text, res.action_name))
            r.obs, r.obs_text = result.obs, encode(result.obs, r.obs_format)
            r.attempts, r.correction = [], None

            if result.terminated:
                _finish(r, "success" if result.reward > 0 else "env_terminated")
            elif result.truncated:
                _finish(r, "env_truncated")
            elif r.t >= cfg.max_steps:
                _finish(r, "step_limit")

    for r in rollouts:
        r.traj["meta"]["final_debug_state"] = r.env.debug_state()
        r.env.close()
    return [r.traj for r in rollouts]


def run_episode(env_factory, policy, env_seed, cfg=None, sample_seed=0, group_id=None) -> dict:
    return run_group(env_factory, policy, env_seed, 1, cfg, sample_seed, group_id)[0]


# The prompt of every model call, stored three ways (chat messages, rendered text, token ids). With a
# 16-step history that is ~2-3k tokens per step, ~90 percent of an episode file. Everything else (the
# observation text of each step, the output, its token ids and logprobs, the start/end grids) stays,
# so a prompt can be rebuilt with policy/prompt.build_messages from the episode's observations.
SLIM_DROP = ("messages", "prompt_text", "prompt_token_ids")


def slim_episode(traj: dict) -> dict:
    """A copy of ``traj`` without the stored prompts (SLIM_DROP). The original is not modified."""
    steps = [{**s, "attempts": [{k: v for k, v in a.items() if k not in SLIM_DROP} for a in s["attempts"]]}
             for s in traj["steps"]]
    return {**traj, "steps": steps, "slim": True}


def _open(path: str, mode: str):
    if path.endswith(".gz"):
        import gzip
        return gzip.open(path, mode + "t", encoding="utf-8")
    return open(path, mode)


def save_episodes(path: str, trajectories: list[dict], slim: bool = False) -> None:
    """Append episodes as JSON lines; a path ending in .gz is gzip-compressed. slim: drop the prompts."""
    with _open(path, "a") as f:
        for traj in trajectories:
            f.write(json.dumps(slim_episode(traj) if slim else traj) + "\n")


def load_episodes(path: str) -> list[dict]:
    """Episodes from a .jsonl or .jsonl.gz file (slim episodes have "slim": true and no prompts)."""
    with _open(path, "r") as f:
        return [json.loads(line) for line in f if line.strip()]
