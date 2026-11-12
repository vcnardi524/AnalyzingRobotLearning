"""Baseline metrics over a list of saved trajectories."""

from __future__ import annotations

from collections import Counter
from statistics import mean, median


def _stats(xs: list[float]) -> dict:
    if not xs:
        return {"mean": None, "median": None, "min": None, "max": None}
    return {"mean": mean(xs), "median": median(xs), "min": min(xs), "max": max(xs)}


def compute_metrics(trajectories: list[dict]) -> dict:
    sums = [t["summary"] for t in trajectories]
    attempts = [a for t in trajectories for s in t["steps"] for a in s["attempts"]]
    step_latencies = [s["latency_s"] for t in trajectories for s in t["steps"]]
    n_attempts = len(attempts)
    n_invalid = sum(1 for a in attempts if not a["parse_ok"])
    groups: dict[str, list[bool]] = {}
    for t in trajectories:
        groups.setdefault(t["meta"]["group_id"], []).append(t["summary"]["success"])
    return {
        "n_episodes": len(sums),
        "success_rate": mean(s["success"] for s in sums) if sums else None,
        "episode_length": _stats([s["length"] for s in sums]),
        "total_reward": _stats([s["total_reward"] for s in sums]),
        "termination_reasons": dict(Counter(s["termination_reason"] for s in sums)),
        "invalid_rate_per_attempt": n_invalid / n_attempts if n_attempts else None,
        "episodes_with_invalid": sum(1 for s in sums if s["invalid_count"] > 0),
        "parse_errors": dict(Counter(a["parse_error"] for a in attempts if not a["parse_ok"])),
        "action_counts": dict(Counter(a["action_name"] for a in attempts if a["parse_ok"])),
        "step_latency_s": _stats(step_latencies),
        "episode_latency_s": _stats([s["episode_latency_s"] for s in sums]),
        "prompt_tokens_total": sum(s["n_prompt_tokens"] for s in sums),
        "completion_tokens_total": sum(s["n_completion_tokens"] for s in sums),
        "completion_tokens_per_attempt": _stats([a["n_completion_tokens"] for a in attempts
                                                 if a["n_completion_tokens"] is not None]),
        # GRPO-relevant: groups where all rollouts got the same outcome give no signal.
        "n_groups": len(groups),
        "groups_with_mixed_success": sum(1 for v in groups.values() if len(set(v)) > 1),
    }


def format_summary(m: dict) -> str:
    def f(x):
        return "n/a" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))

    return "\n".join([
        f"episodes:            {m['n_episodes']}",
        f"success rate:        {f(m['success_rate'])}",
        f"episode length:      mean {f(m['episode_length']['mean'])}, median {f(m['episode_length']['median'])}",
        f"termination reasons: {m['termination_reasons']}",
        f"invalid rate:        {f(m['invalid_rate_per_attempt'])} per attempt, "
        f"{m['episodes_with_invalid']} episodes with any invalid; errors {m['parse_errors']}",
        f"actions:             {m['action_counts']}",
        f"step latency (s):    mean {f(m['step_latency_s']['mean'])}, median {f(m['step_latency_s']['median'])}",
        f"episode latency (s): mean {f(m['episode_latency_s']['mean'])}",
        f"tokens:              {m['prompt_tokens_total']} prompt, {m['completion_tokens_total']} completion",
        f"groups:              {m['n_groups']} ({m['groups_with_mixed_success']} with mixed success)",
    ])
