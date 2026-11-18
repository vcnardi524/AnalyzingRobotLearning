"""Group-relative advantages (the "G" and "R" in GRPO). Standard library only.

A group is the K rollouts that share one ``meta.group_id`` (same env seed, same iteration). Each
trajectory gets ONE scalar advantage from its episode reward relative to its group. Every token
the model generated during that episode gets that advantage (see samples.py). The reward is
sparse and episode-level, so there is no per-step credit assignment.
"""

from __future__ import annotations

from statistics import mean, pstdev

STD_EPS = 1e-6


def episode_reward(traj: dict, source: str = "env") -> float:
    s = traj["summary"]
    if source == "success":
        return 1.0 if s["success"] else 0.0
    if source == "env":
        # BabyAI: 1 - 0.9 * (steps / env max_steps) on success, 0 otherwise. Rewards faster solutions.
        return float(s["total_reward"])
    raise ValueError(f"unknown reward source {source!r}")


def group_advantages(rewards: list[float], scale: str = "group_std") -> list[float]:
    """(r - mean) / std within one group, or just r - mean with scale="none".

    Uses the population std (TRL uses the sample std; the difference is a constant factor per group
    size). A group whose rewards are all equal gets all-zero advantages: it carries no signal.
    """
    if not rewards:
        return []
    m = mean(rewards)
    centered = [r - m for r in rewards]
    if scale == "none":
        return centered
    if scale != "group_std":
        raise ValueError(f"unknown advantage scale {scale!r}")
    sd = pstdev(rewards)
    if sd < STD_EPS:
        return [0.0] * len(rewards)
    return [c / sd for c in centered]


def assign_advantages(trajectories: list[dict], reward_source: str = "env",
                      scale: str = "group_std") -> tuple[list[float], dict]:
    """Advantage per trajectory (same order as ``trajectories``) plus summary stats for logging."""
    groups: dict[str, list[int]] = {}
    for i, t in enumerate(trajectories):
        groups.setdefault(t["meta"]["group_id"], []).append(i)
    rewards = [episode_reward(t, reward_source) for t in trajectories]
    advantages = [0.0] * len(trajectories)
    n_zero = 0
    for idx in groups.values():
        advs = group_advantages([rewards[i] for i in idx], scale)
        n_zero += all(a == 0.0 for a in advs)
        for i, a in zip(idx, advs):
            advantages[i] = a
    stats = {
        "n_groups": len(groups),
        "n_zero_signal_groups": n_zero,  # all K rollouts got the same reward
        "reward_mean": mean(rewards) if rewards else None,
        "success_rate": mean(float(t["summary"]["success"]) for t in trajectories) if trajectories else None,
    }
    return advantages, stats
