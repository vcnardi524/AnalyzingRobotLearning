"""Group-relative advantages (the "G" and "R" in GRPO). Standard library only.

A group is the K rollouts that share one ``meta.group_id`` (same env seed, same iteration).

Two modes:

``episode``  (plain GRPO) ONE scalar advantage per trajectory from its episode return relative to
    its group. Every token the model generated during that episode gets that advantage.

``gigpo``  (GiGPO, Feng et al. 2025, "Group-in-Group Policy Optimization for LLM Agent Training")
    episode advantage + step_weight * step advantage. The step advantage compares the discounted
    return-to-go of a step with the returns-to-go of all OTHER steps in the same group taken from
    the IDENTICAL state ("anchor state", keyed by the observation text). This is what makes dense
    rewards useful: it credits individual decisions, not just whole episodes. It needs identical
    states to recur across rollouts. With full observability and one env seed per group, they do
    (every rollout starts from the same state, and states repeat whenever trajectories cross).
    Steps are keyed by the observation text alone, not the whole prompt, so a history in the
    prompt (e.g. previous actions) does not split them. A state seen only once gets step advantage 0.

A step's reward is the env reward plus the shaping term that training/rewards.py logs in
``step["info"]["shaping"]``.
"""

from __future__ import annotations

from statistics import mean, pstdev

STD_EPS = 1e-6


def step_rewards(traj: dict) -> list[float]:
    """Env reward + dense shaping, per recorded step."""
    return [float(s["reward"]) + float(s.get("info", {}).get("shaping", 0.0)) for s in traj["steps"]]


def episode_reward(traj: dict, source: str = "env") -> float:
    s = traj["summary"]
    if source == "shaped":
        return sum(step_rewards(traj))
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


def returns_to_go(rewards: list[float], gamma: float) -> list[float]:
    out, g = [0.0] * len(rewards), 0.0
    for t in range(len(rewards) - 1, -1, -1):
        g = rewards[t] + gamma * g
        out[t] = g
    return out


def gigpo_advantages(trajectories: list[dict], gamma: float = 0.95, step_weight: float = 1.0,
                     scale: str = "group_std") -> tuple[list[list[float]], dict]:
    """Per-step advantages (one list per trajectory, one value per recorded step) plus stats.

    A(i, t) = A_episode(i) + step_weight * A_step(i, t)
      A_episode: group-relative advantage of the undiscounted shaped episode return
      A_step:    group-relative advantage of the discounted return-to-go among the steps of the same
                 env-seed group taken from the same state (same obs_text)
    """
    ep_rewards = [sum(step_rewards(t)) for t in trajectories]
    rtg = [returns_to_go(step_rewards(t), gamma) for t in trajectories]

    groups: dict[str, list[int]] = {}
    anchors: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for i, traj in enumerate(trajectories):
        gid = traj["meta"]["group_id"]
        groups.setdefault(gid, []).append(i)
        for t, step in enumerate(traj["steps"]):
            anchors.setdefault((gid, step["obs_text"]), []).append((i, t))

    ep_adv = [0.0] * len(trajectories)
    n_zero = 0
    for idx in groups.values():
        advs = group_advantages([ep_rewards[i] for i in idx], scale)
        n_zero += all(a == 0.0 for a in advs)
        for i, a in zip(idx, advs):
            ep_adv[i] = a

    step_adv = [[0.0] * len(t["steps"]) for t in trajectories]
    n_shared, n_steps = 0, sum(len(t["steps"]) for t in trajectories)
    for members in anchors.values():
        if len(members) < 2:
            continue
        n_shared += len(members)
        for (i, t), a in zip(members, group_advantages([rtg[i][t] for i, t in members], scale)):
            step_adv[i][t] = a

    out = [[ep_adv[i] + step_weight * a for a in step_adv[i]] for i in range(len(trajectories))]
    stats = {
        "n_groups": len(groups),
        "n_zero_signal_groups": n_zero,
        "reward_mean": mean(ep_rewards) if ep_rewards else None,
        "env_reward_mean": mean(float(t["summary"]["total_reward"]) for t in trajectories) if trajectories else None,
        "success_rate": mean(float(t["summary"]["success"]) for t in trajectories) if trajectories else None,
        "frac_steps_with_anchor_group": n_shared / n_steps if n_steps else None,
    }
    return out, stats
