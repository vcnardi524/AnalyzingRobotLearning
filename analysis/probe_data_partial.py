"""Fixed probe states for PARTIALLY observed PickupDist, independent of any trained policy.

A partial-view prompt is the current 7x7 view (``text`` observation) plus the last ``history_len``
(view, action) pairs, so it depends on how the agent got there; placing the agent at random cells (as
analysis/probe_data.py does for the full view) would give an empty history, a prompt the models only
ever saw at step 0. Instead, every env seed is PLAYED by a fixed scripted policy:

    behaviour  with probability ``noise`` a random TURN_LEFT / TURN_RIGHT / MOVE_FORWARD, otherwise a
               BFS-optimal action; when it faces a target it does not pick it up but WANDERS for 3-8 random
               steps (starting with a turn away), so the episode continues and histories often contain the
               target and then lose sight of it (the room is small: a target is in view most of the time)
    horizon    ``horizon`` steps; ``per_episode`` states are drawn, half from the steps with no target in
               view (the memory concepts need them) and half from the others, each half spread over time,
               so prompts with every history length 0..history_len appear

The policy is seeded per env seed, so the states are identical for every probed model (CKA, the stage
classifier and the update analyses need the same inputs). Each state is rendered with exactly the
training renderer (policy/prompt.build_messages: obs_format "text", history_format "pairs") and
labelled from the TRUE env state.

Concepts: the full-view ones (analysis/probe_data.py CONCEPTS + EXTRA_CONCEPTS, same definitions), plus
three that only make sense with a partial view:
  target_visible     a target is in the current view                                    yes / no
  target_memory      no target in view now: was one in a view shown in the history?     seen / not_seen
  target_side        no target in view now: is the nearest target to the left or the right of the agent's
                     heading (sign of its sideways offset; 0 excluded)? Mostly behind-left vs behind-right,
                     so it can only come from the history                                   left / right

Each state also keeps the actions and positions that led to it, so analysis/perturb.py can replay an
edited room (partial_pairs below).
"""

from __future__ import annotations

import random

from analysis import probe_data
from environments.observation_encoder import encode
from policy.action_parser import ACTION_NAMES
from policy.prompt import build_messages
from training.rewards import ShapedEnv

ENV_ID = probe_data.ENV_ID
ACTIONS = probe_data.ACTIONS
MOVES = ("TURN_LEFT", "TURN_RIGHT", "MOVE_FORWARD")
PARTIAL_CONCEPTS = {
    "target_visible": {"kind": "classification", "group": "memory", "classes": ["yes", "no"]},
    "target_memory": {"kind": "classification", "group": "memory", "classes": ["seen", "not_seen"],
                      "doc": "no target in view now; was one visible in a view shown in the history"},
    "target_side": {"kind": "classification", "group": "memory", "classes": ["left", "right"],
                    "doc": "no target in view now; side of the nearest target relative to the heading"},
}
PROBE_CONCEPTS = {**probe_data.CONCEPTS, **PARTIAL_CONCEPTS}  # probed by the "probe" mode
CONCEPTS = {**PROBE_CONCEPTS, **probe_data.EXTRA_CONCEPTS}   # everything (reprobe, update_subspace, ...)


def new_env() -> ShapedEnv:
    return ShapedEnv(ENV_ID, "none", full_obs=False)


def target_in_view(env: ShapedEnv) -> bool:
    return any(env.u.agent_sees(x, y) for x, y in env.target_positions())


def pose(env: ShapedEnv) -> tuple[int, int, int]:
    u = env.u
    return int(u.agent_pos[0]), int(u.agent_pos[1]), int(u.agent_dir)


class Behaviour:
    """The scripted probe policy (see the module docstring); one instance per episode."""

    def __init__(self, seed: int, rng: random.Random, noise: float):
        self.seed, self.rng, self.noise, self.wander = seed, rng, noise, 0

    def __call__(self, env: ShapedEnv) -> str:
        rng = self.rng
        if self.wander > 0:
            self.wander -= 1
            return rng.choice(MOVES)
        x, y, d = pose(env)
        opt = probe_data._opt_actions(env, self.seed, x, y, d)
        if opt == ["PICKUP"]:  # facing a target: turn away and wander instead of ending the episode
            self.wander = rng.randint(3, 8)
            return rng.choice(("TURN_LEFT", "TURN_RIGHT"))
        if rng.random() < self.noise or not opt:
            return rng.choice(MOVES)
        return rng.choice(opt)


def play(seed: int, actions: list[str] | None = None, rng: random.Random | None = None, noise: float = 0.4,
         horizon: int = 32, env: ShapedEnv | None = None) -> list[dict]:
    """One trajectory: per step t, the observation text the agent saw, its pose, whether a target was in
    view and the action taken. Plays ``actions`` if given (replay), else the behaviour policy. If ``env``
    is given it must already be reset (and possibly edited); it is left at the last step's state."""
    own = env is None
    if own:
        env = new_env()
        obs = env.reset(seed)
    else:
        obs = env._obs(env.u.gen_obs())
    steps = []
    policy = Behaviour(seed, rng, noise) if actions is None else None
    n = len(actions) + 1 if actions is not None else horizon
    for t in range(n):
        rec = {"obs_text": encode(obs, "text"), "pose": pose(env), "visible": target_in_view(env)}
        if t == n - 1 and actions is not None:
            steps.append(rec)
            break
        a = actions[t] if actions is not None else policy(env)
        rec["action"] = a
        steps.append(rec)
        res = env.step(ACTION_NAMES[a])
        obs = res.obs
        if res.terminated or res.truncated:  # cannot happen with turns and moves only; guard anyway
            break
    if own:
        env.close()
    return steps


def render(mission: str, steps: list[dict], t: int, history_len: int, answer_example: str) -> list[dict]:
    history = [(s["obs_text"], s["action"]) for s in steps[:t]]
    return build_messages(mission, steps[t]["obs_text"], history, t, ACTIONS, False, history_len,
                          obs_format="text", history_format="pairs", answer_example=answer_example)


def labels_at(env: ShapedEnv, seed: int, steps: list[dict], t: int, history_len: int) -> dict | None:
    """Labels of step t; env must be at step t's state."""
    x, y, d = steps[t]["pose"]
    lab = probe_data.labels_for(env, seed, x, y, d)
    if lab is None:
        return None
    visible = steps[t]["visible"]
    shown = steps[max(0, t - history_len):t]
    lab.update(probe_data.extra_labels_env(env))
    lab["target_visible"] = "yes" if visible else "no"
    lab["target_memory"] = None if visible else ("seen" if any(s["visible"] for s in shown) else "not_seen")
    tx, ty = min(env.target_positions(), key=lambda p: abs(p[0] - x) + abs(p[1] - y))  # = labels_for's target
    right = (tx - x) * probe_data._RIGHT[d][0] + (ty - y) * probe_data._RIGHT[d][1]
    lab["target_side"] = None if visible or right == 0 else ("right" if right > 0 else "left")
    return lab


def spread(candidates: list[int], n: int, rng: random.Random) -> list[int]:
    """Up to n of the candidate steps, one from each of n equal slices of the (sorted) list."""
    if len(candidates) <= n:
        return list(candidates)
    return [rng.choice(candidates[i * len(candidates) // n:(i + 1) * len(candidates) // n]) for i in range(n)]


def build(seeds: range, rng_seed: int = 0, per_episode: int = 12, horizon: int = 40, noise: float = 0.3,
          history_len: int = 16, answer_example: str = "neutral") -> list[dict]:
    """history_len / answer_example must be what the probed models were trained with
    (experiments/pickupdist_1p5b_grpo.json partial runs: 16, neutral)."""
    states = []
    for seed in seeds:
        rng = random.Random(f"{rng_seed}-{seed}")
        steps = play(seed, rng=rng, noise=noise, horizon=horizon)
        hidden = [t for t, s in enumerate(steps) if not s["visible"]]
        seen = [t for t, s in enumerate(steps) if s["visible"]]
        picks = spread(hidden, per_episode // 2, rng)
        picks = sorted(picks + spread(seen, per_episode - len(picks), rng))
        env = new_env()
        env.reset(seed)
        mission = env.u.mission
        for t in picks:
            x, y, d = steps[t]["pose"]
            probe_data._set(env, x, y, d)  # nothing is ever picked up, so only the pose changes
            lab = labels_at(env, seed, steps, t, history_len)
            if lab is None:
                continue
            states.append({"view": "partial", "seed": seed, "t": t, "agent": [x, y, d], "mission": mission,
                           "actions": [s["action"] for s in steps[:t]],
                           "path": [list(s["pose"]) for s in steps[:t + 1]],
                           "messages": render(mission, steps, t, history_len, answer_example), **lab})
        env.close()
    return states
