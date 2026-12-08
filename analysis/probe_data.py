"""Fixed probe states for PickupDist, independent of any policy. Standard library + minigrid only.

For each env seed, the room and mission come from ``reset(seed)``. The agent is then PLACED at random
empty cells with random facing directions (direct state assignment). This covers the state space
uniformly instead of following one policy's trajectories, so every model is probed on the same
inputs. Each state is rendered as the exact training prompt (``full_text`` observation, no history,
same system prompt) and labelled from the true env state.

Concepts (see CONCEPTS):
  spatial   dist         BFS actions (turns + moves) until facing a target         regression
            target_dir   nearest target is ahead / behind / left / right            4 classes
  semantic  front_match  cell in front holds: a target / a wrong object / nothing   3 classes
            n_targets    objects that match the mission: 1 / 2 / 3+                  3 classes
  decision  opt_action   BFS-optimal next action (only states where it is unique)    4 classes
  control   facing       absolute facing direction (literally in the prompt)         4 classes

Seeds come from the eval range (training used 100000+), so no probe state was trained on.
"""

from __future__ import annotations

import json
import random

from environments.observation_encoder import encode
from policy.prompt import build_messages
from training.rewards import ShapedEnv

ENV_ID = "BabyAI-PickupDist-v0"
ACTIONS = ("TURN_LEFT", "TURN_RIGHT", "MOVE_FORWARD", "PICKUP", "DROP")  # = the training configs
CONCEPTS = {
    "dist": {"kind": "regression", "group": "spatial"},
    "target_dir": {"kind": "classification", "group": "spatial", "classes": ["ahead", "behind", "left", "right"]},
    "front_match": {"kind": "classification", "group": "semantic", "classes": ["target", "wrong_object", "nothing"]},
    "n_targets": {"kind": "classification", "group": "semantic", "classes": ["1", "2", "3+"]},
    "opt_action": {"kind": "classification", "group": "decision",
                   "classes": ["TURN_LEFT", "TURN_RIGHT", "MOVE_FORWARD", "PICKUP"]},
    "facing": {"kind": "classification", "group": "control", "classes": ["east", "south", "west", "north"]},
}
_FWD = {0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1)}
_RIGHT = {0: (0, 1), 1: (-1, 0), 2: (0, -1), 3: (1, 0)}


def _set(env: ShapedEnv, x: int, y: int, d: int) -> None:
    """Move the agent without rendering an observation (works for full and partial views)."""
    env.u.agent_pos = (x, y)
    env.u.agent_dir = d


def _place(env: ShapedEnv, x: int, y: int, d: int):
    _set(env, x, y, d)
    return env._obs({"mission": env.u.mission})


def _opt_actions(env: ShapedEnv, seed: int, x: int, y: int, d: int) -> list[str]:
    """Actions that reduce the BFS distance (PICKUP when already facing a target)."""
    if env.ready_distance() == 0:
        return ["PICKUP"]
    best, out = None, []
    for name, (nx, ny, nd) in (("TURN_LEFT", (x, y, (d - 1) % 4)), ("TURN_RIGHT", (x, y, (d + 1) % 4)),
                               ("MOVE_FORWARD", (x + _FWD[d][0], y + _FWD[d][1], d))):
        cell = env.u.grid.get(nx, ny)
        if (nx, ny) != (x, y) and not (cell is None or cell.can_overlap()):
            continue  # blocked move: state unchanged, never optimal
        _set(env, nx, ny, nd)
        dist = env.ready_distance()
        if dist is not None and (best is None or dist < best):
            best, out = dist, [name]
        elif dist is not None and dist == best:
            out.append(name)
    _set(env, x, y, d)
    return out


def labels_for(env: ShapedEnv, seed: int, x: int, y: int, d: int) -> dict | None:
    u = env.u
    dist = env.ready_distance()
    targets = env.target_positions()
    if dist is None or not targets:
        return None
    # nearest target by straight-line offset (ties: first in scan order), split into its egocentric direction
    tx, ty = min(targets, key=lambda p: abs(p[0] - x) + abs(p[1] - y))
    ahead = (tx - x) * _FWD[d][0] + (ty - y) * _FWD[d][1]
    right = (tx - x) * _RIGHT[d][0] + (ty - y) * _RIGHT[d][1]
    if abs(ahead) >= abs(right):
        tdir = "ahead" if ahead > 0 else "behind"
    else:
        tdir = "right" if right > 0 else "left"
    fx, fy = x + _FWD[d][0], y + _FWD[d][1]
    front = u.grid.get(fx, fy)
    if front is not None and front.can_pickup():
        fm = "target" if env.match(front) == "full" else "wrong_object"
    else:
        fm = "nothing"
    opt = _opt_actions(env, seed, x, y, d)
    return {"dist": dist, "target_dir": tdir, "front_match": fm,
            "n_targets": str(len(targets)) if len(targets) < 3 else "3+",
            "opt_action": opt[0] if len(opt) == 1 else None,  # ambiguous optimal action -> excluded from that probe
            "facing": ["east", "south", "west", "north"][d]}


def build(seeds: range, per_seed: int = 6, facing_target: int = 2, facing_wrong: int = 2,
          rng_seed: int = 0, answer_example: str = "move_forward") -> list[dict]:
    """Per seed: up to ``facing_target`` states facing a target object, ``facing_wrong`` facing a wrong
    object, and ``per_seed`` other states, all at random placements. Facing states are oversampled because
    uniform placement faces a target only ~4% of the time, too few to probe front_match.

    answer_example defaults to "move_forward" (prompt v6): the prompt the probed 7B models were trained on.
    Models trained with the v7 default prompt need "neutral"."""
    rng = random.Random(rng_seed)
    states, seen = [], set()
    for seed in seeds:
        env = ShapedEnv(ENV_ID, "none", full_obs=True)
        env.reset(seed)
        u = env.u
        empty = [(x, y) for x in range(1, u.width - 1) for y in range(1, u.height - 1) if u.grid.get(x, y) is None]
        combos = [(x, y, d) for x, y in empty for d in range(4)]
        rng.shuffle(combos)
        quota = {"target": facing_target, "wrong_object": facing_wrong, "nothing": per_seed}
        for x, y, d in combos:
            if not any(quota.values()):
                break
            obs = _place(env, x, y, d)
            lab = labels_for(env, seed, x, y, d)
            if lab is None or quota[lab["front_match"]] == 0:
                continue
            obs_text = encode(obs, "full_text")
            key = (obs.mission, obs_text)
            if key in seen:
                continue
            seen.add(key)
            messages = build_messages(obs.mission, obs_text, [], 0, ACTIONS, False,
                                      obs_format="full_text", history_format="none", answer_example=answer_example)
            states.append({"seed": seed, "agent": [x, y, d], "mission": obs.mission, "messages": messages, **lab})
            quota[lab["front_match"]] -= 1
        env.close()
    return states


# ---------------------------------------------------------------- harder concepts (added after the first run)
# front_match turned out to be trivially decodable (the prompt states the front object), so these
# semantic concepts need the mission to be BOUND to the object list, which is never stated in the text.
EXTRA_CONCEPTS = {
    "target_closer": {"kind": "classification", "group": "semantic", "classes": ["target", "wrong_object"],
                      "doc": "is a target reachable in fewer actions than the nearest wrong object (ties excluded)"},
    "target_type": {"kind": "classification", "group": "semantic", "classes": ["ball", "box", "key"],
                    "doc": "type of the nearest target, only for missions that name a COLOR only ('a red object')"},
    "target_color": {"kind": "classification", "group": "semantic",
                     "classes": ["red", "green", "blue", "purple", "yellow", "grey"],
                     "doc": "color of the nearest target, only for missions that name a TYPE only ('a key')"},
}


def bfs_ready(env: ShapedEnv, positions: set) -> int | None:
    """Fewest actions until the agent faces any of ``positions`` (same BFS as ShapedEnv.ready_distance)."""
    from collections import deque

    u, g = env.u, env.u.grid
    if not positions:
        return None
    start = (int(u.agent_pos[0]), int(u.agent_pos[1]), int(u.agent_dir))
    seen, queue = {start}, deque([(start, 0)])
    while queue:
        (x, y, d), dist = queue.popleft()
        dx, dy = _FWD[d]
        if (x + dx, y + dy) in positions:
            return dist
        nxt = [(x, y, (d - 1) % 4), (x, y, (d + 1) % 4)]
        if 0 <= x + dx < g.width and 0 <= y + dy < g.height:
            cell = g.get(x + dx, y + dy)
            if cell is None or cell.can_overlap():
                nxt.append((x + dx, y + dy, d))
        for st in nxt:
            if st not in seen:
                seen.add(st)
                queue.append((st, dist + 1))
    return None


def extra_labels(state: dict) -> dict:
    env = ShapedEnv(ENV_ID, "none", full_obs=True)
    env.reset(state["seed"])
    x, y, d = state["agent"]
    _place(env, x, y, d)
    out = extra_labels_env(env)
    env.close()
    return out


def extra_labels_env(env: ShapedEnv) -> dict:
    """EXTRA_CONCEPTS labels of the env's current state (agent already in place)."""
    u, desc = env.u, env.u.instrs.desc
    objs = {(i, j): o for i in range(u.width) for j in range(u.height)
            if (o := u.grid.get(i, j)) is not None and o.can_pickup()}
    targets = {p for p, o in objs.items() if env.match(o) == "full"}
    wrong = set(objs) - targets
    dt, dw = bfs_ready(env, targets), bfs_ready(env, wrong)
    closer = None if dt is None or dw is None or dt == dw else ("target" if dt < dw else "wrong_object")
    nearest = min(targets, key=lambda p: (bfs_ready(env, {p}) if bfs_ready(env, {p}) is not None else 99, p))
    return {"target_closer": closer,
            "target_type": objs[nearest].type if desc.type is None else None,
            "target_color": objs[nearest].color if desc.color is None else None}


def with_all_labels(states: list[dict]) -> tuple[list[dict], dict]:
    """(states with every label, every concept) for probe states of either view. Full-view states get the
    EXTRA_CONCEPTS labels recomputed here; partial-view states (analysis/probe_data_partial.py, "view":
    "partial") already carry all of theirs. Partial-view runbook states (analysis/full/geometry_inputs.py) carry
    target_visible, which is added as a concept."""
    if states and states[0].get("view") == "partial":
        from analysis import probe_data_partial

        return states, dict(probe_data_partial.CONCEPTS)
    for s in states:
        s.update(extra_labels(s))
    concepts = {**CONCEPTS, **EXTRA_CONCEPTS}
    if states and "target_visible" in states[0]:  # partial-view runbook states (analysis/full/geometry_inputs.py)
        concepts["target_visible"] = {"kind": "classification", "group": "spatial", "classes": ["visible", "hidden"]}
    return states, concepts


def save(states: list[dict], path: str) -> None:
    with open(path, "w") as f:
        for s in states:
            f.write(json.dumps(s) + "\n")


def load(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
