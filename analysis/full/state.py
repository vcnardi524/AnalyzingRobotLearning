"""Canonical states, exact rebuild, prompt rendering and labels (runbook Part Five, "state_codec").

A canonical state holds everything needed to rebuild the room and re-render the exact training prompt
(full_text observation, no history, training system prompt), so labels are always recomputed from the
state, never trusted from a file.
"""

from __future__ import annotations

import os
import re
from collections import deque

from minigrid.core.world_object import Ball, Box, Key
from minigrid.envs.babyai.core.verifier import ObjDesc, PickupInstr

from analysis.full.ids import canonical_json, prompt_id, sha256_text
from environments.observation_encoder import encode
from policy.prompt import build_messages
from training.rewards import ShapedEnv

ENV_ID = "BabyAI-PickupDist-v0"
ACTIONS = ("TURN_LEFT", "TURN_RIGHT", "MOVE_FORWARD", "PICKUP", "DROP")  # = the training configs
DIRECTION_NAMES = ("east", "south", "west", "north")
COLORS = ("red", "green", "blue", "purple", "yellow", "grey")
TYPES = ("ball", "box", "key")
FWD = {0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1)}
RIGHT = {0: (0, 1), 1: (-1, 0), 2: (0, -1), 3: (1, 0)}
_MISSION = re.compile(r"^pick up (a|the) (?:(red|green|blue|purple|yellow|grey) )?(ball|box|key|object)$")
_OBJ = {"ball": Ball, "box": Box, "key": Key}
SCHEMA_VERSION = 1
# Prompt format of the datasets: "full_text" (the main GRPO runs: whole room, no history) or "partial_text"
# (pickupdist_7b_partial*: the 7x7 egocentric view as text, history_format pairs, history_len 4; a probe state is
# step 0, so its history is empty). Chosen per run directory with ARL_PROMPT_FORMAT.
PROMPT_FORMAT = os.environ.get("ARL_PROMPT_FORMAT", "full_text")
if PROMPT_FORMAT not in ("full_text", "partial_text"):
    raise ValueError(f"ARL_PROMPT_FORMAT must be full_text or partial_text, got {PROMPT_FORMAT!r}")


def bucket(d: int | None) -> str:
    if d is None:
        return "unreachable"
    if d == 0:
        return "ready"
    if d == 1:
        return "1"
    if d <= 3:
        return "2-3"
    if d <= 5:
        return "4-5"
    return "6+"


def parse_mission(mission: str) -> tuple[str | None, str | None]:
    """'pick up the blue key' -> (type 'key', color 'blue'); 'a red object' -> (None, 'red')."""
    m = _MISSION.match(mission)
    if not m:
        raise ValueError(f"unexpected mission {mission!r}")
    _, color, typ = m.groups()
    return (None if typ == "object" else typ), color


# ---------------------------------------------------------------- environment <-> canonical state

def new_env() -> ShapedEnv:
    return ShapedEnv(ENV_ID, "none", full_obs=True)


def objects_of(env: ShapedEnv) -> list[dict]:
    u = env.u
    objs = [{"x": x, "y": y, "type": o.type, "color": o.color, "state": 0}
            for x in range(u.width) for y in range(u.height)
            if (o := u.grid.get(x, y)) is not None and o.can_pickup()]
    return sorted(objs, key=lambda o: (o["y"], o["x"], o["type"], o["color"], o["state"]))


def set_state(env: ShapedEnv, mission: str, agent: dict, objects: list[dict]) -> None:
    """Replace mission, agent and every pickup object of an env that was reset with the room's seed."""
    u = env.u
    for x in range(u.width):
        for y in range(u.height):
            o = u.grid.get(x, y)
            if o is not None and o.can_pickup():
                u.grid.set(x, y, None)
    for o in objects:
        if u.grid.get(o["x"], o["y"]) is not None:
            raise ValueError(f"cell {o['x']},{o['y']} is not empty")
        u.grid.set(o["x"], o["y"], _OBJ[o["type"]](o["color"]))
    typ, color = parse_mission(mission)
    u.instrs = PickupInstr(ObjDesc(typ, color))
    u.mission = mission
    u.carrying = None
    u.agent_pos = (agent["x"], agent["y"])
    u.agent_dir = agent["direction"]


def env_for(rec: dict) -> ShapedEnv:
    env = new_env()
    env.reset(rec["environment_seed"])
    set_state(env, rec["mission"], rec["agent"], rec["objects"])
    return env


def partial_obs(env: ShapedEnv):
    from environments.minigrid_wrapper import _to_agent_obs

    return _to_agent_obs(env.u.gen_obs())  # MiniGrid's own egocentric view (occlusion included)


def render_messages(env: ShapedEnv) -> list[dict]:
    # answer_example: the prompt (v6) the 7B models were trained on; the default has been "neutral" since v7
    u = env.u
    if PROMPT_FORMAT == "partial_text":
        return build_messages(u.mission, encode(partial_obs(env), "text"), [], 0, ACTIONS, False, history_len=4,
                              obs_format="text", history_format="pairs", answer_example="move_forward")
    obs = env._obs({"mission": u.mission})
    return build_messages(u.mission, encode(obs, "full_text"), [], 0, ACTIONS, False,
                          obs_format="full_text", history_format="none", answer_example="move_forward")


def messages_sha(messages: list[dict]) -> str:
    return sha256_text(canonical_json(messages))


def agent_dict(x: int, y: int, d: int) -> dict:
    return {"x": x, "y": y, "direction": d, "direction_name": DIRECTION_NAMES[d]}


def empty_cells(env: ShapedEnv) -> list[tuple[int, int]]:
    u = env.u
    return [(x, y) for x in range(1, u.width - 1) for y in range(1, u.height - 1) if u.grid.get(x, y) is None]


# ---------------------------------------------------------------- planner + labels

def _passable(g, x, y) -> bool:
    if not (0 <= x < g.width and 0 <= y < g.height):
        return False
    c = g.get(x, y)
    return c is None or c.can_overlap()


def bfs(env: ShapedEnv, goals: set, start: tuple[int, int, int] | None = None, blocked: set = frozenset(),
        cleared: set = frozenset()):
    """Fewest turn/forward actions until FACING a cell in ``goals``; also returns one shortest path of positions.

    blocked: extra cells treated as walls; cleared: cells treated as empty (objects removed). Returns
    (distance, path) or (None, None)."""
    u, g = env.u, env.u.grid
    if not goals:
        return None, None
    if start is None:
        start = (int(u.agent_pos[0]), int(u.agent_pos[1]), int(u.agent_dir))
    parent = {start: None}
    queue = deque([(start, 0)])
    while queue:
        s, dist = queue.popleft()
        x, y, d = s
        dx, dy = FWD[d]
        if (x + dx, y + dy) in goals:
            path, cur = [], s
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            return dist, path[::-1]
        nxt = [(x, y, (d - 1) % 4), (x, y, (d + 1) % 4)]
        fx, fy = x + dx, y + dy
        if (fx, fy) not in blocked and ((fx, fy) in cleared or _passable(g, fx, fy)):
            nxt.append((fx, fy, d))
        for st in nxt:
            if st not in parent:
                parent[st] = s
                queue.append((st, dist + 1))
    return None, None


def _match(desc_type, desc_color, o) -> bool:
    return (desc_type is None or o["type"] == desc_type) and (desc_color is None or o["color"] == desc_color)


def compute_labels(env: ShapedEnv) -> dict:
    """Every runbook label (Part Five, "Required labels"), from the true state."""
    u = env.u
    x, y, d = int(u.agent_pos[0]), int(u.agent_pos[1]), int(u.agent_dir)
    typ, color = parse_mission(u.mission)
    objs = objects_of(env)
    targets = [o for o in objs if _match(typ, color, o)]
    wrong = [o for o in objs if not _match(typ, color, o)]
    tpos = {(o["x"], o["y"]) for o in targets}
    wpos = {(o["x"], o["y"]) for o in wrong}
    rd, _ = bfs(env, tpos)
    per = []
    for o in targets:
        dist, _ = bfs(env, {(o["x"], o["y"])})
        if dist is not None:
            per.append((dist, (o["x"], o["y"], o["type"], o["color"]), o))
    per.sort(key=lambda t: (t[0], t[1]))
    sel = per[0][2] if per else None
    tied = len(per) > 1 and per[0][0] == per[1][0]

    tdir = None
    if sel is not None:
        ahead = (sel["x"] - x) * FWD[d][0] + (sel["y"] - y) * FWD[d][1]
        right = (sel["x"] - x) * RIGHT[d][0] + (sel["y"] - y) * RIGHT[d][1]
        if abs(ahead) >= abs(right):
            tdir = "ahead" if ahead > 0 else "behind"
        else:
            tdir = "right" if right > 0 else "left"

    fx, fy = x + FWD[d][0], y + FWD[d][1]
    front = u.grid.get(fx, fy)
    if front is not None and front.can_pickup():
        fm = "target" if (fx, fy) in tpos else "wrong_object"
    else:
        fm = "nothing"

    dw, _ = bfs(env, wpos)
    closer = None if rd is None or dw is None or rd == dw else ("target" if rd < dw else "wrong_object")

    if rd is None:
        opt = []
    elif rd == 0:
        opt = ["PICKUP"]
    else:
        best, opt = None, []
        moves = [("TURN_LEFT", (x, y, (d - 1) % 4)), ("TURN_RIGHT", (x, y, (d + 1) % 4))]
        if _passable(u.grid, fx, fy):
            moves.append(("MOVE_FORWARD", (fx, fy, d)))
        for name, st in moves:
            nd, _ = bfs(env, tpos, start=st)
            if nd is None:
                continue
            if best is None or nd < best:
                best, opt = nd, [name]
            elif nd == best:
                opt.append(name)
        opt = sorted(opt)

    visible = None
    if PROMPT_FORMAT == "partial_text":  # is any target inside the agent's (occluded) 7x7 view?
        from minigrid.core.constants import IDX_TO_COLOR, IDX_TO_OBJECT

        img = partial_obs(env).image
        seen = {(IDX_TO_OBJECT[int(c[0])], IDX_TO_COLOR[int(c[1])]) for row in img for c in row}
        visible = any((o["type"], o["color"]) in seen for o in targets)
    dwd, _ = bfs(env, tpos, cleared=wpos)
    blocked = (rd is None and dwd is not None) or (rd is not None and dwd is not None and dwd <= rd - 2)
    n = len(targets)
    return {
        "ready_distance": rd,
        "ready_distance_bucket": bucket(rd),
        "target_direction": tdir,
        "facing": DIRECTION_NAMES[d],
        "front_match": fm,
        "number_of_targets": n,
        "number_of_targets_class": str(n) if n < 3 else "3+",
        "target_type": sel["type"] if sel else None,
        "target_color": sel["color"] if sel else None,
        "selected_target": [sel["x"], sel["y"]] if sel else None,
        "nearest_target_tied": tied,
        "target_closer": closer,
        "optimal_actions": opt,
        "unique_optimal_action": opt[0] if len(opt) == 1 else None,
        "distance_without_distractors": dwd,
        "route_blocked": bool(blocked),
        **({"target_visible": visible} if PROMPT_FORMAT == "partial_text" else {}),
    }


def make_record(env: ShapedEnv, dataset: str, seed: int, split: str, variant: str = "original",
                family_id: str | None = None, parent_prompt_id: str | None = None, extra: dict | None = None) -> dict:
    """Canonical row for the env's CURRENT state."""
    u = env.u
    x, y, d = int(u.agent_pos[0]), int(u.agent_pos[1]), int(u.agent_dir)
    messages = render_messages(env)
    rec = {
        "schema_version": SCHEMA_VERSION,
        "dataset": dataset,
        "prompt_id": prompt_id(dataset, seed, x, y, d, variant),
        "family_id": family_id or f"room_{seed:08d}",
        "parent_prompt_id": parent_prompt_id,
        "variant": variant,
        "environment_id": ENV_ID,
        "environment_seed": seed,
        "mission": u.mission,
        "agent": agent_dict(x, y, d),
        "carrying": None,
        "objects": objects_of(env),
        "split": split,
        "labels": compute_labels(env),
        "messages": messages,
        "prompt_text_sha256": messages_sha(messages),
    }
    if extra:
        rec.update(extra)
    return rec


def state_hash(rec: dict) -> str:
    """Hash of the underlying game state only (mission, agent, objects): equal across wording variants."""
    return sha256_text(canonical_json({"seed": rec["environment_seed"], "mission": rec["mission"],
                                       "agent": rec["agent"], "objects": rec["objects"]}))


def verify_record(rec: dict) -> list[str]:
    """Rebuild the row from its canonical state and compare prompt + every label. Returns mismatch messages."""
    errs = []
    env = env_for(rec)
    try:
        if objects_of(env) != rec["objects"]:
            errs.append("objects differ after rebuild")
        labels = compute_labels(env)
        for k, v in labels.items():
            if rec["labels"].get(k) != v:
                errs.append(f"label {k}: stored {rec['labels'].get(k)!r} != recomputed {v!r}")
        if rec.get("prompt_kind", "normal_full_text") == "normal_full_text":
            msgs = render_messages(env)
            if messages_sha(msgs) != rec["prompt_text_sha256"] or msgs != rec["messages"]:
                errs.append("prompt differs after rebuild")
    finally:
        env.close()
    return errs
