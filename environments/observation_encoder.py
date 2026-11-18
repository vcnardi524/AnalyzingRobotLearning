"""Deterministic text encodings of MiniGrid's agent-visible observation.

Both formats are pure functions of ``AgentObs`` (the 7x7 egocentric ``image``
plus ``direction``), so identical observations always give identical text, and
neither uses anything the agent cannot see (no absolute position, no full map).
Changing either changes the model's input distribution: bump ENCODER_VERSION.

``grid`` (default) -- the agent's view drawn like MiniGrid's ``pprint_grid``,
rotated so NORTH IS UP. Example (seed 0, agent facing west)::

    WG  AR
    WG
    WG
    WG          <<
    WG
    WGWGWGWGWGWGWG
    ..............
    You are facing: west
    You are carrying: nothing

* Every cell is 2 characters, same symbols as ``pprint_grid``: object letter
  then color letter (``WG`` grey wall, ``AR`` red ball, ``KB`` blue key, ``BY``
  yellow box, ``DP`` closed purple door, ``LR`` locked red door, ``__`` open
  door, ``GG`` goal, ``VR`` lava). ``"  "`` is empty floor and ``..`` a cell
  the agent cannot see (occluded or outside its view).
  Known quirk inherited from pprint_grid: green and grey are both ``G``.
* The agent's cell shows its facing arrow: ``^^`` north, ``>>`` east, ``VV``
  south, ``<<`` west. The window is the 7x7 view cone (up to 6 cells ahead,
  3 to each side), so the agent sits at the bottom-middle when facing north,
  left-middle facing east, top-middle facing south, right-middle facing west.
* Rotation: egocentric cell ``(x, y)`` (agent at ``(3, 6)`` facing y=0) has
  ``ahead = 6 - y`` and ``right = x - 3``; its world offset from the agent is
  ``ahead * forward(dir) + right * right(dir)`` with y growing southward.
* Rows are fixed width (7 cells = 14 characters); trailing blanks are kept.

``text`` -- the earlier prose format (kept for comparison)::

    You are facing: west
    You are carrying: nothing
    Cell in front of you: empty
    Visible objects:
    - red ball: 4 steps ahead, 3 steps to your right
    Nearest wall: ahead 6 steps, left 2 steps, right not visible

* "Visible objects" lists every seen cell that is not unseen/empty/floor/wall,
  sorted by (ahead + |right|, ahead, right).
* "Nearest wall" scans straight rays ahead / left / right from the agent; a ray
  that reaches an unseen cell or the edge of the view first is "not visible".
"""

from __future__ import annotations

import numpy as np
from minigrid.core.constants import IDX_TO_COLOR, IDX_TO_OBJECT, STATE_TO_IDX

from environments.minigrid_wrapper import AgentObs
from runner.config import OBS_FORMATS  # noqa: F401  (re-exported)

ENCODER_VERSION = "v4"  # v1: text only; v2: adds the north-up grid format (text unchanged);
                        # v3: adds full_grid (whole room, needs full_obs); v4: adds full_text. Older formats unchanged.

DIRECTION_NAMES = ("east", "south", "west", "north")
IDX_TO_STATE = {v: k for k, v in STATE_TO_IDX.items()}

_UNSEEN, _EMPTY, _WALL, _FLOOR = (
    next(i for i, n in IDX_TO_OBJECT.items() if n == name)
    for name in ("unseen", "empty", "wall", "floor")
)
_COLORLESS = {"lava", "goal"}


def _steps(n: int) -> str:
    return f"{n} step" if n == 1 else f"{n} steps"


def describe_cell(cell: np.ndarray) -> str:
    obj_idx, color_idx, state_idx = (int(v) for v in cell)
    obj = IDX_TO_OBJECT[obj_idx]
    if obj in ("unseen", "empty", "wall", "floor"):
        return {"unseen": "not visible", "floor": "empty"}.get(obj, obj)
    if obj in _COLORLESS:
        return obj
    color = IDX_TO_COLOR[color_idx]
    if obj == "door":
        return f"{IDX_TO_STATE[state_idx]} {color} door"
    return f"{color} {obj}"


def relative_position(ahead: int, right: int) -> str:
    parts = []
    if ahead:
        parts.append(f"{_steps(ahead)} ahead")
    if right > 0:
        parts.append(f"{_steps(right)} to your right")
    elif right < 0:
        parts.append(f"{_steps(-right)} to your left")
    return ", ".join(parts) if parts else "at your position"


def _wall_distance(image: np.ndarray, cells: list[tuple[int, int]]) -> int | None:
    for dist, (x, y) in enumerate(cells, start=1):
        obj = int(image[x, y, 0])
        if obj == _UNSEEN:
            return None
        if obj == _WALL:
            return dist
    return None


def _carrying(obs: AgentObs) -> str:
    size = obs.image.shape[0]
    carried = obs.image[size // 2, size - 1]  # MiniGrid draws the carried object in the agent's cell
    return "nothing" if int(carried[0]) in (_EMPTY, _UNSEEN, _FLOOR) else describe_cell(carried)


def encode_text(obs: AgentObs) -> str:
    image = obs.image
    size = image.shape[0]
    ax, ay = size // 2, size - 1

    lines = [
        f"You are facing: {DIRECTION_NAMES[obs.direction]}",
        f"You are carrying: {_carrying(obs)}",
        f"Cell in front of you: {describe_cell(image[ax, ay - 1])}",
    ]

    objects = []
    for x in range(size):
        for y in range(size):
            if (x, y) == (ax, ay):
                continue
            if int(image[x, y, 0]) in (_UNSEEN, _EMPTY, _WALL, _FLOOR):
                continue
            ahead, right = ay - y, x - ax
            objects.append(((ahead + abs(right), ahead, right), describe_cell(image[x, y]), ahead, right))
    objects.sort(key=lambda o: o[0])
    if objects:
        lines.append("Visible objects:")
        lines.extend(f"- {name}: {relative_position(a, r)}" for _, name, a, r in objects)
    else:
        lines.append("Visible objects: none")

    rays = {
        "ahead": [(ax, y) for y in range(ay - 1, -1, -1)],
        "left": [(x, ay) for x in range(ax - 1, -1, -1)],
        "right": [(x, ay) for x in range(ax + 1, size)],
    }
    wall_parts = []
    for name, cells in rays.items():
        d = _wall_distance(image, cells)
        wall_parts.append(f"{name} {_steps(d)}" if d is not None else f"{name} not visible")
    lines.append("Nearest wall: " + ", ".join(wall_parts))
    return "\n".join(lines)


# ---------------------------------------------------------------- grid format
_PPRINT_OBJ = {"wall": "W", "floor": "F", "door": "D", "key": "K", "ball": "A",
               "box": "B", "goal": "G", "lava": "V"}
_ARROWS = {0: ">>", 1: "VV", 2: "<<", 3: "^^"}
_FORWARD = {0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1)}  # world (dx, dy); y grows southward
_RIGHT = {0: (0, 1), 1: (-1, 0), 2: (0, -1), 3: (1, 0)}
UNSEEN_CELL = ".."


def grid_cell(cell: np.ndarray) -> str:
    """One observation cell in pprint_grid's 2-character notation."""
    obj_idx, color_idx, state_idx = (int(v) for v in cell)
    obj = IDX_TO_OBJECT[obj_idx]
    if obj == "unseen":
        return UNSEEN_CELL
    if obj == "empty":
        return "  "
    color = IDX_TO_COLOR[color_idx][0].upper()
    if obj == "door":
        state = IDX_TO_STATE[state_idx]
        return "__" if state == "open" else ("L" if state == "locked" else "D") + color
    return _PPRINT_OBJ[obj] + color


def encode_grid(obs: AgentObs) -> str:
    image, d = obs.image, obs.direction
    size = image.shape[0]
    cells = {}
    for x in range(size):
        for y in range(size):
            ahead, right = size - 1 - y, x - size // 2
            dx = ahead * _FORWARD[d][0] + right * _RIGHT[d][0]
            dy = ahead * _FORWARD[d][1] + right * _RIGHT[d][1]
            cells[(dx, dy)] = _ARROWS[d] if ahead == right == 0 else grid_cell(image[x, y])
    xs = sorted({k[0] for k in cells})
    ys = sorted({k[1] for k in cells})
    rows = ["".join(cells[(dx, dy)] for dx in xs) for dy in ys]
    return "\n".join(rows + [f"You are facing: {DIRECTION_NAMES[d]}", f"You are carrying: {_carrying(obs)}"])


def encode_full_grid(obs: AgentObs) -> str:
    """``full_grid``: the WHOLE room, north up, same 2-character codes as ``grid``.

    Needs an observation from ``MiniGridEnv(full_obs=True)``. Example (PickupDist seed 0, "pick up the
    green key")::

        WGWGWGWGWGWGWG
        WG    AY    WG
        WG          WG
        WG          WG
        WGKYAR    <<WG
        WGKG      BPWG
        WGWGWGWGWGWGWG
        You are facing: west
        You are carrying: nothing

    Every cell is visible, so there is no ``..``. Row r is world y = r, column c is world x = c.
    """
    image = obs.image
    width, height = image.shape[0], image.shape[1]
    agent_idx = next(i for i, n in IDX_TO_OBJECT.items() if n == "agent")
    rows = []
    for y in range(height):
        rows.append("".join(_ARROWS[obs.direction] if int(image[x, y, 0]) == agent_idx else grid_cell(image[x, y])
                            for x in range(width)))
    return "\n".join(rows + [f"You are facing: {DIRECTION_NAMES[obs.direction]}",
                             f"You are carrying: {obs.carrying or 'nothing'}"])


_AGENT_IDX = next(i for i, n in IDX_TO_OBJECT.items() if n == "agent")


def encode_full_text(obs: AgentObs) -> str:
    """``full_text``: the WHOLE room as a list. Needs ``MiniGridEnv(full_obs=True)``. Example (PickupDist seed 0)::

        You are at column 5, row 4, facing west. (Columns grow to the east, rows grow to the south. Walls are columns 0 and 6 and rows 0 and 6.)
        Directly in front of you (column 4, row 4): empty floor
        You are carrying: nothing
        Objects in the room:
        - yellow ball at column 3, row 1 (3 steps to your right, 2 steps ahead)
        ...

    * Objects are every cell that is not empty / wall / the agent, listed by column then row, each with its
      absolute position and its offset relative to the agent's facing direction ("N steps ahead/behind you",
      "N steps to your left/right"). Offsets are exact, not path lengths: objects can block the way.
    * Zero-shot Qwen2.5-7B reads this far better than the full_grid map (PickupDist, T=1: 75% vs 0% success
      in a 4-seed x K=8 check), at the cost of doing part of the spatial reasoning for the model.
    """
    img, d = obs.image, obs.direction
    width, height = img.shape[0], img.shape[1]
    ax, ay = next((x, y) for x in range(width) for y in range(height) if int(img[x, y, 0]) == _AGENT_IDX)
    fx, fy = ax + _FORWARD[d][0], ay + _FORWARD[d][1]
    front = describe_cell(img[fx, fy])
    lines = [f"You are at column {ax}, row {ay}, facing {DIRECTION_NAMES[d]}. (Columns grow to the east, rows grow "
             f"to the south. Walls are columns 0 and {width - 1} and rows 0 and {height - 1}.)",
             f"Directly in front of you (column {fx}, row {fy}): {'empty floor' if front == 'empty' else front}",
             f"You are carrying: {obs.carrying or 'nothing'}",
             "Objects in the room:"]
    for x in range(width):
        for y in range(height):
            if int(img[x, y, 0]) in (_UNSEEN, _EMPTY, _WALL, _FLOOR, _AGENT_IDX):
                continue
            dx, dy = x - ax, y - ay
            ahead = dx * _FORWARD[d][0] + dy * _FORWARD[d][1]
            right = dx * _RIGHT[d][0] + dy * _RIGHT[d][1]
            rel = []
            if ahead:
                rel.append(f"{_steps(abs(ahead))} {'ahead' if ahead > 0 else 'behind you'}")
            if right:
                rel.append(f"{_steps(abs(right))} {'to your right' if right > 0 else 'to your left'}")
            lines.append(f"- {describe_cell(img[x, y])} at column {x}, row {y} ({', '.join(rel)})")
    return "\n".join(lines)


def grid_legend() -> dict[str, str]:
    """Every 2-character code the grid format can show, mapped to its meaning.

    Built from the same symbol tables as ``grid_cell`` / ``encode_grid`` and shown
    to the model verbatim (as JSON) in the system prompt. Covers the agent arrows,
    empty / unseen cells, and every object a MiniGrid/BabyAI level places (walls
    are always grey, goals green, lava red; balls, boxes, keys and doors come in
    all six colors). Green and grey share the letter G (pprint_grid's notation),
    so those codes list both meanings.
    """
    legend = {arrow: f"you, facing {DIRECTION_NAMES[d]}" for d, arrow in sorted(_ARROWS.items(), key=lambda kv: (kv[0] + 1) % 4)}
    legend["  "] = "empty floor"
    legend[UNSEEN_CELL] = "a cell you cannot see"
    legend["WG"] = "wall"
    legend["__"] = "open door"
    legend["GG"] = "goal"
    legend["VR"] = "lava"
    colors_by_letter: dict[str, list[str]] = {}
    for i in sorted(IDX_TO_COLOR):
        colors_by_letter.setdefault(IDX_TO_COLOR[i][0].upper(), []).append(IDX_TO_COLOR[i])
    for letter, name in (("A", "{} ball"), ("B", "{} box"), ("K", "{} key"),
                         ("D", "closed {} door"), ("L", "locked {} door")):
        for color_letter, colors in colors_by_letter.items():
            legend[letter + color_letter] = name.format(" or ".join(colors))
    return legend


def encode(obs: AgentObs, fmt: str = "grid") -> str:
    if fmt == "grid":
        return encode_grid(obs)
    if fmt == "text":
        return encode_text(obs)
    if fmt == "full_grid":
        return encode_full_grid(obs)
    if fmt == "full_text":
        return encode_full_text(obs)
    raise ValueError(f"unknown obs format {fmt!r}; expected one of {OBS_FORMATS}")
