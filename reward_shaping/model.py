"""Deterministic model for the five PickupDist actions in a fixed room."""

from dataclasses import dataclass
from enum import IntEnum
from functools import lru_cache

import numpy as np
from minigrid.envs.babyai.core import verifier


class Action(IntEnum):
    TURN_LEFT = 0
    TURN_RIGHT = 1
    MOVE_FORWARD = 2
    PICKUP = 3
    DROP = 4


CARRIED = -1
DIRECTIONS = (1, 0), (0, 1), (-1, 0), (0, -1)


@dataclass(frozen=True, slots=True)
class Physical:
    cell: int
    direction: int
    positions: tuple[int, ...]

    @property
    def carried(self):
        return self.positions.index(CARRIED) if CARRIED in self.positions else None


@dataclass(frozen=True, slots=True)
class State:
    physical: Physical
    faced: int
    elapsed: int


@dataclass(frozen=True, slots=True)
class Move:
    physical: Physical
    facing: int
    picked: int | None
    dropped: int | None
    terminated: bool


@dataclass(frozen=True, slots=True)
class Transition:
    state: State
    move: Move
    internal_truncated: bool
    external_truncated: bool
    sparse: float

    @property
    def terminated(self):
        return self.move.terminated

    @property
    def truncated(self):
        return self.internal_truncated or self.external_truncated

    @property
    def success(self):
        return self.terminated  # The default non-strict PickupInstr only terminates on success.


@dataclass(frozen=True, slots=True)
class Room:
    width: int
    height: int
    floor: frozenset[int]
    objects: tuple[tuple[str, str], ...]
    mission: str
    mission_type: str | None
    mission_color: str | None
    targets: frozenset[int]
    internal_max: int
    external_cap: int

    @property
    def horizon(self):
        return min(self.internal_max, self.external_cap)

    def xy(self, cell):
        return cell % self.width, cell // self.width


class Model:
    def __init__(self, room, cache_size=100_000):
        self.room = room
        self.neighbors = {}
        for cell in room.floor:
            x, y = room.xy(cell)
            for direction, (dx, dy) in enumerate(DIRECTIONS):
                adjacent = (y + dy) * room.width + x + dx
                self.neighbors[cell, direction] = adjacent if adjacent in room.floor else None
        self.move = lru_cache(maxsize=cache_size)(self._move)

    def facing(self, physical):
        front = self.neighbors[physical.cell, physical.direction]
        return physical.positions.index(front) if front in physical.positions else None

    def _move(self, physical, action):
        action = Action(action)
        cell, direction, positions = physical.cell, physical.direction, physical.positions
        front = self.neighbors[cell, direction]
        facing = self.facing(physical)
        picked = dropped = None
        if action == Action.TURN_LEFT:
            direction = (direction - 1) % 4
        elif action == Action.TURN_RIGHT:
            direction = (direction + 1) % 4
        elif action == Action.MOVE_FORWARD and front is not None and facing is None:
            cell = front
        elif action == Action.PICKUP and facing is not None and physical.carried is None:
            picked = facing
            positions = positions[:picked] + (CARRIED,) + positions[picked + 1:]
        elif action == Action.DROP and front is not None and facing is None:
            dropped = physical.carried
            if dropped is not None:
                positions = positions[:dropped] + (front,) + positions[dropped + 1:]
        successor = Physical(cell, direction, positions)
        next_facing = self.facing(successor)
        return Move(successor, 0 if next_facing is None else 1 << next_facing,
                    picked, dropped, picked in self.room.targets)

    def step(self, state, action):
        if state.elapsed >= self.room.horizon or state.physical.carried in self.room.targets:
            raise ValueError("Cannot step beyond an episode boundary")
        move = self.move(state.physical, action)
        elapsed = state.elapsed + 1
        sparse = 1 - 0.9 * (elapsed / self.room.internal_max) if move.terminated else 0.0
        return Transition(State(move.physical, state.faced | move.facing, elapsed), move,
                          elapsed >= self.room.internal_max, elapsed >= self.room.external_cap,
                          sparse)


class MiniGridRoom:
    """Bind a reset MiniGrid instance and its original persistent references."""

    def __init__(self, env, external_cap=49):
        room = env.unwrapped
        instruction = room.instrs
        if (type(instruction) is not verifier.PickupInstr or instruction.strict
                or verifier.use_done_actions or instruction.desc.loc is not None):
            raise ValueError("Expected non-strict PickupInstr with default done and location settings")
        if room.step_count != 0 or room.carrying is not None:
            raise ValueError("Bind immediately after reset")
        self.env, self.env_room = env, room
        self.refs = []
        floor = set()
        for y in range(room.height):
            for x in range(room.width):
                obj = room.grid.get(x, y)
                if obj is not None and obj.type == "wall":
                    continue
                floor.add(y * room.width + x)
                if obj is not None:
                    if not obj.can_pickup() or obj.can_overlap():
                        raise ValueError("Unsupported room object")
                    self.refs.append(obj)
        targets = frozenset(self.object_id(obj) for obj in instruction.desc.obj_set
                            if obj.can_pickup())
        self.metadata = Room(
            room.width, room.height, frozenset(floor),
            tuple((obj.type, obj.color) for obj in self.refs), room.mission,
            instruction.desc.type, instruction.desc.color, targets, room.max_steps, external_cap,
        )
        facing = self.front_object()
        self.initial = self.capture(0 if facing is None else 1 << facing)

    def object_id(self, obj):
        if obj is None:
            return None
        for index, original in enumerate(self.refs):
            if obj is original:
                return index
        raise ValueError("Unknown object reference")

    def front_object(self):
        obj = self.env_room.grid.get(*self.env_room.front_pos)
        return self.object_id(obj) if obj is not None and obj.can_pickup() else None

    def capture(self, faced):
        room = self.env_room
        if room.instrs.preCarrying is not room.carrying:
            raise ValueError("Unexpected verifier carrying state")
        positions = [None] * len(self.refs)
        for cell in self.metadata.floor:
            obj = room.grid.get(*self.metadata.xy(cell))
            if obj is not None:
                positions[self.object_id(obj)] = cell
        if room.carrying is not None:
            positions[self.object_id(room.carrying)] = CARRIED
        if None in positions:
            raise ValueError("A persistent object is missing")
        x, y = room.agent_pos
        return State(Physical(int(y * room.width + x), int(room.agent_dir), tuple(positions)),
                     faced, room.step_count)

    def restore(self, state):
        """Materialize a valid live state of this room in the original environment."""
        room = self.env_room
        physical = state.physical
        on_grid = tuple(p for p in physical.positions if p != CARRIED)
        if (len(physical.positions) != len(self.refs)
                or physical.positions.count(CARRIED) > 1
                or len(set(on_grid)) != len(on_grid)
                or not set(on_grid).issubset(self.metadata.floor)
                or physical.cell not in self.metadata.floor or physical.cell in on_grid
                or not 0 <= physical.direction < 4
                or not 0 <= state.elapsed < self.metadata.horizon
                or not 0 <= state.faced < (1 << len(self.refs))
                or physical.carried in self.metadata.targets):
            raise ValueError("Expected a valid live PickupDist state")
        for cell in self.metadata.floor:
            room.grid.set(*self.metadata.xy(cell), None)
        room.carrying = None
        for obj, cell in zip(self.refs, physical.positions, strict=True):
            if cell == CARRIED:
                room.carrying = obj
                obj.cur_pos = np.array([-1, -1])
            else:
                obj.cur_pos = self.metadata.xy(cell)
                room.grid.set(*obj.cur_pos, obj)
        room.agent_pos = self.metadata.xy(physical.cell)
        room.agent_dir = physical.direction
        room.step_count = state.elapsed
        room.instrs.preCarrying = room.carrying
        room.instrs.lastStepMatch = False
        room.update_objs_poss()
        # TimeLimit owns its own counter, separate from BabyAI step_count.
        wrapper = self.env
        from gymnasium.wrappers import TimeLimit

        while hasattr(wrapper, "env"):
            if isinstance(wrapper, TimeLimit):
                wrapper._elapsed_steps = state.elapsed
            wrapper = wrapper.env
