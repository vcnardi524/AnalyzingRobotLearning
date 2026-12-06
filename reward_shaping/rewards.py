"""Reward channels evaluated independently on the same augmented transition."""

from collections import deque
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache

from .model import CARRIED


class Condition(Enum):
    SPARSE = ("sparse", 0.0)
    DISTANCE = ("distance", 0.5)
    DISTANCE_STRONG = ("distance", 2.0)
    SEMANTIC = ("semantic", 1.0)
    SEMANTIC_STRONG = ("semantic", 4.0)


@dataclass(frozen=True, slots=True)
class Reward:
    sparse: float
    shaping: float

    @property
    def total(self):
        return self.sparse + self.shaping


def match_level(kind, color, target_kind, target_color):
    """Return 2 for full, 1 for partial and 0 for nonmatch."""
    kind_hit = kind == target_kind
    color_hit = color == target_color
    if (target_kind is None or kind_hit) and (target_color is None or color_hit):
        return 2
    return int(target_kind is not None and target_color is not None and (kind_hit or color_hit))


class Rewards:
    def __init__(self, model, initial, cache_size=100_000):
        self.model = model
        room = model.room
        self.levels = tuple(match_level(kind, color, room.mission_type, room.mission_color)
                            for kind, color in room.objects)
        self.distance = lru_cache(maxsize=cache_size)(self._distance)
        distance = self.distance(initial.physical)
        self.d0 = max(distance or 0, 1)

    def _distance(self, physical):
        targets = {physical.positions[index] for index, level in enumerate(self.levels)
                   if level == 2 and physical.positions[index] != CARRIED}
        if not targets:
            return None
        occupied = set(physical.positions)
        start = physical.cell, physical.direction
        seen = {start}
        queue = deque([(start, 0)])
        while queue:
            (cell, direction), distance = queue.popleft()
            front = self.model.neighbors[cell, direction]
            if front in targets:
                return distance
            successors = [(cell, (direction - 1) % 4), (cell, (direction + 1) % 4)]
            if front is not None and front not in occupied:
                successors.append((front, direction))
            for successor in successors:
                if successor not in seen:
                    seen.add(successor)
                    queue.append((successor, distance + 1))
        return None

    def potential(self, physical):
        distance = self.distance(physical)
        return 0.0 if distance is None else -distance / self.d0

    def semantic(self, state, transition):
        if transition.terminated:
            return 0.0
        change = 0.0
        new = transition.state.faced & ~state.faced
        if new:
            change += (0.0, 0.1, 0.3)[self.levels[new.bit_length() - 1]]
        if transition.move.picked is not None:
            change += (-0.3, -0.15, 0.0)[self.levels[transition.move.picked]]
        if transition.move.dropped is not None and self.levels[transition.move.dropped] < 2:
            change += 0.15
        return change

    def evaluate(self, state, transition, condition):
        family, coefficient = condition.value
        shaping = 0.0
        if family == "distance":
            after = 0.0 if transition.terminated else self.potential(transition.state.physical)
            shaping = after - self.potential(state.physical)
        elif family == "semantic":
            shaping = self.semantic(state, transition)
        return Reward(transition.sparse, coefficient * shaping)
