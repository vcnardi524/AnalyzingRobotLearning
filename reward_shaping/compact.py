"""Packed seed-room state encoding and bounded reachability profiling."""

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import gymnasium as gym

from inspect_room import ENV_ID, EXTERNAL_CAP, SEED
from .model import Action, CARRIED, MiniGridRoom, Model, Physical
from .profile import peak_bytes


class Packed:
    """Pack cell codes, heading and one bit per encountered object into integers."""

    def __init__(self, model, cache_size=100_000):
        self.model = model
        room = model.room
        self.cells = tuple(sorted(room.floor))
        self.codes = {cell: code + 1 for code, cell in enumerate(self.cells)}
        self.bits = len(self.cells).bit_length()
        self.cell_mask = (1 << self.bits) - 1
        self.count = len(room.objects)
        self.history_mask = (1 << self.count) - 1
        self.moves = lru_cache(maxsize=cache_size)(self._moves)

    def pack(self, physical):
        result = physical.direction
        for cell in (*physical.positions, physical.cell):
            result = (result << self.bits) | self.codes.get(cell, 0)
        return result

    def unpack(self, packed):
        cells = []
        for _ in range(self.count + 1):
            code = packed & self.cell_mask
            cells.append(self.cells[code - 1] if code else CARRIED)
            packed >>= self.bits
        return Physical(cells[0], packed, tuple(reversed(cells[1:])))

    def _moves(self, packed):
        physical = self.unpack(packed)
        outputs = []
        for action in Action:
            move = self.model.move(physical, action)
            outputs.append((self.pack(move.physical) << self.count, move.facing, move.terminated))
        return tuple(outputs)


def profile_layers(packed, initial, depth, seconds, memory_mib):
    start = perf_counter()
    current = {(packed.pack(initial.physical) << packed.count) | initial.faced}
    cumulative = 1
    edges = 0
    rows = []
    for elapsed in range(1, depth + 1):
        live, terminal = set(), set()
        for index, item in enumerate(current):
            if index % 1024 == 0:
                if peak_bytes() / 1024**2 >= memory_mib:
                    return rows, "memory limit"
                if perf_counter() - start >= seconds:
                    return rows, "time limit"
            faced = item & packed.history_mask
            for successor, bit, success in packed.moves(item >> packed.count):
                (terminal if success else live).add(successor | faced | bit)
        edges += len(current) * len(Action)
        del current
        augmented = len(live) + len(terminal)
        cumulative += augmented
        physical = {item >> packed.count for item in live}
        physical.update(item >> packed.count for item in terminal)
        if peak_bytes() / 1024**2 >= memory_mib:
            return rows, "memory limit"
        if perf_counter() - start >= seconds:
            return rows, "time limit"
        rows.append(dict(depth=elapsed, physical=len(physical), augmented=augmented,
                         cumulative_state_time=cumulative, terminal=len(terminal),
                         cumulative_transitions=edges, seconds=perf_counter()-start,
                         peak_mib=peak_bytes()/1024**2, cache_entries=packed.moves.cache_info().currsize))
        del physical, terminal
        current = live
    return rows, "requested depth completed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, choices=range(1, 50), default=30)
    parser.add_argument("--seconds", type=float, default=90)
    parser.add_argument("--memory-mib", type=float, default=768)
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase3"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with gym.make(ENV_ID, max_episode_steps=EXTERNAL_CAP) as env:
        env.reset(seed=SEED)
        room = MiniGridRoom(env, EXTERNAL_CAP)
        packed = Packed(Model(room.metadata, cache_size=0))
        started = perf_counter()
        rows, reason = profile_layers(packed, room.initial, args.depth, args.seconds, args.memory_mib)
    if rows:
        with (args.output / "packed_growth.csv").open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    result = dict(seed=SEED, horizon=room.metadata.horizon, requested_depth=args.depth,
                  completed_depth=rows[-1]["depth"] if rows else 0, stop=reason,
                  time_limit_seconds=args.seconds, memory_limit_mib=args.memory_mib,
                  packed_cache=packed.moves.cache_info()._asdict(),
                  elapsed_seconds=perf_counter() - started, peak_mib=peak_bytes()/1024**2)
    (args.output / "packed_profile.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
