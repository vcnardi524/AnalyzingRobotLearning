"""Time a single numerical transition layer and backup on seed 0."""

from json import dumps
from statistics import median
from time import perf_counter

import gymnasium as gym
import numpy as np

from inspect_room import ENV_ID, EXTERNAL_CAP, SEED
from .bellman import numpy_action_values
from .enumeration import next_live_layer
from .model import MiniGridRoom, Model
from .rewards import Condition, Rewards
from .transition_arrays import build_edges


def benchmark():
    depth = 14
    repeats = 100
    with gym.make(ENV_ID, max_episode_steps=EXTERNAL_CAP) as env:
        env.reset(seed=SEED)
        room = MiniGridRoom(env, EXTERNAL_CAP)
        model = Model(room.metadata)
        rewards = Rewards(model, room.initial)
        layer = (room.initial,)
        start = perf_counter()
        for _ in range(depth):
            layer = next_live_layer(model, layer)
        following = next_live_layer(model, layer)
        enumeration = perf_counter() - start
        start = perf_counter()
        indices = {state: index for index, state in enumerate(following)}
        edges = build_edges(model, rewards, Condition.DISTANCE, layer, indices, len(following))
        construction = perf_counter() - start
        following_values = np.linspace(0, 1, len(following))
        numpy_action_values(edges, following_values, 0.95)
        samples = []
        for _ in range(repeats):
            start = perf_counter()
            numpy_action_values(edges, following_values, 0.95)
            samples.append(perf_counter() - start)
    return {
        "source_depth": depth,
        "source_states": len(layer),
        "successor_states": len(following),
        "edges": edges.next_index.size,
        "enumeration_seconds_through_successor_layer": enumeration,
        "construction_seconds_standard_distance": construction,
        "median_cpu_backup_seconds": median(samples),
        "backup_repeats": repeats,
        "transition_array_bytes": edges.next_index.nbytes + edges.sparse.nbytes + edges.shaping.nbytes,
        "distance_cache": rewards.distance.cache_info()._asdict(),
    }


if __name__ == "__main__":
    print(dumps(benchmark(), indent=2))
