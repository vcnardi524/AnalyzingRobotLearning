"""Construct numerical edge blocks from enumerated layers."""

from dataclasses import dataclass

import numpy as np

from .model import Action

STOP = -1


@dataclass(frozen=True, slots=True)
class EdgeBlock:
    next_index: np.ndarray
    sparse: np.ndarray
    shaping: np.ndarray


def build_edges(model, rewards, condition, states, next_indices, next_count):
    """Build one block; local successor IDs refer to the complete next time layer."""
    shape = len(states), len(Action)
    index_dtype = np.int32 if next_count <= np.iinfo(np.int32).max + 1 else np.int64
    indices = np.full(shape, STOP, dtype=index_dtype)
    sparse = np.empty(shape, dtype=np.float64)
    shaping = np.empty_like(sparse)
    for row, state in enumerate(states):
        for action in Action:
            transition = model.step(state, action)
            reward = rewards.evaluate(state, transition, condition)
            if not (transition.terminated or transition.truncated):
                indices[row, action] = next_indices[transition.state]
            sparse[row, action] = reward.sparse
            shaping[row, action] = reward.shaping
    return EdgeBlock(indices, sparse, shaping)
