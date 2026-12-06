"""Single-block Bellman backups for CPU reference and optional Torch execution."""

import numpy as np

from .transition_arrays import STOP


def numpy_action_values(edges, next_values, gamma):
    """Compute five action values per row with zero continuation on stopped edges."""
    live = edges.next_index != STOP
    continuation = np.zeros(edges.next_index.shape, dtype=np.float64)
    continuation[live] = next_values[edges.next_index[live]]
    return (edges.sparse + edges.shaping) + gamma * continuation


def torch_action_values(next_index, sparse, shaping, next_values, gamma):
    """Back up float64, same-device tensors. Callers own placement and transfers."""
    import torch

    immediate = sparse + shaping
    if next_values.numel() == 0:
        return immediate
    live = next_index != STOP
    indices = next_index.clamp_min(0).to(dtype=torch.int64)
    continuation = torch.where(live, next_values[indices], 0.0)
    return immediate + gamma * continuation
