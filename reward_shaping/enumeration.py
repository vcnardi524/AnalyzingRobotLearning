"""Reachability primitives independent of reward and numerical value storage."""

from .model import Action, State


def next_live_layer(model, layer):
    """Deduplicate live successors of one time layer in discovery order."""
    successors = {}
    for state in layer:
        elapsed = state.elapsed + 1
        if elapsed >= model.room.horizon:
            continue
        for action in Action:
            move = model.move(state.physical, action)
            if not move.terminated:
                successor = State(move.physical, state.faced | move.facing, elapsed)
                successors.setdefault(successor, None)
    return tuple(successors)
