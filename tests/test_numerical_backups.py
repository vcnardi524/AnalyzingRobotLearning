"""Check edge encoding and numerical backups against scalar MiniGrid model steps."""

import gymnasium as gym
import numpy as np
import pytest

from inspect_room import ENV_ID
from reward_shaping.bellman import numpy_action_values, torch_action_values
from reward_shaping.enumeration import next_live_layer
from reward_shaping.model import Action, MiniGridRoom, Model, State
from reward_shaping.rewards import Condition, Rewards
from reward_shaping.transition_arrays import STOP, EdgeBlock, build_edges


@pytest.mark.parametrize("elapsed", [0, 48])
@pytest.mark.parametrize("condition", list(Condition))
def test_numerical_edges_and_backup(elapsed, condition):
    with gym.make(ENV_ID, max_episode_steps=49) as env:
        env.reset(seed=0)
        binding = MiniGridRoom(env)
        model = Model(binding.metadata)
        rewards = Rewards(model, binding.initial)
        layer = (State(binding.initial.physical, binding.initial.faced, elapsed),)
        if elapsed == 48:
            # Rebuild a second live state facing the target just before the cap.
            physical = type(binding.initial.physical)(37, 2, binding.initial.physical.positions)
            layer += (State(physical, 1 << 3, elapsed),)
        following = next_live_layer(model, layer)
        mapping = {state: index for index, state in enumerate(following)}
        next_values = np.arange(len(following), dtype=np.float64) / 7
        edges = build_edges(model, rewards, condition, layer, mapping, len(following))
        assert edges.next_index.dtype == np.int32
        for gamma in (1.0, 0.95):
            actual = numpy_action_values(edges, next_values, gamma)
            for row, state in enumerate(layer):
                for action in Action:
                    transition = model.step(state, action)
                    reward = rewards.evaluate(state, transition, condition)
                    index = (STOP if transition.terminated or transition.truncated
                             else mapping[transition.state])
                    assert edges.next_index[row, action] == index
                    assert edges.sparse[row, action] == reward.sparse
                    continuation = 0 if index == STOP else next_values[index]
                    assert actual[row, action] == reward.total + gamma * continuation


@pytest.mark.parametrize("empty", [False, True])
def test_optional_torch_parity(empty):
    torch = pytest.importorskip("torch")
    indices = np.array([[-1, -1 if empty else 0, -1]], dtype=np.int32)
    edges = EdgeBlock(indices, np.array([[0.1, 0.2, 0.3]]), np.array([[0.4, 0.5, 0.6]]))
    following = np.empty(0, dtype=np.float64) if empty else np.array([1.0])
    for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
        tensors = [torch.as_tensor(array, device=device)
                   for array in (edges.next_index, edges.sparse, edges.shaping, following)]
        actual = torch_action_values(*tensors, 0.95)
        np.testing.assert_allclose(actual.cpu().numpy(),
                                   numpy_action_values(edges, following, 0.95),
                                   rtol=0, atol=1e-15)
