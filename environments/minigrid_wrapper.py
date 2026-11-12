"""Thin wrapper around a MiniGrid / BabyAI Gymnasium environment.

The wrapper's job is to keep the policy/environment boundary explicit:

* ``reset`` / ``step`` return an :class:`AgentObs` that holds only what the
  agent's observation API exposes (egocentric partial view, facing direction,
  mission string). Nothing else from the env is ever handed to the policy.
* ``debug_state`` returns the full underlying state (agent position, full grid)
  for logging/analysis only. It must never be passed to the policy.

MiniGrid owns all dynamics; this module does not reimplement any of them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import minigrid  # noqa: F401  (importing registers the MiniGrid/BabyAI env ids)
import numpy as np


@dataclass(frozen=True)
class AgentObs:
    """Agent-visible observation.

    image: (V, V, 3) uint8 egocentric view indexed ``[x, y]``; channels are
        (object_idx, color_idx, state). The agent is at ``(V // 2, V - 1)``
        facing toward decreasing y.
    direction: absolute facing direction, 0=east, 1=south, 2=west, 3=north.
    mission: natural-language instruction.
    """

    image: np.ndarray
    direction: int
    mission: str


@dataclass(frozen=True)
class StepResult:
    obs: AgentObs
    reward: float
    terminated: bool
    truncated: bool


def _to_agent_obs(obs: dict) -> AgentObs:
    return AgentObs(
        image=np.array(obs["image"], dtype=np.uint8, copy=True),
        direction=int(obs["direction"]),
        mission=str(obs["mission"]),
    )


class MiniGridEnv:
    def __init__(self, env_id: str, **env_kwargs: Any):
        self.env_id = env_id
        self.env_kwargs = dict(env_kwargs)
        self._env = gym.make(env_id, **env_kwargs)

    @property
    def max_steps(self) -> int:
        """The environment's own episode limit (truncation)."""
        return int(self._env.unwrapped.max_steps)

    def reset(self, seed: int) -> AgentObs:
        obs, _info = self._env.reset(seed=seed)
        return _to_agent_obs(obs)

    def step(self, action_id: int) -> StepResult:
        obs, reward, terminated, truncated, _info = self._env.step(action_id)
        return StepResult(_to_agent_obs(obs), float(reward), bool(terminated), bool(truncated))

    def debug_state(self) -> dict:
        """Full underlying state, for logging only -- never give this to the policy."""
        u = self._env.unwrapped
        carrying = u.carrying
        return {
            "agent_pos": [int(v) for v in u.agent_pos],
            "agent_dir": int(u.agent_dir),
            "step_count": int(u.step_count),
            "grid_size": [int(u.width), int(u.height)],
            "grid_encoding": u.grid.encode().tolist(),
            "carrying": None if carrying is None else f"{carrying.color} {carrying.type}",
        }

    def close(self) -> None:
        self._env.close()
