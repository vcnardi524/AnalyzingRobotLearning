"""Dense reward shaping for BabyAI Pickup tasks (fully observed PickupDist).

Two shapings, chosen so the two fine-tuned models are pushed to encode DIFFERENT things. That is
the point of the experiment: a probe should find their latent spaces organised differently.

``distance``  (spatial / geometric)
    Potential-based shaping (Ng et al. 1999): r_t = coef * (Phi(s_{t+1}) - Phi(s_t)) with
    Phi(s) = -d(s) / d(s_0), where d is the exact number of actions (turns + moves, BFS over
    (x, y, direction)) until the agent FACES the nearest object matching the mission.
    Phi = 0 at success. Rewards every step that gets closer and penalises every step that gets
    further, whatever the object's identity. Being potential-based, it leaves the optimal policy
    unchanged. What it rewards is knowing where the agent is relative to the goal.

``semantic``  (object identity / attribute grounding)
    Event rewards about WHICH object the agent engages with, independent of distance:
      first time the agent faces an object:   matches mission +0.3 | shares one attribute +0.1 | other 0
      picks up a wrong object:                shares one attribute -0.15 | other -0.3
      drops a wrong object it was carrying:   +0.15  (undo; smaller than the penalty, so no farming loop)
    "Facing" bonuses are paid once per object per episode, so they are bounded too. What it rewards
    is matching object colour/type against the mission text.

Both keep the env's own sparse success reward (BabyAI: 1 - 0.9 * steps / max_steps) on top, so
both models still solve the same task; only the dense part differs.

Shaping is computed from the true env state. That is fine: a reward is not an observation and is
never shown to the policy.
"""

from __future__ import annotations

from collections import deque

from minigrid.core.constants import DIR_TO_VEC

from environments.minigrid_wrapper import MiniGridEnv, StepResult

SHAPINGS = ("none", "distance", "semantic")
FACE_BONUS = {"full": 0.3, "partial": 0.1, "none": 0.0}
WRONG_PICKUP = {"partial": -0.15, "none": -0.3}
DROP_WRONG = 0.15


class ShapedEnv(MiniGridEnv):
    def __init__(self, env_id: str, shaping: str, coef: float = 1.0, full_obs: bool = True, **env_kwargs):
        if shaping not in SHAPINGS:
            raise ValueError(f"unknown shaping {shaping!r}; expected one of {SHAPINGS}")
        super().__init__(env_id, full_obs=full_obs, **env_kwargs)
        self.shaping, self.coef = shaping, coef

    @property
    def u(self):
        return self._env.unwrapped

    # ---------------------------------------------------------------- mission matching
    def match(self, obj) -> str:
        """'full' if obj satisfies the mission description, 'partial' if the mission names both colour
        and type and obj has exactly one of them, else 'none'."""
        desc = self.u.instrs.desc
        type_ok = desc.type is None or obj.type == desc.type
        color_ok = desc.color is None or obj.color == desc.color
        if type_ok and color_ok:
            return "full"
        if desc.type is not None and desc.color is not None and (type_ok or color_ok):
            return "partial"
        return "none"

    def target_positions(self) -> list[tuple[int, int]]:
        g = self.u.grid
        return [(x, y) for x in range(g.width) for y in range(g.height)
                if (o := g.get(x, y)) is not None and o.can_pickup() and self.match(o) == "full"]

    def ready_distance(self) -> int | None:
        """Fewest actions until the agent faces a target object (0 = facing one now); None if unreachable."""
        u, g = self.u, self.u.grid
        targets = set(self.target_positions())
        if not targets:
            return None
        start = (int(u.agent_pos[0]), int(u.agent_pos[1]), int(u.agent_dir))
        seen, queue = {start}, deque([(start, 0)])
        while queue:
            (x, y, d), dist = queue.popleft()
            dx, dy = (int(v) for v in DIR_TO_VEC[d])
            if (x + dx, y + dy) in targets:
                return dist
            nxt = [(x, y, (d - 1) % 4), (x, y, (d + 1) % 4)]
            cell = g.get(x + dx, y + dy) if 0 <= x + dx < g.width and 0 <= y + dy < g.height else None
            if 0 <= x + dx < g.width and 0 <= y + dy < g.height and (cell is None or cell.can_overlap()):
                nxt.append((x + dx, y + dy, d))
            for s in nxt:
                if s not in seen:
                    seen.add(s)
                    queue.append((s, dist + 1))
        return None

    def _front_obj(self):
        fx, fy = (int(v) for v in self.u.front_pos)
        g = self.u.grid
        if 0 <= fx < g.width and 0 <= fy < g.height:
            o = g.get(fx, fy)
            return o if o is not None and o.can_pickup() else None
        return None

    def _potential(self) -> float:
        d = self.ready_distance()
        return 0.0 if d is None else -d / self._d0

    # ---------------------------------------------------------------- env API
    def reset(self, seed: int):
        obs = super().reset(seed)
        self._faced: set[int] = set()
        if self.shaping == "none":
            # Sparse reward: nothing to set up. Also keeps levels whose mission has no single target object
            # (PutNextLocal: two objects, no instrs.desc) from crashing here, and skips a BFS per episode.
            return obs
        self._d0 = max(self.ready_distance() or 1, 1)
        front = self._front_obj()  # facing something at the start counts as already faced (no free bonus)
        if front is not None:
            self._faced.add(id(front))
        return obs

    def step(self, action_id: int) -> StepResult:
        phi_before = self._potential() if self.shaping == "distance" else 0.0
        carried_before = self.u.carrying
        res = super().step(action_id)
        terms: dict[str, float] = {}

        if self.shaping == "distance":
            phi_after = 0.0 if res.terminated else self._potential()
            terms["progress"] = phi_after - phi_before

        elif self.shaping == "semantic" and not res.terminated:
            carried_after = self.u.carrying
            if carried_before is None and carried_after is not None:  # picked up the wrong thing
                terms["wrong_pickup"] = WRONG_PICKUP[self.match(carried_after)]
            if carried_before is not None and carried_after is None and self.match(carried_before) != "full":
                terms["drop_wrong"] = DROP_WRONG
            front = self._front_obj()
            if front is not None and id(front) not in self._faced:
                self._faced.add(id(front))
                terms["face"] = FACE_BONUS[self.match(front)]

        shaping = self.coef * sum(terms.values())
        info = {"shaping": shaping, "terms": terms} if self.shaping != "none" else {}
        return StepResult(res.obs, res.reward, res.terminated, res.truncated, info)
