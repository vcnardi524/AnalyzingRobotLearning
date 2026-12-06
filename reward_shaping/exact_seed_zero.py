"""Exact seed-0 initial-state search with integer return comparisons."""

import argparse
from collections import deque
from functools import lru_cache
import json
from math import lcm
from pathlib import Path
from time import perf_counter

import gymnasium as gym

from inspect_room import ENV_ID, EXTERNAL_CAP, SEED
from .model import Action, MiniGridRoom, Model
from .profile import peak_bytes
from .rewards import Condition, Rewards


def shortest_success(model, initial, required_bit=0, disallowed_pickups=()):
    """Breadth-first search over physical states, propagating first-action ties."""
    current = {(initial.physical, initial.faced & required_bit): (0, ())}
    seen = set(current)
    expanded = 0
    for depth in range(1, model.room.horizon + 1):
        following = {}
        goal_mask, witness = 0, None
        for (physical, faced), (first_mask, path) in current.items():
            expanded += 1
            for action in Action:
                move = model.move(physical, action)
                if move.picked in disallowed_pickups:
                    continue
                mask = first_mask or (1 << action)
                next_state = move.physical, faced | (move.facing & required_bit)
                if move.terminated and next_state[1] == required_bit:
                    goal_mask |= mask
                    if witness is None:
                        witness = path + (action,)
                elif not move.terminated and next_state not in seen:
                    if next_state in following:
                        earlier_mask, earlier_path = following[next_state]
                        following[next_state] = earlier_mask | mask, earlier_path
                    else:
                        following[next_state] = mask, path + (action,)
        if witness is not None:
            return witness, action_names(goal_mask), expanded
        seen.update(following)
        current = following
    raise RuntimeError("No successful trajectory within the horizon")


def action_names(mask):
    return [action.name for action in Action if mask & (1 << action)]


def route(model, rewards, initial, path, condition, gamma):
    state = initial
    rows = []
    for action in path:
        transition = model.step(state, action)
        reward = rewards.evaluate(state, transition, condition)
        rows.append(dict(step=transition.state.elapsed, action=action.name,
                         position=model.room.xy(transition.state.physical.cell),
                         direction=transition.state.physical.direction,
                         faced_mask=transition.state.faced, picked=transition.move.picked,
                         dropped=transition.move.dropped, sparse=reward.sparse,
                         shaping=reward.shaping, terminated=transition.terminated,
                         truncated=transition.truncated))
        state = transition.state
    return dict(steps=rows, success=bool(rows and rows[-1]["terminated"]),
                sparse_sum=sum(row["sparse"] for row in rows),
                discounted_return=sum(gamma**index * (row["sparse"] + row["shaping"])
                                      for index, row in enumerate(rows)))


class ExactSearch:
    def __init__(self, model, rewards, gamma, seconds, memory_mib):
        self.model, self.rewards = model, rewards
        self.horizon = model.room.horizon
        self.base = lcm(10 * model.room.internal_max, 2 * rewards.d0, 20)
        self.weights = ([1] * self.horizon if gamma == 1 else
                        [19**time * 20**(self.horizon - 1 - time) for time in range(self.horizon)])
        self.seconds, self.memory_mib = seconds, memory_mib
        self.relaxed_distance = lru_cache(maxsize=None)(self._relaxed_distance)

    def _relaxed_distance(self, cell, direction, target):
        """Minimum navigation length after removing every movable obstacle."""
        queue = deque([(cell, direction, 0)])
        seen = {(cell, direction)}
        while queue:
            cell, direction, depth = queue.popleft()
            front = self.model.neighbors[cell, direction]
            if front == target:
                return depth
            options = [(cell, (direction - 1) % 4), (cell, (direction + 1) % 4)]
            if front is not None:
                options.append((front, direction))
            for pose in options:
                if pose not in seen:
                    seen.add(pose)
                    queue.append((*pose, depth + 1))
        raise ValueError("Disconnected relaxed room")

    def units(self, value):
        result = round(value * self.base)
        if abs(result - value * self.base) > 1e-8:
            raise ValueError("Reward does not match the integer scaling grid")
        return result

    def future_bound(self, state, condition):
        physical, elapsed = state.physical, state.elapsed
        targets = self.model.room.targets
        target = next(iter(targets))
        navigation = self.relaxed_distance(physical.cell, physical.direction,
                                           physical.positions[target])
        # A carried distractor requires a drop in an additional action.
        fastest = elapsed + navigation + 1 + (physical.carried is not None)
        sparse = 0
        if fastest <= self.horizon:
            maximum = 1 - 0.9 * fastest / self.model.room.internal_max
            sparse = self.units(maximum) * self.weights[fastest - 1]
        family, coefficient = condition.value
        if family == "sparse":
            return sparse
        if family == "distance":
            # All future intermediate/last potentials are nonpositive.
            potential = self.rewards.potential(physical)
            return sparse + self.units(-coefficient * potential) * self.weights[elapsed]

        bonus = 0
        for object_id, level in enumerate(self.rewards.levels):
            if not level or state.faced & (1 << object_id):
                continue
            # An unencountered object cannot have been manipulated.
            distance = self.relaxed_distance(physical.cell, physical.direction,
                                              physical.positions[object_id])
            first_index = elapsed + max(distance, 1) - 1
            if first_index < self.horizon:
                bonus += self.units(coefficient * (0.3 if level == 2 else 0.1)) * self.weights[first_index]
        # Every future wrong pickup/drop pair has nonpositive discounted sum.
        # The existing carried object is the only possible unpaired future drop.
        if physical.carried is not None:
            bonus += self.units(coefficient * 0.15) * self.weights[elapsed]
        return sparse + bonus

    def solve(self, initial, condition, incumbent_path):
        if len(self.model.room.targets) != 1:
            raise ValueError("Search bound assumes one target")
        prefix = 0
        state = initial
        for action in incumbent_path:
            transition = self.model.step(state, action)
            prefix += self.units(self.rewards.evaluate(state, transition, condition).total) * self.weights[state.elapsed]
            state = transition.state
        best = prefix
        witness = tuple(incumbent_path)
        best_mask = 1 << witness[0]
        dominance = {}
        visited = 0
        started = perf_counter()
        stopped = None

        def explore(state, score, path, first):
            nonlocal best, witness, best_mask, visited, stopped
            visited += 1
            if visited % 1024 == 0:
                if perf_counter() - started >= self.seconds:
                    stopped = "time limit"
                elif peak_bytes() / 1024**2 >= self.memory_mib:
                    stopped = "memory limit"
            if stopped:
                return
            key = (state.physical, state.faced if condition.value[0] == "semantic" else 0,
                   state.elapsed, first)
            earlier = dominance.get(key)
            if earlier is not None and earlier >= score:
                return
            dominance[key] = score
            edges = []
            for action in Action:
                transition = self.model.step(state, action)
                reward = self.rewards.evaluate(state, transition, condition)
                total = score + self.units(reward.total) * self.weights[state.elapsed]
                chosen = action if first is None else first
                if transition.terminated or transition.truncated:
                    if total > best:
                        best, witness, best_mask = total, path + (action,), 1 << chosen
                    elif total == best:
                        best_mask |= 1 << chosen
                else:
                    bound = total + self.future_bound(transition.state, condition)
                    if bound >= best:
                        edges.append((bound, action, transition.state, total, chosen))
            for bound, action, successor, total, chosen in sorted(edges, reverse=True):
                if stopped:
                    return
                if bound >= best:
                    explore(successor, total, path + (action,), chosen)

        explore(initial, 0, (), None)
        return witness, dict(exact=stopped is None, stop=stopped, explored=visited,
                             dominance_entries=len(dominance), seconds=perf_counter()-started,
                             peak_mib=peak_bytes()/1024**2,
                             optimal_initial_actions=action_names(best_mask) if stopped is None else None,
                             numerator=best, denominator=self.base * self.weights[0],
                             value=best/(self.base * self.weights[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=45)
    parser.add_argument("--memory-mib", type=float, default=512)
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase3"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with gym.make(ENV_ID, max_episode_steps=EXTERNAL_CAP) as env:
        env.reset(seed=SEED)
        room = MiniGridRoom(env)
        model = Model(room.metadata)
        rewards = Rewards(model, room.initial)
        shortest, actions, expanded = shortest_success(model, room.initial)
        certificate = dict(seed=SEED, horizon=room.metadata.horizon, seconds_per_search=args.seconds,
                           memory_mib=args.memory_mib, bfs_expanded_physical=expanded, results={})
        partial = rewards.levels.index(1)
        detour, detour_actions, detour_expanded = shortest_success(model, room.initial, 1 << partial)
        certificate["partial_facing_bfs"] = dict(
            expanded=detour_expanded, initial_actions=detour_actions,
            **route(model, rewards, room.initial, detour, Condition.SEMANTIC_STRONG, 1.0),
        )
        nonmatches = frozenset(i for i, level in enumerate(rewards.levels) if level == 0)
        clean, clean_actions, clean_expanded = shortest_success(
            model, room.initial, 1 << partial, disallowed_pickups=nonmatches
        )
        certificate["partial_facing_no_nonmatch_pickup_bfs"] = dict(
            expanded=clean_expanded, initial_actions=clean_actions,
            **route(model, rewards, room.initial, clean, Condition.SEMANTIC_STRONG, 1.0),
        )
        for gamma in (1.0, 0.95):
            search = ExactSearch(model, rewards, gamma, args.seconds, args.memory_mib)
            for condition in Condition:
                if condition == Condition.SPARSE or (gamma == 1 and condition.value[0] == "distance"):
                    path, record = shortest, dict(exact=True, optimal_initial_actions=actions,
                                                   method="physical BFS" if condition == Condition.SPARSE
                                                   else "undiscounted potential bound and physical BFS")
                else:
                    path, record = search.solve(room.initial, condition, shortest)
                    record["method"] = "bounded exact integer search with dominance"
                if gamma == 1 and condition == Condition.SEMANTIC_STRONG:
                    prefix = path[:-1]
                    stalled = prefix + (Action.DROP,) * (room.metadata.horizon - len(prefix))
                    certificate["semantic_unsuccessful_witness"] = route(
                        model, rewards, room.initial, stalled, Condition.SEMANTIC_STRONG, 1.0
                    )
                record.update(route(model, rewards, room.initial, path, condition, gamma))
                certificate["results"][f"{condition.name}:{gamma}"] = record
                (args.output / "exact_results.json").write_text(json.dumps(certificate, indent=2) + "\n")
                print(condition.name, gamma, record["exact"], record["discounted_return"],
                      record["optimal_initial_actions"], flush=True)


if __name__ == "__main__":
    main()
