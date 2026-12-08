"""Do models follow their own reward in rooms where the two rewards want different solutions? (CPU, no model)

Exact optima of the 250 held-out rooms come from Sandra's solver (branch sandra, reward_shaping/), undiscounted, for sparse, distance
(coef 0.5) and semantic (coef 1). A CONFLICT room is one where no semantic-optimal solution is sparse-optimal. Then every saved greedy game is scored.

Fixed before looking at results:
  primary    conflict rooms: semantic regret (best possible semantic return minus the game's), distance-trained minus semantic-trained runs;
             exact two-sided run-level permutation
  secondary  share of games that are semantic-optimal / sparse-optimal in conflict rooms
  checks     the solver must reproduce the published room 0-9 results; no game may beat its optimum

git archive origin/sandra reward_shaping inspect_room.py | tar -x -C <dir>
python -m analysis.full.reward_conflict --solver <dir> --out results/<new dir>
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from fractions import Fraction as F
from itertools import combinations
from multiprocessing import Pool

COND = {"sparse": ("distance", F(0)), "distance": ("distance", F(1, 2)), "semantic": ("semantic", F(1))}


def solve(job):
    seed, solver = job
    sys.path.insert(0, solver)
    import gymnasium as gym
    from inspect_room import ENV_ID
    from reward_shaping.model import MiniGridRoom, Model
    from reward_shaping.parametric import LimitReached, Oracle
    from reward_shaping.rewards import Rewards
    from reward_shaping.robustness import optimal_set_relation

    with gym.make(ENV_ID, max_episode_steps=49) as env:
        env.reset(seed=seed)
        b = MiniGridRoom(env)
        model = Model(b.metadata)
        rew = Rewards(model, b.initial)
        out = {"room": seed}
        try:
            for fam in ("distance", "semantic"):
                o = Oracle(model, rew, b.initial, F(1), 240, 8192, fam)
                for name, (f, c) in COND.items():
                    if f != fam:
                        continue
                    r = o.solve(c)
                    (A, B), _ = r["witnesses"][0]
                    out[name] = {"value": float(A + c * B), "lengths": [int(x) for x in r["lengths"]], "first": [a.name for a in r["actions"]]}
                    if name != "sparse":
                        out[name]["relation"] = optimal_set_relation(o, c)
        except RuntimeError as e:  # no solution within 49 actions
            return {"room": seed, "unsolved": str(e)}
        except LimitReached:
            return {"room": seed, "unsolved": "search limit"}
        return out


def games(job):
    import analysis.full.state as S
    from analysis.full.reward_signal import rescore

    path, meta = job
    rows = []
    for line in gzip.open(path, "rt"):
        e = json.loads(line)
        r, d, s = rescore(e, S)
        rows.append({**meta, "room": e["meta"]["env_seed"], "success": bool(e["summary"]["success"]), "sparse": sum(r),
                     "distance": sum(r) + 0.5 * sum(d), "semantic": sum(r) + sum(s)})
    return rows


def perm(a, b):
    import numpy as np

    x = np.array([*a, *b], float)
    k = len(a)
    obs = np.mean(a) - np.mean(b)
    null = [x[list(c)].mean() - np.delete(x, list(c)).mean() for c in combinations(range(len(x)), k)]
    return float(obs), float(np.mean(np.abs(null) >= abs(obs) - 1e-12))


def main(argv=None):
    import pandas as pd
    from analysis.full.games import sources

    p = argparse.ArgumentParser()
    p.add_argument("--solver", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=40)
    a = p.parse_args(argv)
    with Pool(a.workers) as pool:
        sol = pool.map(solve, [(s, a.solver) for s in [*range(10), *range(1000, 1250)]], chunksize=1)
        src = [(x, m) for x, m in sources() if m["set"] == "rooms250"]
        G = pd.DataFrame([r for rs in pool.imap_unordered(games, src) for r in rs])
    pub = sum(s["semantic"]["relation"] == "disjoint" for s in sol[:10])
    assert pub == 7 and all(s["distance"]["relation"] == "equal" for s in sol[:10]), pub
    ok = {s["room"]: s for s in sol[10:] if "unsolved" not in s}
    os.makedirs(a.out)
    json.dump(sol, open(os.path.join(a.out, "optima.json"), "w"))
    G = G[G.room.isin(ok)].copy()
    for k in COND:
        G[f"best_{k}"] = G.room.map(lambda r: ok[r][k]["value"])  # noqa: B023
        G[f"regret_{k}"] = G[f"best_{k}"] - G[k]
        G[f"opt_{k}"] = G[f"regret_{k}"] < 1e-6
    assert min(G[f"regret_{k}"].min() for k in COND) > -1e-6
    G["conflict"] = G.room.map(lambda r: ok[r]["semantic"]["relation"] == "disjoint")
    G.to_parquet(os.path.join(a.out, "games.parquet"))
    n = len(ok)
    nc = sum(s["semantic"]["relation"] == "disjoint" for s in ok.values())
    nf = sum(not set(s["semantic"]["first"]) & set(s["distance"]["first"]) for s in ok.values())
    uns = {}
    for s in sol[10:]:
        if "unsolved" in s:
            uns[s["unsolved"]] = uns.get(s["unsolved"], 0) + 1
    extra = [min(s["semantic"]["lengths"]) - min(s["sparse"]["lengths"]) for s in ok.values() if s["semantic"]["relation"] == "disjoint"]
    L = ["# Rooms where the rewards want different solutions", "",
         f"Solver check: reproduces the published result for rooms 0-9 (semantic differs in 7 of 10, distance in 0). Held-out rooms solved exactly: {n} of 250 (not solved: {uns}).", "",
         f"- distance-optimal = sparse-optimal in {sum(s['distance']['relation'] == 'equal' for s in ok.values())} of {n} rooms",
         f"- **conflict rooms** (no semantic-optimal solution is sparse-optimal): {nc} of {n}; the semantic optimum takes {sum(extra) / max(1, len(extra)):.1f} more actions on average",
         f"- rooms where the two rewards already want a different FIRST action: {nf}", ""]
    for view, it, title in (("full", 32, "full view, 5 + 5 independent runs, iteration 32"), ("full", 40, "full view, branches, iteration 40 (4 per reward)"),
                            ("partial", 80, "partial view, 5 + 5 runs, iteration 80")):
        V = G[(G.view == view) & (G.iteration == it)]
        V = V[V.run.str.contains("branch") == (it == 40)]
        base = G[(G.view == view) & (G.run == "base")]
        L += [f"## {title}", "", "| rooms | measure | untrained | sparse | distance | semantic | distance - semantic | p |", "|---|---|---|---|---|---|---|---|"]
        for cf in (True, False):
            for m, lab in (("regret_semantic", "semantic regret" + (" **(primary)**" if cf else "")), ("opt_semantic", "semantic-optimal games"),
                           ("opt_sparse", "sparse-optimal games"), ("success", "success")):
                r = V[V.conflict == cf].groupby(["reward", "run"])[m].mean()
                d, s = r["distance"].values, r["semantic"].values
                o, pv = perm(d, s)
                sp = f"{r['sparse'].mean():.3f}" if "sparse" in r.index.get_level_values(0) else "-"
                L.append(f"| {'conflict' if cf else 'agree'} | {lab} | {base[base.conflict == cf][m].mean():.3f} | {sp} | {d.mean():.3f} | {s.mean():.3f} | {o:+.3f} | {pv:.3f} |")
        L.append("")
    L.append("p: exact two-sided run-level permutation, not corrected. Only the primary rows were chosen in advance. Branch runs in one family share a start, so p there is only a rough guide.")
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
