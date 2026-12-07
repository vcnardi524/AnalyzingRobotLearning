"""Replay every saved greedy evaluation game and describe HOW models play and fail (CPU, no model).

Sources: every training run's eval/iter_NNNN.jsonl (50 rooms per checkpoint) and the 250-room behavior evals. Per game:
  optimal      fewest actions to solve the room (BFS turns + moves until facing a target, + 1 pickup)
  loop         a failed game whose last steps repeat a short cycle of identical environment states (period <= 8)
  faced        the agent faced a target at some point; wrong_pickup: it picked up a non-target
  no_op        share of actions that changed nothing (walking into things, picking up nothing)
Output: one row per game -> games.parquet
python -m analysis.full.games --out <dir>
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
from multiprocessing import Pool

P5 = "results/representation_analysis_partial5_20261202T163716Z_c630cca"
FULL = "results/representation_analysis_shriaan_20261127T185025Z_9736269"


def _open(p):
    return gzip.open(p, "rt") if p.endswith(".gz") else open(p)


def sources():
    out = []
    runs = sorted(glob.glob("results/grpo/*")) + sorted(glob.glob("results/pickupdist_7b_partial*/partial_*_s[0-9]"))
    for d in runs:
        name = os.path.basename(d).replace("pickupdist_7b_", "")
        if name.startswith("pilot"):
            continue
        c = json.load(open(os.path.join(d, "config.json")))
        for p in sorted(glob.glob(os.path.join(d, "eval", "iter_*.jsonl"))):
            out.append((p, {"set": "eval50", "run": name, "iteration": int(os.path.basename(p)[5:9]),
                            "reward": {"none": "sparse"}.get(c["grpo"]["shaping"], c["grpo"]["shaping"]),
                            "view": "partial" if c["env"]["obs_format"] == "text" else "full"}))
    for root, view in ((FULL, "full"), (P5, "partial")):
        for p in sorted(glob.glob(os.path.join(root, "behavior_eval", "behavior", "*.trajectories.jsonl.gz"))):
            cid = os.path.basename(p).replace(".trajectories.jsonl.gz", "")
            run, it = cid.split("__iter_") if "__iter_" in cid else (cid, "0")
            rw = next((r for r in ("distance", "semantic", "sparse") if r in cid), "sparse" if "warm" in cid else "none")
            out.append((p, {"set": "rooms250", "run": run, "iteration": int(it), "reward": rw, "view": view}))
    return out


def rollout_sources():
    """Every training rollout (sampled at T=1, 8 rooms x 8 games per iteration)."""
    out = []
    for p, meta in {os.path.dirname(os.path.dirname(p)): m for p, m in sources() if m["set"] == "eval50"}.items():
        for f in sorted(glob.glob(os.path.join(p, "rollouts", "iter_*.jsonl"))):
            out.append((f, {**meta, "set": "rollouts", "iteration": int(os.path.basename(f)[5:9])}))
    return out


def replay(e, S):
    env = S.new_env()
    env.reset(e["meta"]["env_seed"])
    u = env.u
    lab = S.compute_labels(env)
    typ, col = S.parse_mission(u.mission)

    def key():
        c = u.carrying
        return (tuple(int(v) for v in u.agent_pos), int(u.agent_dir), None if c is None else (c.type, c.color),
                tuple((o["x"], o["y"], o["type"], o["color"]) for o in S.objects_of(env)))
    states, noop, wrong, faced, n = [key()], 0, 0, False, 0
    acts = {"turn": 0, "forward": 0, "pickup": 0, "drop": 0}
    first = None
    for s in e["steps"]:
        f = env._front_obj()
        faced = faced or (f is not None and env.match(f) == "full")
        if s["action_id"] is None:
            continue
        a = s["action_name"]
        first = first or a
        acts["turn" if a.startswith("TURN") else {"MOVE_FORWARD": "forward", "PICKUP": "pickup", "DROP": "drop"}[a]] += 1
        before = u.carrying
        env.step(s["action_id"])
        if before is None and u.carrying is not None and env.match(u.carrying) != "full":
            wrong += 1
        states.append(key())
        noop += states[-1] == states[-2]
        n += 1
    env.close()
    loop = 0
    if not e["summary"]["success"]:
        for p in range(1, 9):
            tail = states[-4 * p:]
            if len(tail) == 4 * p and all(tail[i] == tail[i % p] for i in range(4 * p)):
                loop = p
                break
    rd = lab["ready_distance"]
    return {"room": e["meta"]["env_seed"], "success": bool(e["summary"]["success"]), "steps": n, "reason": e["summary"]["termination_reason"],
            "optimal": None if rd is None else rd + 1, "loop_period": loop, "faced_target": faced, "wrong_pickups": wrong,
            "no_op": noop / max(n, 1), "distinct_states": len(set(states)), "invalid": e["summary"]["invalid_count"],
            **{f"n_{k}": v for k, v in acts.items()}, "first_optimal": (first in lab["optimal_actions"]) if first else False,
            "blocked": lab["route_blocked"], "n_targets": lab["number_of_targets"], "target_dir": lab["target_direction"],
            "mission_kind": "type+color" if typ and col else ("type only" if typ else "color only")}


def _one(job):
    import analysis.full.state as S

    path, meta = job
    return [{**meta, **replay(json.loads(line), S)} for line in _open(path)]


def main(argv=None):
    import pandas as pd

    p = argparse.ArgumentParser(prog="python -m analysis.full.games")
    p.add_argument("--out", required=True)
    p.add_argument("--rollouts", action="store_true", help="the training rollouts instead -> rollouts.parquet")
    a = p.parse_args(argv)
    src = rollout_sources() if a.rollouts else sources()
    print(len(src), "files", flush=True)
    with Pool(48) as pool:
        rows = [r for rs in pool.imap_unordered(_one, src, chunksize=2) for r in rs]
    os.makedirs(a.out, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(os.path.join(a.out, "rollouts.parquet" if a.rollouts else "games.parquet"))
    print(len(df), "games,", df["run"].nunique(), "runs")


if __name__ == "__main__":
    main()
