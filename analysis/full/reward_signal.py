"""How different are the two rewards once they reach the optimizer? (CPU, no model)

Every saved training game is replayed and scored with the distance, the semantic and no shaping. Each version then goes through
the training code that turns rewards into advantages (training/advantages.py, in the mode the run used). So the same games get the
advantages each reward WOULD have given them.

This compares training signals on fixed games. It does not say what another reward would have trained: the games themselves
would have changed.

Fixed before looking at results:
  primary    cosine between the per-step advantages under distance and under semantic (1 = same signal, 0 = unrelated)
  secondary  raw shaping reward correlation per step; sign agreement; same preferred action per state; the same against sparse
  control    semantic advantages shuffled among the steps of the same room group (expected cosine 0)
  unit       the training run; phases = iterations 1-8, 9-32, 33+
Checks: replayed rewards must equal the logged ones, and the run's own signal must reproduce the logged advantage statistics.

python -m analysis.full.reward_signal --out results/<new dir>
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict
from multiprocessing import Pool

COEF = {"distance": 0.5, "semantic": 1.0}
PAIRS = {"distance vs semantic": ("D", "S"), "distance vs sparse": ("D", "0"), "semantic vs sparse": ("S", "0"),
         "4x distance vs 4x semantic": ("D4", "S4"), "distance vs shuffled semantic (control)": ("D", "X")}


def rescore(e, S):
    """(env rewards, raw distance shaping, raw semantic shaping) per recorded step."""
    from training.rewards import ShapedEnv

    envs = [ShapedEnv(S.ENV_ID, k, coef=1.0, full_obs=True) for k in ("distance", "semantic")]
    for v in envs:
        v.reset(e["meta"]["env_seed"])
    rew, sh = [], ([], [])
    for s in e["steps"]:
        if s["action_id"] is None:  # the game ended on malformed output: no environment step
            rew.append(0.0)
            sh[0].append(0.0)
            sh[1].append(0.0)
            continue
        r = [v.step(s["action_id"]) for v in envs]
        assert r[0].reward == r[1].reward
        rew.append(float(r[0].reward))
        for k in (0, 1):
            sh[k].append(r[k].info["shaping"])
    for v in envs:
        v.close()
    return rew, sh[0], sh[1]


def one(job):
    import analysis.full.state as S
    from training.advantages import assign_advantages, gigpo_advantages

    path, meta = job
    cfg = json.load(open(os.path.join(os.path.dirname(os.path.dirname(path)), "config.json")))["grpo"]
    E = [json.loads(x) for x in open(path)]
    scored = [rescore(e, S) for e in E]
    own = {"distance": 1, "semantic": 2}.get(cfg["shaping"])
    err_env = max(abs(a - float(s["reward"])) for e, r in zip(E, scored) for s, a in zip(e["steps"], r[0]))
    err_shape = 0.0
    if own:
        err_shape = max(abs(cfg["shaping_coef"] * a - float((s.get("info") or {}).get("shaping", 0.0)))
                        for e, r in zip(E, scored) for s, a in zip(e["steps"], r[own]))

    def advantages(kind, c):
        T = [{"meta": e["meta"], "summary": e["summary"],
              "steps": [{"reward": r[0][t], "obs_text": s["obs_text"], "info": {"shaping": c * r[kind][t] if kind else 0.0}}
                        for t, s in enumerate(e["steps"])]} for e, r in zip(E, scored)]
        if cfg["advantage_mode"] == "gigpo":
            A, st = gigpo_advantages(T, cfg["step_gamma"], cfg["step_weight"], cfg["advantage_scale"])
        else:
            ep, st = assign_advantages(T, "shaped", cfg["advantage_scale"])
            A = [[a] * len(t["steps"]) for a, t in zip(ep, T)]
        return A, st

    sig = {"D": advantages(1, COEF["distance"])[0], "S": advantages(2, COEF["semantic"])[0], "0": advantages(0, 0.0)[0],
           "D4": advantages(1, 4 * COEF["distance"])[0], "S4": advantages(2, 4 * COEF["semantic"])[0]}
    _, st = advantages(own or 0, cfg["shaping_coef"] if own else 0.0)
    logged = next(m["advantages"] for m in map(json.loads, open(os.path.join(os.path.dirname(os.path.dirname(path)), "metrics.jsonl")))
                  if m["iteration"] == meta["iteration"] and m.get("advantages"))
    err_stats = max(abs((st[k] or 0) - (logged[k] or 0)) for k in st if k in logged)

    groups = defaultdict(list)
    for i, e in enumerate(E):
        groups[e["meta"]["group_id"]].append(i)
    rng = random.Random(0)
    X = [list(a) for a in sig["S"]]
    for idx in groups.values():
        flat = [v for i in idx for v in X[i]]
        rng.shuffle(flat)
        it = iter(flat)
        for i in idx:
            X[i] = [next(it) for _ in X[i]]
    sig["X"] = X

    out = []
    for gid, idx in groups.items():
        wins = sum(bool(E[i]["summary"]["success"]) for i in idx)
        kind = "all won" if wins == len(idx) else "all lost" if wins == 0 else "mixed"
        steps = [(i, t) for i in idx for t in range(len(E[i]["steps"])) if E[i]["steps"][t]["action_id"] is not None]
        for name, (p, q) in PAIRS.items():
            a, b = [sig[p][i][t] for i, t in steps], [sig[q][i][t] for i, t in steps]
            both = [(x, y) for x, y in zip(a, b) if x and y]
            pref = [defaultdict(lambda: defaultdict(list)) for _ in range(2)]
            for (i, t), x, y in zip(steps, a, b):
                s = E[i]["steps"][t]
                pref[0][s["obs_text"]][s["action_name"]].append(x)
                pref[1][s["obs_text"]][s["action_name"]].append(y)
            same = n = 0
            chance = 0.0
            for o in pref[0]:
                if len(pref[0][o]) < 2:
                    continue
                best = []
                for k in (0, 1):
                    m = {u: sum(v) / len(v) for u, v in pref[k][o].items()}
                    top = max(m.values())
                    best.append({u for u, v in m.items() if v > top - 1e-9})
                if len(best[0]) == 1 and len(best[1]) == 1:
                    n += 1
                    same += best[0] == best[1]
                    chance += 1 / len(pref[0][o])
            out.append({**meta, "group": gid, "outcome": kind, "pair": name, "n_steps": len(steps), "aa": sum(x * x for x in a),
                        "bb": sum(x * x for x in b), "ab": sum(x * y for x, y in zip(a, b)), "n_both": len(both),
                        "n_sign": sum((x > 0) == (y > 0) for x, y in both), "states": n, "states_same": same, "states_chance": chance})
    r1 = [v for r in scored for v in r[1]]
    r2 = [v for r in scored for v in r[2]]
    n = len(r1)
    raw = {**meta, "n": n, "x": sum(r1), "y": sum(r2), "xx": sum(v * v for v in r1), "yy": sum(v * v for v in r2),
           "xy": sum(u * v for u, v in zip(r1, r2)), "err_env": err_env, "err_shape": err_shape, "err_stats": err_stats}
    return out, raw


def main(argv=None):
    import numpy as np
    import pandas as pd
    from analysis.full.games import rollout_sources

    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=40)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args(argv)
    src = rollout_sources()
    if a.limit:
        src = random.Random(1).sample(src, a.limit)
    with Pool(a.workers) as pool:
        res = list(pool.imap_unordered(one, src, chunksize=2))
    G = pd.DataFrame([r for x, _ in res for r in x])
    R = pd.DataFrame([x for _, x in res])
    os.makedirs(a.out)
    G.to_parquet(os.path.join(a.out, "groups.parquet"))
    R.to_parquet(os.path.join(a.out, "raw.parquet"))
    phase = lambda i: "1-8" if i <= 8 else "9-32" if i <= 32 else "33+"  # noqa: E731
    G["phase"], R["phase"] = G.iteration.map(phase), R.iteration.map(phase)
    L = ["# How different are the rewards at the optimizer?", "",
         f"{len(src)} training iterations, {R.run.nunique()} runs, {64 * len(src):,} games rescored. Largest difference from the logs: environment reward "
         f"{R.err_env.max():.1e}, shaping {R.err_shape.max():.1e}, advantage statistics {R.err_stats.max():.1e}.", ""]
    sumcols = ["aa", "bb", "ab", "n_both", "n_sign", "states", "states_same", "states_chance", "n_steps"]

    def table(D, by):
        T = D.groupby([*by, "run"])[sumcols].sum().reset_index()
        T["cos"] = T.ab / np.sqrt(T.aa * T.bb)
        T["sign"], T["best"], T["chance"] = T.n_sign / T.n_both, T.states_same / T.states, T.states_chance / T.states
        return T.groupby(by, sort=False).agg(runs=("run", "nunique"), cosine=("cos", "mean"), lowest=("cos", "min"), highest=("cos", "max"),
                                 same_sign=("sign", "mean"), same_best_action=("best", "mean"), chance=("chance", "mean")).reset_index()
    for title, D, by in (("All pairs", G, ["view", "pair"]), ("Distance vs semantic by phase", G[G.pair == "distance vs semantic"], ["view", "phase"]),
                         ("Distance vs semantic by group outcome", G[G.pair == "distance vs semantic"], ["view", "outcome"])):
        t = table(D, by)
        t.to_csv(os.path.join(a.out, title.lower().replace(" ", "_") + ".csv"), index=False)
        L += [f"## {title}", "", "| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
        L += ["| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |" for r in t.itertuples(index=False)] + [""]
    r = R.groupby(["view", "run"])[["n", "x", "y", "xx", "yy", "xy"]].sum()
    r["corr"] = (r.xy - r.x * r.y / r.n) / np.sqrt((r.xx - r.x ** 2 / r.n) * (r.yy - r.y ** 2 / r.n))
    L += ["## Raw shaping reward per step, correlation distance vs semantic (mean over runs)", ""]
    L += [f"- {v}: {c['mean']:.3f} (runs {c['min']:.3f} to {c['max']:.3f})" for v, c in r.groupby("view")["corr"].agg(["mean", "min", "max"]).iterrows()]
    D = G[G.pair == "distance vs semantic"]
    e = D.groupby(["view", "outcome"]).agg(groups=("group", "size"), energy=("aa", "sum"), energy_s=("bb", "sum")).reset_index()
    for c in ("groups", "energy", "energy_s"):
        e[c] = e[c] / e.groupby("view")[c].transform("sum")
    L += ["", "## Where the signal is: share of groups, and of squared advantage (distance / semantic)", "", "| view | outcome | groups | distance | semantic |",
          "|---|---|---|---|---|"] + [f"| {x.view} | {x.outcome} | {x.groups:.2f} | {x.energy:.2f} | {x.energy_s:.2f} |" for x in e.itertuples()]
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
