"""Headline numbers from the replayed games (analysis/full/games.py) -> findings.json + findings.md

python -m analysis.full.game_findings --games results/games_<date>
Uncertainty: 95% t-intervals over the 10 training runs (the rooms are the same for every run, so they say nothing about
other rooms; room counts are reported next to every number). Reward comparisons: exact run-level permutations.
"""

from __future__ import annotations

import argparse
import os
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from analysis.full.ids import write_json
from analysis.full.paper_figures import sets


def ci(v):
    v = np.asarray(v, float)
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")
    return [float(v.mean()), float(v.mean() - h), float(v.mean() + h)]


def perm(m):
    R = sorted(m)

    def f(g):
        return np.mean([m[q] for q in g]) - np.mean([m[q] for q in R if q not in g])
    o = f([q for q in R if "distance" in q])
    return float(o), float(np.mean([abs(f(g)) >= abs(o) - 1e-12 for g in combinations(R, len(R) // 2)]))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m analysis.full.game_findings")
    p.add_argument("--games", required=True)
    a = p.parse_args(argv)
    S = sets(pd.read_parquet(os.path.join(a.games, "games.parquet")))
    t = pd.read_parquet(os.path.join(a.games, "rollouts.parquet"))
    res, L = {}, ["# What the replayed games show", ""]
    L += ["| | full, untrained | full, after RL | partial, untrained | partial, after RL |", "|---|---|---|---|---|"]
    cols = ("full0", "full", "partial0", "partial")

    def row(name, f, pct=True):
        v = {k: ci(f(S[k])) for k in cols}
        res[name] = v
        s = (lambda x: f"{100 * x:.0f}%") if pct else (lambda x: f"{x:.2f}")
        L.append(f"| {name} | " + " | ".join(s(v[k][0]) + (f" [{s(v[k][1])}, {s(v[k][2])}]" if v[k][1] == v[k][1] else "") for k in cols) + " |")
    per = lambda x, c: x.groupby("run")[c].mean().values  # noqa: E731
    solv = lambda x: x[x.optimal.notna()]  # noqa: E731
    row("success, all 250 rooms", lambda x: per(x, "success"))
    b = solv(S["full"])
    b = b[b.blocked]
    lo, hi = b.optimal.min(), b.optimal.max()
    nopen = solv(S["full"])
    nopen = nopen[~nopen.blocked & nopen.optimal.between(lo, hi)].room.nunique()
    row(f"success, route open ({nopen} rooms, {lo:.0f}-{hi:.0f} actions)", lambda x: per(solv(x)[~solv(x).blocked & solv(x).optimal.between(lo, hi)], "success"))
    row(f"success, route blocked ({b.room.nunique()} rooms, {lo:.0f}-{hi:.0f} actions)", lambda x: per(solv(x)[solv(x).blocked], "success"))
    row("successful games that are exactly optimal", lambda x: per(x[x.success & x.optimal.notna()].assign(o=lambda q: q.steps == q.optimal), "o"))
    row("failures ended by malformed output", lambda x: per(x[~x.success].assign(o=lambda q: q.reason == "invalid_termination"), "o"))
    row("failures ending in an exact loop", lambda x: per(x[~x.success].assign(o=lambda q: q.loop_period > 0), "o"))
    L += ["", "A memoryless greedy policy that fails must end in a loop, so in the full view (no history) that row is near 100% by design.", ""]
    for v in ("full", "partial"):
        m = S[v].pivot(index="room", columns="run", values="success").astype(float)
        agree = float(np.mean([np.mean(m[i] == m[j]) for i, j in combinations(m.columns, 2)]))
        q = m.mean()
        indep = float(np.mean([q[i] * q[j] + (1 - q[i]) * (1 - q[j]) for i, j in combinations(m.columns, 2)]))
        mb = solv(S[v])[solv(S[v]).blocked].groupby("run").success.mean().to_dict()
        o, pv = perm(mb)
        res[f"agreement_{v}"] = {"same_outcome": agree, "expected_if_independent": indep, "all_solve": float((m.mean(axis=1) == 1).mean()),
                                 "none_solve": float((m.mean(axis=1) == 0).mean()), "blocked_distance_minus_semantic": o, "p": pv}
        L.append(f"- {v} view: two trained models get the same result (solve or fail) in {100 * agree:.0f}% of rooms ({100 * indep:.0f}% if "
                 f"independent); all 10 solve {100 * (m.mean(axis=1) == 1).mean():.0f}% of rooms, none solve {100 * (m.mean(axis=1) == 0).mean():.0f}%. "
                 f"Blocked rooms, distance - semantic success: {o:+.2f} (p = {pv:.2f}).")
    t = t[~t.run.str.contains("rep")]
    for v, x in (("full", t[t.run.str.match(r"^(distance|semantic)(_seed\d)?$")]), ("partial", t[t.view == "partial"])):
        x = x[x.optimal.notna() & (x.iteration > 32)]
        g = x.groupby(["blocked", "run", "iteration", "room"]).success.mean()
        mixed = {k: float(((g.loc[k] > 0) & (g.loc[k] < 1)).mean()) for k in (False, True)}
        rooms = x.drop_duplicates("room")
        res[f"training_{v}"] = {"mixed_open": mixed[False], "mixed_blocked": mixed[True], "blocked_share": float(rooms.blocked.mean())}
        L.append(f"- {v} view, training games after iteration 32: {100 * rooms.blocked.mean():.0f}% of solvable rooms are blocked; groups of 8 with both "
                 f"successes and failures: {100 * mixed[False]:.0f}% of open rooms, {100 * mixed[True]:.0f}% of blocked rooms.")
    write_json(os.path.join(a.games, "findings.json"), res)
    open(os.path.join(a.games, "findings.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
