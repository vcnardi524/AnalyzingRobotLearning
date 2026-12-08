"""How much would more models help, and what do the failures look like? (CPU, from results/games_20261206/games.parquet)

  union      rooms solved by at least one of k models, against models with the same accuracies that fail independently
  rewards    are a distance and a semantic model more complementary than two models with the same reward? (exact run-level permutation, primary)
  loops      full view: length of the state cycle each failed game ends in (a memoryless greedy policy that fails must loop)
python -m analysis.full.shared_failures --out results/<new dir>
"""

from __future__ import annotations

import argparse
import os
from itertools import combinations

import numpy as np
import pandas as pd


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    os.makedirs(a.out)
    G = pd.read_parquet("results/games_20261206/games.parquet")
    G = G[(G.set == "rooms250") & ~G.run.str.contains("branch|warm|base")]
    L = ["# Shared failures", ""]
    for view, it in (("full", 32), ("partial", 80)):
        V = G[(G.view == view) & (G.iteration == it)]
        M = V.pivot(index="run", columns="room", values="success").astype(float)
        rew = V.drop_duplicates("run").set_index("run").reward[M.index]
        order = np.argsort((rew != "distance").values, kind="stable")
        X = M.values[order]
        assert X.shape == (10, 250)
        L += [f"## {view} view (iteration {it})", "", "| models | rooms solved by at least one | if failures were independent |", "|---|---|---|"]
        for k in (1, 2, 3, 5, 10):
            sub = list(combinations(range(10), k))
            obs = np.mean([X[list(s)].max(0).mean() for s in sub])
            ind = np.mean([1 - np.prod(1 - X[list(s)].mean(1)) for s in sub])
            L.append(f"| {k} | {obs:.3f} | {ind:.3f} |")
        U = np.array([[np.maximum(x, y).mean() for y in X] for x in X])

        def gap(g):
            pr = [(i in g) != (j in g) for i, j in combinations(range(10), 2)]
            v = np.array([U[i, j] for i, j in combinations(range(10), 2)])
            pr = np.array(pr)
            return v[pr].mean() - v[~pr].mean(), v[pr].mean(), v[~pr].mean()
        o = gap(set(range(5)))
        null = [gap(set(c))[0] for c in combinations(range(10), 5)]
        L += ["", f"- Two models with different rewards solve {o[1]:.3f} of rooms between them, two with the same reward {o[2]:.3f} (difference {o[0]:+.4f}, one-sided p = {np.mean([n >= o[0] - 1e-12 for n in null]):.3f}).", ""]
        if view == "full":
            f = V[~V.success]
            c = f.loop_period.value_counts(normalize=True).sort_index()
            L += [f"Failed games: {len(f)}. Length of the repeating state cycle (0 = no cycle of length 8 or less repeated 4 times):", "", "| cycle length | share of failed games |", "|---|---|"]
            L += [f"| {int(i)} | {v:.3f} |" for i, v in c.items()] + [""]
            L += [f"- {f.faced_target.mean():.1%} of failed games face a target at some point.", f"- Mean number of different states visited in a failed 49-step game: {f.distinct_states.mean():.1f}.", ""]
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
