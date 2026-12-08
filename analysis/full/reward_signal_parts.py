"""Where does the agreement between the two rewards' training signals come from, and does it grow with skill? (CPU)

Same games and training code as reward_signal.py. Fixed before looking at results:
  skill      primary: per run, Spearman correlation over iterations between sampled success and the distance-semantic advantage cosine;
             exact two-sided sign-flip test over the 5 + 5 independent runs of each view. Also inside groups with at least one win, where a trend
             would not come from the changing mix of won and lost groups
  source     advantages recomputed with one part changed at a time:
               full            env reward + shaping, as trained
               shaping only    the shared environment reward removed
               not normalized  centred but not divided by the group's standard deviation
               episode part / step part (full view: GiGPO's two terms separately)
python -m analysis.full.reward_signal_parts --out results/<new dir>
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from itertools import product
from multiprocessing import Pool

VARIANTS = ("full", "shaping only", "not normalized", "episode part", "step part")


def one(job):
    import analysis.full.state as S
    from analysis.full.reward_signal import COEF, rescore
    from training.advantages import gigpo_advantages

    path, meta = job
    c = json.load(open(os.path.join(os.path.dirname(os.path.dirname(path)), "config.json")))["grpo"]
    w = c["step_weight"] if c["advantage_mode"] == "gigpo" else 0.0
    E = [json.loads(x) for x in open(path)]
    R = [rescore(e, S) for e in E]

    def adv(kind, env=1.0, scale=c["advantage_scale"], weight=w):
        T = [{"meta": e["meta"], "summary": e["summary"], "steps": [{"reward": env * r[0][t], "obs_text": s["obs_text"], "info": {"shaping": k * r[kind][t]}}
              for t, s in enumerate(e["steps"])]} for e, r in zip(E, R)]
        return gigpo_advantages(T, c["step_gamma"], weight, scale)[0]
    k = COEF["distance"]
    sig = {}
    for n, kind in (("D", 1), ("S", 2)):
        k = COEF["distance" if kind == 1 else "semantic"]
        ep, al = adv(kind, weight=0.0), adv(kind)
        sig[n] = {"full": al, "shaping only": adv(kind, env=0.0), "not normalized": adv(kind, scale="none"), "episode part": ep}
        if w:
            sig[n]["step part"] = [[x - y for x, y in zip(a, b)] for a, b in zip(al, ep)]
    g = defaultdict(list)
    for i, e in enumerate(E):
        g[e["meta"]["group_id"]].append(i)
    out = []
    for idx in g.values():
        wins = sum(bool(E[i]["summary"]["success"]) for i in idx)
        st = [(i, t) for i in idx for t in range(len(E[i]["steps"])) if E[i]["steps"][t]["action_id"] is not None]
        for v in sig["D"]:
            a, b = [sig["D"][v][i][t] for i, t in st], [sig["S"][v][i][t] for i, t in st]
            out.append({**meta, "wins": wins, "variant": v, "aa": sum(x * x for x in a), "bb": sum(x * x for x in b), "ab": sum(x * y for x, y in zip(a, b))})
    return out


def flip(v):
    import numpy as np

    v = np.array(v)
    null = [abs((v * np.array(s)).mean()) for s in product((1, -1), repeat=len(v))]
    return float(v.mean()), float(np.mean(np.array(null) >= abs(v.mean()) - 1e-12))


def main(argv=None):
    import numpy as np
    import pandas as pd
    from scipy.stats import spearmanr

    from analysis.full.games import rollout_sources

    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=40)
    a = p.parse_args(argv)
    src = [s for s in rollout_sources() if not any(x in s[1]["run"] for x in ("branch", "warm", "strong", "rep"))]
    with Pool(a.workers) as pool:
        G = pd.DataFrame([r for rs in pool.imap_unordered(one, src, chunksize=2) for r in rs])
    os.makedirs(a.out)
    G.to_parquet(os.path.join(a.out, "groups.parquet"))
    G["outcome"] = np.where(G.wins == 8, "all won", np.where(G.wins == 0, "all lost", "mixed"))
    cos = lambda t: t.ab / np.sqrt(t.aa * t.bb)  # noqa: E731
    cols = ["aa", "bb", "ab"]
    F = G[G.variant == "full"]
    L = ["# Signal agreement: over training, and by source", "", f"{G.run.nunique()} independent runs (5 + 5 per view), {len(src)} iterations.", "",
         "## Over training (mean over runs)", "", "| view | iterations | runs | success | cosine, all | cosine, groups with a win | cosine, all lost | groups all lost | distance signal from lost groups |",
         "|---|---|---|---|---|---|---|---|---|"]
    bins = [(1, 4), (5, 8), (9, 16), (17, 32), (33, 48), (49, 80)]
    for view in ("full", "partial"):
        for lo, hi in bins:
            x = F[(F.view == view) & F.iteration.between(lo, hi)]
            r = lambda y: cos(y.groupby("run")[cols].sum()).mean()  # noqa: E731
            e = x.groupby("run").apply(lambda t: t[t.wins == 0].aa.sum() / t.aa.sum(), include_groups=False).mean()
            L.append(f"| {view} | {lo}-{hi} | {x.run.nunique()} | {x.groupby('run').wins.mean().mean() / 8:.2f} | {r(x):.2f} | {r(x[x.wins > 0]):.2f} | {r(x[x.wins == 0]):.2f} | "
                     f"{(x.wins == 0).groupby(x.run).mean().mean():.2f} | {e:.2f} |")
    L += ["", "## Does agreement rise with skill? Spearman per run over iterations (sign-flip test over 10 runs)", "", "| view | groups | mean rho with success | p | runs with rho > 0 | mean rho with iteration | p |", "|---|---|---|---|---|---|---|"]
    for view in ("full", "partial"):
        for lab, sel in (("all **(primary)**", F.wins >= 0), ("at least one win", F.wins > 0)):
            rs, ri = [], []
            for run, x in F[(F.view == view)].groupby("run"):
                suc = x.groupby("iteration").wins.mean()
                t = x[sel.loc[x.index]].groupby("iteration")[cols].sum()
                t = t[(t.aa > 0) & (t.bb > 0)]
                rs.append(spearmanr(suc[t.index], cos(t)).statistic)
                ri.append(spearmanr(t.index, cos(t)).statistic)
            (m, pv), (mi, pi) = flip(rs), flip(ri)
            L.append(f"| {view} | {lab} | {m:+.2f} | {pv:.3f} | {sum(v > 0 for v in rs)}/10 | {mi:+.2f} | {pi:.3f} |")
    L += ["", "## What makes the signals agree? Cosine, mean over runs", "", "| view | advantages | all groups | all won | mixed | all lost |", "|---|---|---|---|---|---|"]
    for view in ("full", "partial"):
        for v in VARIANTS:
            x = G[(G.view == view) & (G.variant == v)]
            if len(x):
                c = [cos(y.groupby("run")[cols].sum()).mean() for y in (x, *(x[x.outcome == o] for o in ("all won", "mixed", "all lost")))]
                L.append(f"| {view} | {v} | " + " | ".join(f"{q:.2f}" for q in c) + " |")
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
