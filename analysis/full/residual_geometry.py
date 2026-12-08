"""What is left of the reward gap once known task variables are accounted for? (CPU, saved activations)

Each model's states are split into  H = mean + (part explained by task variables Z) + residual.  The mean and the regression on Z are fitted on
the train + validation rooms and applied to the 480 final-test states (other rooms). Reward gap = same-reward minus cross-reward similarity.

Fixed before looking at results (iteration 32 full / 80 partial, layers 13, 19, 24, 28):
  Z          target visible (partial view only), distance bucket, what is in front, route blocked
  measures   CKA of the raw states; of the residual after removing visibility only; after removing all of Z; of the raw states after one shared
             whitening (untrained model's train covariance); cosine of the models' mean shifts from the untrained model, which CKA cannot see
  control    the same removal with the visibility labels shuffled over states
  p          exact one-sided run-level permutation (252 splits), and corrected over the four layers (max statistic)
python -m analysis.full.residual_geometry --out results/<new dir>
"""

from __future__ import annotations

import argparse
import json
import os
from itertools import combinations

import numpy as np

from analysis.full.analyze import Store, cka
from analysis.full.games import FULL, P5
from analysis.full.reward_axis import models_for

LAYERS = (13, 19, 24, 28)


def design(rows, pids, names):
    cols = []
    for n in names:
        v = [str(rows[p]["labels"][n]) for p in pids]
        cats = sorted({str(r["labels"][n]) for r in rows.values()})
        cols += [[float(x == c) for x in v] for c in cats[1:]]
    return np.array(cols).T


def gaps(per_layer, n=10):
    """per_layer: {layer: symmetric matrix}; the first n/2 models are distance. Gap, p, and p corrected over layers."""
    splits = [set(c) for c in combinations(range(n), n // 2)]
    iu = [(i, j) for i in range(n) for j in range(i + 1, n)]
    same = np.array([[(i in s) == (j in s) for i, j in iu] for s in splits])
    G = []
    for M in per_layer.values():
        v = np.array([M[i, j] for i, j in iu])
        G.append((same * v).sum(1) / same.sum(1) - ((~same) * v).sum(1) / (~same).sum(1))
    G = np.array(G)
    obs = G[:, splits.index(set(range(n // 2)))]
    z = G / G.std(1, keepdims=True)
    zo = obs / G.std(1)
    return {L: {"gap": float(o), "p": float((g >= o - 1e-12).mean()), "p_layers": float((z.max(0) >= q - 1e-9).mean())}
            for L, o, g, q in zip(per_layer, obs, G, zo)}


def run(view):
    st = Store(P5 if view == "partial" else FULL)
    models = models_for(view)[0]
    rows = st.rows("balanced")
    names = (["target_visible"] if view == "partial" else []) + ["ready_distance_bucket", "front_match", "route_blocked"]
    mats, strata = {}, []
    for L in LAYERS:
        tr = {m: st.load(m, "balanced", L, ["train", "validation"]) for m in ["base", *models]}
        te = {m: st.load(m, "balanced", L, "final_test") for m in ["base", *models]}
        ptr, pte = tr["base"][0], te["base"][0]
        assert all(list(tr[m][0]) == list(ptr) and list(te[m][0]) == list(pte) for m in models)
        Ztr, Zte = design(rows, ptr, names), design(rows, pte, names)
        rng = np.random.default_rng(0)

        def resid(m, A, B):
            X, Y = tr[m][1].astype(np.float64), te[m][1].astype(np.float64)
            mu, za = X.mean(0), A.mean(0)
            W = np.linalg.lstsq(A - za, X - mu, rcond=None)[0]
            return Y - mu - (B - za) @ W
        C = tr["base"][1].astype(np.float64)
        C = np.cov((C - C.mean(0)).T)
        w, V = np.linalg.eigh(0.9 * C + 0.1 * np.trace(C) / len(C) * np.eye(len(C)))  # fixed 10% shrinkage
        Wh = (V / np.sqrt(w)) @ V.T
        S = {"raw states": {m: te[m][1].astype(np.float64) for m in models}}
        if view == "partial":
            S["visibility removed"] = {m: resid(m, Ztr[:, :1], Zte[:, :1]) for m in models}
            S["shuffled visibility removed (control)"] = {m: resid(m, rng.permutation(Ztr[:, :1]), rng.permutation(Zte[:, :1])) for m in models}
        S["all task variables removed"] = {m: resid(m, Ztr, Zte) for m in models}
        S["raw states, shared whitening"] = {m: te[m][1].astype(np.float64) @ Wh for m in models}
        S["all removed, shared whitening"] = {m: S["all task variables removed"][m] @ Wh for m in models}
        for k, X in S.items():
            mats.setdefault(k, {})[L] = np.array([[1.0 if a == b else cka(X[a], X[b]) for b in models] for a in models])
        sh = np.array([te[m][1].mean(0) - te["base"][1].mean(0) for m in models], dtype=np.float64)
        u = sh / np.linalg.norm(sh, axis=1, keepdims=True)
        mats.setdefault("mean shift from the untrained model (cosine)", {})[L] = u @ u.T
        if view == "partial":
            vis = np.array([bool(rows[p]["labels"]["target_visible"]) for p in pte])
            for m in ["base", *models]:
                Y = te[m][1].astype(np.float64)
                d = Y[vis].mean(0) - Y[~vis].mean(0)
                within = np.sqrt((Y[vis].var(0).sum() * vis.mean() + Y[~vis].var(0).sum() * (~vis).mean()))
                strata.append({"layer": L, "model": m, "between": float(np.linalg.norm(d)), "within": float(within), "ratio": float(np.linalg.norm(d) / within)})
    n = {k: len(v) and {L: float(np.mean([M[i, j] for i in range(10) for j in range(i)])) for L, M in v.items()} for k, v in mats.items()}
    return {k: gaps(v) for k, v in mats.items()}, n, strata


def main(argv=None):
    from analysis.full.reward_conflict import perm

    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    os.makedirs(a.out)
    L, res = ["# Reward gap after accounting for task variables", "", "Gap = same-reward minus cross-reward similarity of 5 + 5 runs; above 0 means the reward separates them.", ""], {}
    for view in ("partial", "full"):
        g, level, strata = run(view)
        res[view] = {"gaps": g, "mean_similarity": level, "strata": strata}
        L += [f"## {view} view", "", "| states compared | layer | mean similarity | gap | p | p over 4 layers |", "|---|---|---|---|---|---|"]
        L += [f"| {k} | {l} | {level[k][l]:.3f} | {v['gap']:+.3f} | {v['p']:.3f} | {v['p_layers']:.3f} |" for k, x in g.items() for l, v in x.items()] + [""]
        if strata:
            L += ["Target visible vs out of view: distance between the two group centres, spread inside the groups, and their ratio", "",
                  "| layer | measure | untrained | distance | semantic | difference | p (two-sided) |", "|---|---|---|---|---|---|---|"]
            for lay in LAYERS:
                for k in ("between", "within", "ratio"):
                    f = lambda t: [s[k] for s in strata if s["layer"] == lay and t in s["model"]]  # noqa: E731, B023
                    o, pv = perm(f("distance"), f("semantic"))
                    L.append(f"| {lay} | {k} | {f('base')[0]:.2f} | {np.mean(f('distance')):.2f} | {np.mean(f('semantic')):.2f} | {o:+.2f} | {pv:.3f} |")
            L.append("")
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"))
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
