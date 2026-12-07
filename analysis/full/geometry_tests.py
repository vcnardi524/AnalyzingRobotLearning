"""Statistics for the probe-geometry runs (analysis/probe_geometry.py), which has none of its own.

    python -m analysis.full.geometry_tests --geo results/probe_geometry_7b_fine/main --out results/.../tests.json

CPU only. For the last iteration every run has, at each of --layers:
  reward      distance vs semantic, one value per run, exact permutation over all splits of the runs. Families:
              drift (per concept), overlap (per concept pair), angles (axis pairs with no class in common).
              p_fwer = max-|t| correction within a family and layer.
  same_place  cosine between two runs' axes (mean over axes), same-reward vs cross-reward pairs, permuting runs.
              Compared with each run's cosine to the base axis.
  floor       a probe refitted on other rooms points elsewhere even if the model is unchanged. Fit rooms are split
              in two halves and every probe is refitted per half with the BASE model's ridge strength (so the
              strength cannot differ between models). base A vs base B = noise floor; base A vs trained B = drift;
              corrected = drift / sqrt(reliability of base * reliability of trained).
  transfer    (every iteration) the base model's probes applied unchanged to the trained model's states, on test
              rooms, each model standardised with its own mean / std. Next to the trained model's own probes.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os

import numpy as np

from analysis.probe_geometry import _unit
from analysis.probes import seed_split


def splits_of(n: int, k: int) -> np.ndarray:
    """(n_splits, n) boolean: every way to call k of n runs 'distance'. Row 0 is the true split (first k)."""
    out = np.zeros((0, n), bool)
    rows = []
    for c in itertools.combinations(range(n), k):
        m = np.zeros(n, bool)
        m[list(c)] = True
        rows.append(m)
    return np.vstack([out, rows])


def perm_test(X: np.ndarray, k: int) -> dict:
    """X: (runs, metrics), the first k runs are distance. Two-sided exact p, and max-|t| corrected p."""
    S = splits_of(len(X), k)
    ts = []
    for m in S:
        a, b = X[m], X[~m]
        se = np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b))
        ts.append((a.mean(0) - b.mean(0)) / np.maximum(se, 1e-9))
    ts = np.abs(np.array(ts))
    d = np.array([X[m].mean(0) - X[~m].mean(0) for m in S])
    return {"diff": d[0], "p": (np.abs(d) >= np.abs(d[0]) - 1e-12).mean(0),
            "p_fwer": (ts.max(1)[:, None] >= ts[0] - 1e-9).mean(0)}


def ridge_axis(Z, y, alpha):
    """Same ridge as analysis/probes.py for one target; Z already standardised. Returns the weight vector."""
    import torch

    K = Z @ Z.T
    K.diagonal().add_(alpha)
    return Z.T @ torch.linalg.solve(K, y - y.mean())


def main(argv=None):
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--geo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="24,28")
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists; results are never overwritten")
    g = json.load(open(f"{a.geo}/geometry.json"))
    tags, concepts = g["tags"], g["concepts"]
    labels = json.load(open(f"{a.geo}/geometry/labels.json"))
    seeds = np.array([json.loads(l)["seed"] for l in open(f"{g['root']}/{tags[0]}/states.jsonl")])
    train, val, test = seed_split(seeds)
    fit = train | val
    rooms = np.unique(seeds[fit])
    half_rooms = np.random.default_rng(0).permutation(rooms)[: len(rooms) // 2]
    halves = [fit & np.isin(seeds, half_rooms), fit & ~np.isin(seeds, half_rooms)]
    its = sorted({int(m.split("_")[1]) for m in g["models"][tags[0]] if m != "base"})
    last = its[-1]
    runs = [(t, r) for r in ("distance", "semantic") for t in tags]
    k = len(tags)
    res = {"geo": a.geo, "iteration": last, "runs": runs, "layers": {}}

    def rows_target(c, j):
        """rows and 0/1 (or regression) target of axis j of concept c"""
        lab = np.array(labels[c], dtype=object)
        if concepts[c]["kind"] == "regression":
            keep = np.array([v is not None for v in lab])
            return keep, np.array([float(v) if v is not None else 0. for v in lab], np.float32)
        x, y = concepts[c]["axes"][j].split("|")
        return np.isin(lab.astype(str), [x, y]), (lab.astype(str) == x).astype(np.float32)

    for layer in [int(x) for x in a.layers.split(",")]:
        R = res["layers"][layer] = {"reward": {}}
        D = [g["data"][t][f"{r}_{last}"] for t, r in runs]

        # 1. reward tests
        def family(name, keys, X):
            X = np.array(X, dtype=float)
            ok = np.isfinite(X).all(0)
            p = perm_test(X[:, ok], k)
            R["reward"][name] = [
                {"metric": key, "distance": float(x[:k].mean()), "semantic": float(x[k:].mean()),
                 "diff": float(p["diff"][i]), "p": float(p["p"][i]), "p_fwer": float(p["p_fwer"][i])}
                for i, (key, x) in enumerate(zip([q for q, o in zip(keys, ok) if o], X[:, ok].T))]

        cs = list(concepts)
        family("drift", cs, [[np.nanmean(d["concepts"][c]["drift"][layer]) for c in cs] for d in D])
        pairs = list(D[0]["overlap"])
        family("overlap", pairs, [[d["overlap"][q][layer] for q in pairs] for d in D])
        ang = [(c, i, j) for c in cs for i, j in itertools.combinations(range(len(concepts[c]["axes"])), 2)
               if not set(concepts[c]["axes"][i].split("|")) & set(concepts[c]["axes"][j].split("|"))]
        family("angles", [f"{c}: {concepts[c]['axes'][i]} vs {concepts[c]['axes'][j]}" for c, i, j in ang],
               [[d["concepts"][c]["axis_cos"][layer][i][j] for c, i, j in ang] for d in D])

        # 2. do runs rotate to the same place?
        ax = {}
        for key in [("base", None)] + runs:
            path = f"{a.geo}/geometry/{tags[0]}/base.npz" if key[0] == "base" else \
                f"{a.geo}/geometry/{key[0]}/{key[1]}_{last}.npz"
            z = np.load(path)
            ax[key] = {c: _unit(z[f"ax_{c}"][layer], 0) for c in cs}
        R["same_place"] = {}
        for c in cs:
            C = np.array([[np.mean((ax[p][c] * ax[q][c]).sum(0)) for q in runs] for p in runs])
            off = np.triu(np.ones_like(C, bool), 1)

            def stat(m):
                same = (m[:, None] == m[None]) & off
                return C[same].mean() - C[off & ~same].mean()

            S = splits_of(len(runs), k)
            null = np.array([stat(m) for m in S])
            same = (S[0][:, None] == S[0][None]) & off
            R["same_place"][c] = {
                "same_reward": float(C[same].mean()), "cross_reward": float(C[off & ~same].mean()),
                "to_base": float(np.mean([(ax[p][c] * ax[("base", None)][c]).sum(0).mean() for p in runs])),
                "p_same_gt_cross": float((null >= null[0] - 1e-12).mean())}

        # 3. noise floor
        bz = np.load(f"{a.geo}/geometry/{tags[0]}/base.npz")
        B = {}

        def half_axes(path):
            X = np.asarray(np.load(path, mmap_mode="r")[:, layer], dtype=np.float32)
            Z = torch.tensor((X - X[fit].mean(0)) / np.maximum(X[fit].std(0), 1e-6))
            out = {}
            for c in cs:
                alpha = float(bz[f"alpha_{c}"][layer])
                for j in range(len(concepts[c]["axes"])):
                    rows, y = rows_target(c, j)
                    w = []
                    for h in halves:
                        m = torch.tensor(np.flatnonzero(rows & h))
                        w.append(ridge_axis(Z[m], torch.tensor(y)[m], alpha).numpy())
                    out[c, j] = [v / max(np.linalg.norm(v), 1e-12) for v in w]
            return out

        B = half_axes(f"{g['root']}/{tags[0]}/hidden/base.npy")
        T = {p: half_axes(f"{g['root']}/{p[0]}/hidden/{p[1]}_{last}.npy") for p in runs}
        R["floor"] = {}
        for c in cs:
            js = range(len(concepts[c]["axes"]))
            rb = np.mean([B[c, j][0] @ B[c, j][1] for j in js])
            rt = np.array([np.mean([T[p][c, j][0] @ T[p][c, j][1] for j in js]) for p in runs])
            x = np.array([np.mean([(B[c, j][0] @ T[p][c, j][1] + B[c, j][1] @ T[p][c, j][0]) / 2 for j in js])
                          for p in runs])
            R["floor"][c] = {"base_vs_base": float(rb), "trained_vs_itself": float(rt.mean()),
                             "base_vs_trained": float(x.mean()),
                             "corrected": float(np.mean(x / np.sqrt(np.maximum(rb * rt, 1e-9)))),
                             "corrected_distance": float(np.mean((x / np.sqrt(np.maximum(rb * rt, 1e-9)))[:k])),
                             "corrected_semantic": float(np.mean((x / np.sqrt(np.maximum(rb * rt, 1e-9)))[k:]))}

        # 4. base probes applied to trained states
        def score(c, Zc, z_axis, off0):
            vals = []
            for j in range(len(concepts[c]["axes"])):
                rows, y = rows_target(c, j)
                m = rows & test
                pred = Zc[m] @ z_axis[:, j] + off0[j]
                if concepts[c]["kind"] == "regression":
                    vals.append(1 - ((pred - y[m]) ** 2).sum() / ((y[m] - y[m].mean()) ** 2).sum())
                else:
                    vals.append(((pred > .5) == (y[m] > .5)).mean())
            return float(np.mean(vals))

        R["transfer"] = {}
        for it in [0] + its:
            for p in ([("base", None)] if it == 0 else runs):
                t = tags[0] if it == 0 else p[0]
                name = "base" if it == 0 else f"{p[1]}_{it}"
                z = np.load(f"{a.geo}/geometry/{t}/{name}.npz")
                X = np.asarray(np.load(f"{g['root']}/{t}/hidden/{name}.npy", mmap_mode="r")[:, layer], np.float32)
                Zc = (X - z["mu"][layer]) / z["sd"][layer] - z["center"][layer]
                for c in cs:
                    R["transfer"].setdefault(c, []).append(
                        {"it": it, "run": t, "reward": p[1],
                         "base_probe": score(c, Zc, bz[f"ax_{c}"][layer], bz[f"ax0_{c}"][layer]),
                         "own_probe": score(c, Zc, z[f"ax_{c}"][layer], z[f"ax0_{c}"][layer]),
                         "baseline": float(np.nanmean(z[f"axbase_{c}"][layer]))})
        print("layer", layer, "done", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
