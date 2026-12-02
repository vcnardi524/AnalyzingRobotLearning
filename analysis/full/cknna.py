"""CKNNA and mutual k-NN alignment (Huh et al. 2024, "The Platonic Representation Hypothesis") between models.

Linear CKA is dominated by the largest directions of variance. CKNNA restricts the (centered) kernel alignment to
pairs of states that are k-nearest neighbours in BOTH models, so it measures whether the models agree on LOCAL
neighbourhoods ("which states look almost the same"). Mutual k-NN = mean fraction of shared k-nearest neighbours.

    alpha(i, j) = 1[i != j and j in kNN_X(i) and j in kNN_Y(i)]
    CKNNA = sum alpha * Kc * Lc / sqrt(sum alpha * Kc^2 * sum alpha * Lc^2),  K = X X^T, Kc = H K H

Runs on saved activations (balanced final-test rows) of a runbook run directory:
python -m analysis.full.cknna --root <run dir> --design full|partial --out <new dir>
"""

from __future__ import annotations

import argparse
import os
from itertools import combinations

import numpy as np

from analysis.full.analyze import Store, cka, write_csv
from analysis.full.ids import write_json

K_NEIGHBOURS = (5, 10, 20)


def _knn(X, k):
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    S = Xn @ Xn.T
    np.fill_diagonal(S, -np.inf)
    return np.argsort(-S, axis=1)[:, :k]


def cknna(X, Y, k=10):
    X = X.astype(np.float64)
    Y = Y.astype(np.float64)
    n = len(X)
    H = np.eye(n) - 1.0 / n
    Kc, Lc = H @ (X @ X.T) @ H, H @ (Y @ Y.T) @ H
    nx, ny = _knn(X, k), _knn(Y, k)
    A = np.zeros((n, n), bool)
    for i in range(n):
        A[i, np.intersect1d(nx[i], ny[i])] = True
    num = (Kc * Lc)[A].sum()
    den = np.sqrt((Kc ** 2)[A].sum() * (Lc ** 2)[A].sum())
    return float(num / den) if den > 0 else float("nan")


def mutual_knn(X, Y, k=10):
    nx, ny = _knn(X, k), _knn(Y, k)
    return float(np.mean([len(np.intersect1d(a, b)) / k for a, b in zip(nx, ny)]))


def pairs_for(store, design):
    sel = store.sel
    if design == "partial":
        fin = sel["final_iteration"]
        ids = [c["checkpoint_id"] for c in sel["checkpoints"] if c["iteration"] == fin and c["reward"]]
        rw = {c["checkpoint_id"]: c["reward"] for c in sel["checkpoints"]}
        return [("same_reward" if rw[a] == rw[b] else "cross_reward", a, b) for a, b in combinations(sorted(ids), 2)]
    out = []
    for f in (0, 1):  # controlled branches, iteration 40
        for s in (0, 1):
            out.append(("controlled_cross_reward", f"branch_f{f}_distance_r{s}__iter_0040", f"branch_f{f}_semantic_r{s}__iter_0040"))
        for r in ("distance", "semantic"):
            out.append(("controlled_same_reward", f"branch_f{f}_{r}_r0__iter_0040", f"branch_f{f}_{r}_r1__iter_0040"))
    main = [f"{r}{x}__iter_0032" for r in ("distance", "semantic") for x in ("", "_seed1", "_seed2", "_seed3", "_seed4")]
    for a, b in combinations(main, 2):
        out.append(("main_same_reward" if a.split("_")[0] == b.split("_")[0] else "main_cross_reward", a, b))
    return out


def run(root, design, out):
    store = Store(root)
    os.makedirs(out, exist_ok=True)
    rows = []
    for L in (19, 24, 28):
        cache = {}
        for kind, a, b in pairs_for(store, design):
            for c in (a, b):
                if c not in cache:
                    cache[c] = store.load(c, "balanced", L, "final_test")
            (pa, A), (pb, B) = cache[a], cache[b]
            if A is None or B is None:
                continue
            assert pa == pb
            r = {"layer": L, "kind": kind, "a": a, "b": b, "linear_cka": cka(A, B)}
            for k in K_NEIGHBOURS:
                r[f"cknna_k{k}"] = cknna(A, B, k)
                r[f"mutual_knn_k{k}"] = mutual_knn(A, B, k)
            rows.append(r)
    write_csv(os.path.join(out, "pairwise.csv"), rows)
    summ = []
    for L in (19, 24, 28):
        for kind in sorted({r["kind"] for r in rows}):
            g = [r for r in rows if r["layer"] == L and r["kind"] == kind]
            if g:
                summ.append({"layer": L, "kind": kind, "n_pairs": len(g),
                             **{m: float(np.mean([r[m] for r in g])) for m in ("linear_cka", "cknna_k10", "mutual_knn_k10",
                                                                              "cknna_k5", "cknna_k20")}})
    write_csv(os.path.join(out, "summary.csv"), summ)
    lines = ["# CKNNA (local neighbourhood alignment)", "",
             "Huh et al. 2024. Balanced final-test rows. Only differences between kinds matter: CKNNA is high even for "
             "unrelated representations.", "", "| layer | pairs | n | linear CKA | CKNNA k=10 | mutual k-NN k=10 |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {r['layer']} | {r['kind']} | {r['n_pairs']} | {r['linear_cka']:.3f} | {r['cknna_k10']:.3f} | "
              f"{r['mutual_knn_k10']:.3f} |" for r in summ]
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    write_json(os.path.join(out, "config.json"), {"root": root, "design": design, "k": list(K_NEIGHBOURS),
                                                   "rows": "balanced final_test", "layers": [19, 24, 28]})
    return summ


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m analysis.full.cknna")
    p.add_argument("--root", required=True)
    p.add_argument("--design", choices=["full", "partial"], required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    for s in run(a.root, a.design, a.out):
        print(s)


if __name__ == "__main__":
    main()
