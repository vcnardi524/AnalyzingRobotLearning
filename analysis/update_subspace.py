"""Experiment 1: is there a shared ("universal") RL update across runs and rewards?

    python -m analysis.update_subspace [--tags initial,seed1,...] [--out results/probing/update_subspace]

For every trained run r (each probing dir = one training seed, holding distance_<it> and semantic_<it>),
take its FINAL checkpoint and the update on the shared probe states:

    D_r[layer] = H_r[layer] - H_base[layer]          (N states x 3584)

and ask, per layer:
  size        ||D_r|| / ||H_base - mean(H_base)||: how much the layer changed
  shift       fraction of ||D_r||^2 that is one constant vector (the same push for every state)
  overlap     subspace overlap of the state-dependent updates of two runs:
              ||U_r^T U_s||_F^2 / k for their top-k principal directions (1 = same subspace,
              chance = k / 3584). Matrix over all runs; within-reward vs between-reward means, with an
              exact permutation test over reward labels.
  shared      leave-one-run-out: the top-k subspace shared by the OTHER runs explains what fraction of
              run r's update variance? (vs. r's own top-k, the upper bound, and a random subspace)
  content     what the update encodes: linear probes for every concept on D_r itself and on its
              projection onto the shared subspace, next to probes on H_r (analysis/probes.py, seed split),
              with two same-size controls: the base model's own top-k directions, and a random k-dim
              projection of D_r.

Needs only saved hidden states (analysis.run output), so it runs on CPU.
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import time

import numpy as np

from analysis import probe_data
from analysis.probes import probe, seed_split


def top_basis(D: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-k right singular vectors (d x k) of the centered rows of D, and all singular values."""
    import torch

    X = torch.tensor(D - D.mean(0, keepdims=True), dtype=torch.float32)
    _, s, vh = torch.linalg.svd(X, full_matrices=False)
    return vh[:k].T.numpy(), s.numpy()


def overlap(U: np.ndarray, V: np.ndarray) -> float:
    """Mean squared cosine of the principal angles between two k-dim subspaces (orthonormal columns)."""
    return float(np.linalg.norm(U.T @ V) ** 2 / U.shape[1])


def explained(D: np.ndarray, S: np.ndarray) -> float:
    """Fraction of the centered variance of D lying in span(S) (orthonormal columns)."""
    X = D - D.mean(0, keepdims=True)
    return float(np.linalg.norm(X @ S) ** 2 / np.linalg.norm(X) ** 2)


def shared_basis(bases: list[np.ndarray], k: int) -> np.ndarray:
    """Top-k directions common to several subspaces: left singular vectors of their concatenated bases."""
    u, _, _ = np.linalg.svd(np.concatenate(bases, axis=1), full_matrices=False)
    return u[:, :k]


def group_test(M: np.ndarray, labels: list[str]) -> dict:
    """Mean within-group minus between-group overlap, exact permutation p over balanced relabelings."""
    n = len(labels)

    def stat(lab):
        w = [M[i, j] for i, j in itertools.combinations(range(n), 2) if lab[i] == lab[j]]
        b = [M[i, j] for i, j in itertools.combinations(range(n), 2) if lab[i] != lab[j]]
        return float(np.mean(w) - np.mean(b)), float(np.mean(w)), float(np.mean(b))

    groups = sorted(set(labels))
    if len(groups) < 2:  # one reward (e.g. the partial-view runs): only the mean pairwise overlap
        w = float(np.mean([M[i, j] for i, j in itertools.combinations(range(n), 2)]))
        return {"within": w, "between": None, "diff": None, "p_perm": None, "n_relabelings": 0}
    obs, w, b = stat(labels)
    n0 = labels.count(groups[0])
    perms = []
    for idx in itertools.combinations(range(n), n0):
        lab = [groups[0] if i in idx else groups[1] for i in range(n)]
        perms.append(stat(lab)[0])
    return {"within": w, "between": b, "diff": obs, "p_perm": float(np.mean([p >= obs - 1e-12 for p in perms])),
            "n_relabelings": len(perms)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tags", default="auto", help="probing dirs under --root (auto = initial + seed*)")
    p.add_argument("--root", default="results/probing", help="directory holding the probing dirs")
    p.add_argument("--rewards", default="distance,semantic", help="rewards in every probing dir (one is allowed)")
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--probe-layers", default="20,24,28")
    p.add_argument("--iteration", default="32", help="checkpoint compared for EVERY run (32 exists in all runs and is "
                                                     "past the plateau); 'max' = each probing dir's last iteration")
    p.add_argument("--out", default="results/probing/update_subspace")
    a = p.parse_args(argv)
    t0 = time.time()
    root = a.root
    tags = (["initial"] + sorted(os.path.basename(d) for d in glob.glob(f"{root}/seed[0-9]*")) if a.tags == "auto"
            else a.tags.split(","))
    tags = [t for t in tags if os.path.exists(f"{root}/{t}/results.json")]
    states = probe_data.load(f"{root}/{tags[0]}/states.jsonl")
    for t in tags[1:]:
        if probe_data.load(f"{root}/{t}/states.jsonl") != states:
            raise SystemExit(f"probe states of {t} differ from {tags[0]}")
    base = np.load(f"{root}/{tags[0]}/hidden/base.npy", mmap_mode="r")

    runs = {}  # name -> (path to hidden states, reward, seed tag, iteration)
    for k_seed, t in enumerate(tags):
        its = json.load(open(f"{root}/{t}/results.json"))["iterations"]
        it = max(its) if a.iteration == "max" else int(a.iteration)
        if it not in its:
            raise SystemExit(f"{t} has no iteration {it} (has {its})")
        for reward in a.rewards.split(","):
            runs[f"{reward}_s{k_seed}"] = (f"{root}/{t}/hidden/{reward}_{it}.npy", reward, t, it)
    names = list(runs)
    labels = [runs[n][1] for n in names]
    n_layers = base.shape[1]
    d = base.shape[2]
    print(f"{len(names)} runs from {tags}; final iterations { {n: r[3] for n, r in runs.items()} }", flush=True)

    out = {"runs": {n: {"reward": r[1], "tag": r[2], "iteration": r[3]} for n, r in runs.items()}, "k": a.k,
           "chance_overlap": a.k / d, "layers": {}}
    H = {n: np.load(runs[n][0], mmap_mode="r") for n in names}
    keep_bases = {}
    for layer in range(1, n_layers):
        hb = np.asarray(base[:, layer], dtype=np.float32)
        scale = np.linalg.norm(hb - hb.mean(0))
        D = {n: np.asarray(H[n][:, layer], dtype=np.float32) - hb for n in names}
        bases = {n: top_basis(D[n], a.k)[0] for n in names}
        M = np.array([[overlap(bases[x], bases[y]) for y in names] for x in names])
        rng = np.random.default_rng(layer)
        rand = np.linalg.qr(rng.normal(size=(d, a.k)))[0]
        rec = {"size": {n: float(np.linalg.norm(D[n]) / scale) for n in names},
               "shift": {n: float(len(D[n]) * np.linalg.norm(D[n].mean(0)) ** 2 / np.linalg.norm(D[n]) ** 2) for n in names},
               "mean_shift_cos": [[float(np.dot(D[x].mean(0), D[y].mean(0)) /
                                         (np.linalg.norm(D[x].mean(0)) * np.linalg.norm(D[y].mean(0)))) for y in names] for x in names],
               "overlap": M.tolist(), "group_test": group_test(M, labels), "shared_loo": {}, "own_topk": {}, "random": {}}
        for n in names:
            S = shared_basis([bases[m] for m in names if m != n], a.k)
            rec["shared_loo"][n] = explained(D[n], S)
            rec["own_topk"][n] = explained(D[n], bases[n])
            rec["random"][n] = explained(D[n], rand)
        out["layers"][layer] = rec
        if layer in [int(x) for x in a.probe_layers.split(",")]:
            keep_bases[layer] = (bases, D)
        g = rec["group_test"]
        print(f"layer {layer:2d}: size {np.mean(list(rec['size'].values())):.2f}  shift {np.mean(list(rec['shift'].values())):.2f}  "
              + (f"overlap within {g['within']:.3f} between {g['between']:.3f} (p={g['p_perm']:.2f}, chance {a.k / d:.4f})  "
                 if g["between"] is not None else f"overlap between runs {g['within']:.3f} (chance {a.k / d:.4f})  ") +
              f"shared-LOO {np.mean(list(rec['shared_loo'].values())):.2f} vs own {np.mean(list(rec['own_topk'].values())):.2f}",
              flush=True)

    # what does the update encode? probes on H_r, on D_r, and on D_r projected onto the shared (LOO) subspace
    states, concepts = probe_data.with_all_labels(states)
    seeds = np.array([s["seed"] for s in states])
    train, val, test = seed_split(seeds)
    out["content"] = {}
    for layer, (bases, D) in keep_bases.items():
        out["content"][layer] = {}
        for n in names:
            S = shared_basis([bases[m] for m in names if m != n], a.k)
            hb = np.asarray(base[:, layer], dtype=np.float32)
            rand = np.linalg.qr(np.random.default_rng(layer).normal(size=(hb.shape[1], a.k)))[0]
            feats = {"hidden": np.asarray(H[n][:, layer], dtype=np.float32), "update": D[n],
                     "update_shared": (D[n] - D[n].mean(0)) @ S,
                     # same-size controls: is the shared subspace special, or would any k dims do?
                     "base_topk": (hb - hb.mean(0)) @ top_basis(hb, a.k)[0],
                     "update_random_k": (D[n] - D[n].mean(0)) @ rand}
            out["content"][layer][n] = {}
            for c, meta in concepts.items():
                keep = np.array([s[c] is not None for s in states])
                y = [s[c] for s in states if s[c] is not None]
                out["content"][layer][n][c] = {
                    f: probe(X[keep], y, meta["kind"], meta.get("classes"), train[keep], val[keep], test[keep],
                             device="cpu")["test"] for f, X in feats.items()}
        print(f"content probes layer {layer} done ({time.time() - t0:.0f}s)", flush=True)

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "results.json")
    json.dump(out, open(path, "w"), indent=1)
    print("wrote", path)
    from analysis.plots import update_subspace_plots

    for f in update_subspace_plots(path):
        print("figure:", f)


if __name__ == "__main__":
    main()
