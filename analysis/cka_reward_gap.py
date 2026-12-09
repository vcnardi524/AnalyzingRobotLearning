"""Reward gap in the all-pairs CKA matrix: are runs with the same reward more alike than runs with different rewards?

    python -m analysis.cka_reward_gap --from results/cka_matrix_1p5b/full --out results/figures/1p5b

Reads cka_matrix.json (analysis/cka_matrix.py) of a design with exactly two rewards and the same training seeds
(tags) for both. For every iteration that every run has, and every layer:

  gap   mean CKA over pairs of runs with the same reward - mean over pairs with different rewards
        (same iteration, never a run with itself)
  p     share of all ways to split the runs into two groups of the true sizes whose gap is at least the true
        one (exact permutation over run labels; with 3 vs 3 runs the smallest possible p is 0.1)

Writes reward_gap.json and reward_gap.png (gap over training for a few layers, and the run x run matrix at the
last iteration). CPU only, seconds.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os

import numpy as np

LAYER_RAMP = ("#84b9f3", "#338ced", "#1b64be", "#0e3d7e")  # ordinal blue (steps 250 / 400 / 550 / 700)
REWARD_COLOR = {"distance": "#00b894", "semantic": "#f47230"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e7e7e7"


def runs_and_iterations(models: list[dict]) -> tuple[list[tuple[str, str]], list[int]]:
    """(reward, seed) of every run, distance first, and the iterations every run has."""
    runs = sorted({(m["reward"], m["seed"]) for m in models if m["reward"] != "base"},
                  key=lambda r: (r[0] != "distance", r[0], r[1]))
    rewards = sorted({r for r, _ in runs})
    if len(rewards) != 2:
        raise SystemExit(f"need exactly two rewards, found {rewards}")
    its = set.intersection(*({m["iteration"] for m in models if (m["reward"], m["seed"]) == r} for r in runs))
    return runs, sorted(its)


def pair_matrix(C: np.ndarray, models: list[dict], runs, it: int, layer: int) -> np.ndarray:
    idx = {(m["reward"], m["seed"], m["iteration"]): i for i, m in enumerate(models)}
    k = [idx[(r, s, it)] for r, s in runs]
    return C[layer][np.ix_(k, k)]


def gap_of(S: np.ndarray, labels) -> float:
    same, cross = [], []
    for i, j in itertools.combinations(range(len(labels)), 2):
        (same if labels[i] == labels[j] else cross).append(S[i, j])
    return float(np.mean(same) - np.mean(cross))


def splits(labels) -> list[list[int]]:
    """Every relabelling with the true group sizes (each partition counted once, the true one included)."""
    n, k = len(labels), sum(1 for x in labels if x == labels[0])
    out = []
    for c in itertools.combinations(range(n), k):
        lab = [0 if i in c else 1 for i in range(n)]
        if k * 2 == n and lab[0] != 0:
            continue  # same partition as its complement
        out.append(lab)
    return out


def compute(res: dict) -> dict:
    models, C = res["models"], np.array(res["cka"], dtype=float)
    runs, its = runs_and_iterations(models)
    labels = [0 if r == runs[0][0] else 1 for r, _ in runs]
    perms = splits(labels)
    gap, p = [], []
    for layer in range(C.shape[0]):
        g_l, p_l = [], []
        for it in its:
            S = pair_matrix(C, models, runs, it, layer)
            if not np.isfinite(S).all():
                g_l.append(None), p_l.append(None)
                continue
            g = gap_of(S, labels)
            null = [gap_of(S, lab) for lab in perms]
            g_l.append(round(g, 5)), p_l.append(round(float(np.mean([x >= g - 1e-12 for x in null])), 4))
        gap.append(g_l), p.append(p_l)
    return {"runs": [f"{r} {s}" for r, s in runs], "rewards": [runs[0][0], runs[-1][0]], "iterations": its,
            "n_splits": len(perms), "min_p": round(1 / len(perms), 4), "gap": gap, "p": p}


def figure(res: dict, out: dict, path: str, layers: list[int], title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    its, models, C = out["iterations"], res["models"], np.array(res["cka"], dtype=float)
    runs, _ = runs_and_iterations(models)
    fig, (ax, axm) = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1.35, 1]})
    x = np.arange(len(its))
    for color, layer in zip(LAYER_RAMP, layers):
        g = np.array([np.nan if v is None else v for v in out["gap"][layer]], dtype=float)
        pv = np.array([np.nan if v is None else v for v in out["p"][layer]], dtype=float)
        ax.plot(x, g, color=color, lw=2, label=f"layer {layer}", zorder=3)
        best = pv <= out["min_p"] + 1e-9
        ax.scatter(x[best], g[best], s=42, color=color, edgecolor="white", linewidth=1.5, zorder=4)
        ax.scatter(x[~best], g[~best], s=42, facecolor="white", edgecolor=color, linewidth=1.5, zorder=4)
        if np.isfinite(g[-1]):
            ax.annotate(f"layer {layer}", (x[-1], g[-1]), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=9, color=TEXT2)
    ax.axhline(0, color="#c2c2c2", lw=1, zorder=1)
    ax.set_xticks(x, [str(i) for i in its])
    ax.set_xlim(-0.4, len(its) - 0.4 + 1.3)
    ax.set_xlabel("training iteration", color=TEXT2)
    ax.set_ylabel("same-reward CKA − cross-reward CKA", color=TEXT2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=TEXT2)
    ax.set_title("Reward gap over training", loc="left", fontsize=11, color=TEXT)
    ax.text(0, -0.2, f"Filled marker: the true reward split is the most extreme of all {out['n_splits']} ways to split "
            f"the runs (p = {out['min_p']:.2g}, the smallest possible).", transform=ax.transAxes, fontsize=8, color=TEXT2)
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    layer = layers[-1]
    S = pair_matrix(C, models, runs, its[-1], layer)
    off = S[~np.eye(len(S), dtype=bool)]
    im = axm.imshow(S, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue", ["#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"]), vmin=np.floor(off.min() * 20) / 20, vmax=1)
    for i in range(len(S)):
        for j in range(len(S)):
            v = S[i, j]
            axm.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                     color="white" if v > (off.min() + 1) / 2 else TEXT)
    names = [f"{r[:4]} {s}" for r, s in runs]
    axm.set_xticks(range(len(S)), names, rotation=45, ha="right", fontsize=8, color=TEXT2)
    axm.set_yticks(range(len(S)), names, fontsize=8, color=TEXT2)
    for k, (r, _) in enumerate(runs):  # reward swatches; label text stays in text ink
        axm.add_patch(plt.Rectangle((-0.78, k - 0.22), 0.2, 0.44, color=REWARD_COLOR.get(r, "#8c8b86"),
                                    clip_on=False, transform=axm.transData))
    axm.set_xlim(-0.5, len(S) - 0.5)
    axm.tick_params(axis="y", pad=24, length=0)
    axm.set_title(f"CKA between runs, iteration {its[-1]}, layer {layer}", loc="left", fontsize=11, color=TEXT)
    for s in axm.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=axm, fraction=0.046, pad=0.04).outline.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--from", dest="src", required=True, help="a cka_matrix output dir (with cka_matrix.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="14,21,24,28", help="up to 4 layers for the figure; the last one is the matrix")
    ap.add_argument("--title", default=None)
    a = ap.parse_args(argv)
    res = json.load(open(os.path.join(a.src, "cka_matrix.json")))
    out = compute(res)
    out["source"] = a.src
    layers = [int(x) for x in a.layers.split(",")][:4]
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "reward_gap.json"), "w"))
    title = a.title or (f"Same-reward runs vs cross-reward runs ({len(out['runs']) // 2} vs {len(out['runs']) // 2} "
                        f"runs, {res.get('view', '')} view)")
    figure(res, out, os.path.join(a.out, "reward_gap.png"), layers, title)
    last = len(out["iterations"]) - 1
    for layer in layers:
        print(f"layer {layer:2d}, iteration {out['iterations'][last]}: gap {out['gap'][layer][last]:+.3f}, "
              f"p = {out['p'][layer][last]}")
    print("wrote", os.path.join(a.out, "reward_gap.png"))


if __name__ == "__main__":
    main()
