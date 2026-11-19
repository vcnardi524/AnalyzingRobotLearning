"""Figures from analysis/run.py's results.json (matplotlib, no display needed)."""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"base": "#7f7f7f", "distance": "#1f77b4", "semantic": "#d62728"}


def _layers(res):
    return list(range(res["n_layers"]))


def probe_by_layer(res: dict, out: str, iteration: int) -> str:
    concepts = list(res["concepts"])
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for ax, c in zip(axes.flat, concepts):
        meta = res["concepts"][c]
        for name, key in (("base", "base"), ("distance", f"distance_{iteration}"), ("semantic", f"semantic_{iteration}")):
            scores = [r["test"] for r in res["probes"][key][c]]
            ax.plot(_layers(res), scores, label=f"{name}" + ("" if name == "base" else f" @{iteration}"),
                    color=COLORS[name], lw=2 if name != "base" else 1.5, ls="-" if name != "base" else "--")
        ax.axhline(res["probes"]["base"][c][0]["baseline"], color="k", lw=0.8, ls=":", label="trivial baseline")
        ax.set_title(f"{c} ({meta['group']}, {'R²' if meta['kind'] == 'regression' else 'accuracy'})")
        ax.set_xlabel("layer (0 = embeddings)")
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(f"Linear probe test score by layer: base vs GRPO models at iteration {iteration}")
    fig.tight_layout()
    path = os.path.join(out, f"probes_by_layer_iter{iteration}.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def probe_over_training(res: dict, out: str) -> str:
    """Score at a fixed mid/late layer band (mean of the best 5 layers of the base model) vs iteration."""
    concepts = list(res["concepts"])
    iters = [0] + res["iterations"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for ax, c in zip(axes.flat, concepts):
        base = [r["test"] for r in res["probes"]["base"][c]]
        band = sorted(range(len(base)), key=lambda i: base[i])[-5:]
        for name in ("distance", "semantic"):
            ys = []
            for it in iters:
                key = "base" if it == 0 else f"{name}_{it}"
                ys.append(sum(res["probes"][key][c][i]["test"] for i in band) / len(band))
            ax.plot(iters, ys, marker="o", color=COLORS[name], label=name)
        ax.set_title(f"{c}: mean of base's best 5 layers {sorted(band)}", fontsize=9)
        ax.set_xlabel("GRPO iteration")
        ax.set_xscale("symlog", linthresh=4)
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("Probe score over training (same layers for every checkpoint)")
    fig.tight_layout()
    path = os.path.join(out, "probes_over_training.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def cka_plots(res: dict, out: str) -> str:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
    last = res["iterations"][-1]
    for pair, color, label in ((f"base|distance_{last}", COLORS["distance"], f"base vs distance@{last}"),
                               (f"base|semantic_{last}", COLORS["semantic"], f"base vs semantic@{last}"),
                               (f"distance_{last}|semantic_{last}", "#9467bd", f"distance@{last} vs semantic@{last}")):
        a1.plot(_layers(res), res["cka"][pair], color=color, label=label, lw=2)
    a1.set_title("Linear CKA by layer (1 = same representation)")
    a1.set_xlabel("layer")
    a1.grid(alpha=0.3)
    a1.legend(fontsize=8)
    for it in res["iterations"]:
        a2.plot(_layers(res), res["cka"][f"distance_{it}|semantic_{it}"], label=f"iter {it}", lw=1.5)
    a2.set_title("CKA(distance, semantic) by layer, over training")
    a2.set_xlabel("layer")
    a2.grid(alpha=0.3)
    a2.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(out, "cka.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def all_plots(results_path: str) -> list[str]:
    res = json.load(open(results_path))
    out = os.path.dirname(results_path)
    return [probe_by_layer(res, out, res["iterations"][-1]), probe_by_layer(res, out, res["iterations"][1]),
            probe_over_training(res, out), cka_plots(res, out)]
