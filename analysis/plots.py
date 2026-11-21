"""Figures from a probe run's results.json (analysis/__main__.py) (matplotlib, no display needed)."""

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


def reprobe_plots(results_path: str) -> list[str]:
    """(1) per-layer curves for every concept; (2) band-averaged differences with 95% CIs."""
    res = json.load(open(results_path))
    out = os.path.dirname(results_path)
    name = os.path.basename(results_path)[len("results_"):-len(".json")]
    concepts = list(res["concepts"])
    its = sorted({int(k.split("_")[1]) for k in res["probes"] if "_" in k})
    last = its[-1]
    n_layers = len(next(iter(res["probes"]["base"].values())))
    cols = 3
    rows_n = -(-len(concepts) // cols)
    fig, axes = plt.subplots(rows_n, cols, figsize=(15, 3.6 * rows_n), sharex=True)
    for ax, c in zip(axes.flat, concepts):
        meta = res["concepts"][c]
        for label, key in (("base", "base"), (f"distance @{last}", f"distance_{last}"), (f"semantic @{last}", f"semantic_{last}")):
            col = COLORS[label.split()[0]]
            ax.plot(range(n_layers), [r["test"] for r in res["probes"][key][c]], label=label, color=col,
                    ls="--" if key == "base" else "-", lw=1.5 if key == "base" else 2)
        ax.axhline(res["probes"]["base"][c][0]["baseline"], color="k", lw=0.8, ls=":", label="trivial baseline")
        ax.axvspan(res["band"][0], res["band"][-1], color="#eee", zorder=0)
        ax.set_title(f"{c} ({meta['group']}, {'R²' if meta['kind'] == 'regression' else 'acc'}, "
                     f"n_test={res['probes']['base'][c][0]['n_test']})", fontsize=9)
        ax.grid(alpha=0.3)
    for ax in list(axes.flat)[len(concepts):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7)
    fig.suptitle(f"Probe test score by layer (shaded: band {res['band'][0]}-{res['band'][-1]} used for the tests)")
    fig.tight_layout()
    p1 = os.path.join(out, f"probes_{name}_by_layer.png")
    fig.savefig(p1, dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 0.55 * len(concepts) * 3 + 1))
    yt, labels = [], []
    pairs = ((f"distance_{last}", "base", COLORS["distance"]), (f"semantic_{last}", "base", COLORS["semantic"]),
             (f"distance_{last}", f"semantic_{last}", "#9467bd"))
    y = 0
    for c in concepts:
        for x, b, col in pairs:
            t = res["tests"].get(f"{c}|{x}-{b}")
            if not t:
                continue
            ax.errorbar(t["diff"], y, xerr=[[t["diff"] - t["ci95"][0]], [t["ci95"][1] - t["diff"]]], fmt="o", color=col)
            yt.append(y)
            labels.append(f"{c}: {x.split('_')[0]} − {b.split('_')[0]}")
            y += 1
        y += 0.6
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(yt)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(f"difference in probe score, mean over layers {res['band'][0]}-{res['band'][-1]} (95% cluster-bootstrap CI)")
    ax.set_title(f"Model differences at iteration {last}")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    p2 = os.path.join(out, f"probes_{name}_differences.png")
    fig.savefig(p2, dpi=130)
    plt.close(fig)
    return [p1, p2]
