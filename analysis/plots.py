"""Figures from a probe run's results.json (analysis/__main__.py) (matplotlib, no display needed)."""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"base": "#7f7f7f", "distance": "#1f77b4", "semantic": "#d62728"}
_OTHER = ("#2ca02c", "#ff7f0e", "#8c564b", "#e377c2")
PAIR_COLOR = "#9467bd"


def color(name: str) -> str:
    """One colour per reward (also for rewards other than distance / semantic)."""
    return COLORS.get(name, _OTHER[sum(map(ord, name)) % len(_OTHER)])


def rewards_of(res: dict) -> list[str]:
    """The rewards a probe/reprobe result compares (older 7B results predate the "rewards" key)."""
    if "rewards" in res:
        return list(res["rewards"])
    return sorted({k.split("_")[0] for k in res["probes"] if "_" in k}, key=lambda r: (r != "distance", r))


def _grid(n: int, cols: int = 3):
    rows_n = -(-n // cols)
    fig, axes = plt.subplots(rows_n, cols, figsize=(5 * cols, 3.8 * rows_n), sharex=True, squeeze=False)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    return fig, axes


def _layers(res):
    return list(range(res["n_layers"]))


def probe_by_layer(res: dict, out: str, iteration: int) -> str:
    concepts = list(res["concepts"])
    fig, axes = _grid(len(concepts))
    for ax, c in zip(axes.flat, concepts):
        meta = res["concepts"][c]
        for name, key in [("base", "base")] + [(r, f"{r}_{iteration}") for r in rewards_of(res)]:
            scores = [r["test"] for r in res["probes"][key][c]]
            ax.plot(_layers(res), scores, label=f"{name}" + ("" if name == "base" else f" @{iteration}"),
                    color=color(name), lw=2 if name != "base" else 1.5, ls="-" if name != "base" else "--")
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
    fig, axes = _grid(len(concepts))
    for ax, c in zip(axes.flat, concepts):
        base = [r["test"] for r in res["probes"]["base"][c]]
        band = sorted(range(len(base)), key=lambda i: base[i])[-5:]
        for name in rewards_of(res):
            ys = []
            for it in iters:
                key = "base" if it == 0 else f"{name}_{it}"
                ys.append(sum(res["probes"][key][c][i]["test"] for i in band) / len(band))
            ax.plot(iters, ys, marker="o", color=color(name), label=name)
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
    rewards = rewards_of(res)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
    last = res["iterations"][-1]
    lines = [(f"base|{r}_{last}", color(r), f"base vs {r}@{last}") for r in rewards]
    if len(rewards) == 2:
        a, b = rewards
        lines.append((f"{a}_{last}|{b}_{last}", PAIR_COLOR, f"{a}@{last} vs {b}@{last}"))
    for pair, col, label in lines:
        a1.plot(_layers(res), res["cka"][pair], color=col, label=label, lw=2)
    a1.set_title("Linear CKA by layer (1 = same representation)")
    a1.set_xlabel("layer")
    a1.grid(alpha=0.3)
    a1.legend(fontsize=8)
    # right: over training, between the two rewards if there are two, else each checkpoint vs base
    a, b = (rewards[0], rewards[1]) if len(rewards) == 2 else ("base", rewards[0])
    for it in res["iterations"]:
        key = f"{a}_{it}|{b}_{it}" if a != "base" else f"base|{b}_{it}"
        a2.plot(_layers(res), res["cka"][key], label=f"iter {it}", lw=1.5)
    a2.set_title(f"CKA({a}, {b}) by layer, over training")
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
    rewards = rewards_of(res)
    its = sorted({int(k.split("_")[1]) for k in res["probes"] if "_" in k})
    last = its[-1]
    n_layers = len(next(iter(res["probes"]["base"].values())))
    fig, axes = _grid(len(concepts))
    for ax, c in zip(axes.flat, concepts):
        meta = res["concepts"][c]
        for label, key in [("base", "base")] + [(f"{r} @{last}", f"{r}_{last}") for r in rewards]:
            col = color(label.split()[0])
            ax.plot(range(n_layers), [r["test"] for r in res["probes"][key][c]], label=label, color=col,
                    ls="--" if key == "base" else "-", lw=1.5 if key == "base" else 2)
        ax.axhline(res["probes"]["base"][c][0]["baseline"], color="k", lw=0.8, ls=":", label="trivial baseline")
        ax.axvspan(res["band"][0], res["band"][-1], color="#eee", zorder=0)
        ax.set_title(f"{c} ({meta['group']}, {'R²' if meta['kind'] == 'regression' else 'acc'}, "
                     f"n_test={res['probes']['base'][c][0]['n_test']})", fontsize=9)
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=7)
    fig.suptitle(f"Probe test score by layer (shaded: band {res['band'][0]}-{res['band'][-1]} used for the tests)")
    fig.tight_layout()
    p1 = os.path.join(out, f"probes_{name}_by_layer.png")
    fig.savefig(p1, dpi=130)
    plt.close(fig)

    pairs = [(f"{r}_{last}", "base", color(r)) for r in rewards]
    if len(rewards) == 2:
        pairs.append((f"{rewards[0]}_{last}", f"{rewards[1]}_{last}", PAIR_COLOR))
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(concepts) * len(pairs) + 1))
    yt, labels = [], []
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


def update_subspace_plots(results_path: str) -> list[str]:
    """Experiment 1 figures: per-layer update statistics, the run x run overlap matrix, update content."""
    import numpy as np

    res = json.load(open(results_path))
    out = os.path.dirname(results_path)
    layers = sorted(int(k) for k in res["layers"])
    names = list(res["runs"])
    L = lambda key: [np.mean(list(res["layers"][str(la)][key].values())) for la in layers]  # noqa: E731
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    axes[0].plot(layers, L("size"), color="#2a78d6", lw=2)
    axes[0].set_title("update size ||H_run − H_base|| / spread of H_base")
    for key, col, lab in (("own_topk", "#8c8b86", "own top-k (upper bound)"), ("shared_loo", "#1baf7a", "shared by the OTHER runs"),
                          ("random", "#cccccc", "random k-dim subspace")):
        axes[1].plot(layers, L(key), color=col, lw=2, label=lab)
    axes[1].set_title(f"fraction of a run's update variance in a {res['k']}-dim subspace")
    axes[1].legend(fontsize=8)
    w = [res["layers"][str(la)]["group_test"]["within"] for la in layers]
    b = [res["layers"][str(la)]["group_test"]["between"] for la in layers]
    if any(v is None for v in b):  # one reward: mean overlap between runs (seeds)
        axes[2].plot(layers, w, color="#2a78d6", lw=2, label="between runs")
    else:
        axes[2].plot(layers, w, color="#2a78d6", lw=2, label="same reward")
        axes[2].plot(layers, b, color="#eb6834", lw=2, ls="--", label="different reward")
    axes[2].axhline(res["chance_overlap"], color="k", lw=0.8, ls=":", label="chance")
    axes[2].set_title(f"subspace overlap between runs (top-{res['k']} directions)")
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel("layer")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    p1 = os.path.join(out, "update_by_layer.png")
    fig.savefig(p1, dpi=130)
    plt.close(fig)

    show = max(la for la in layers if la <= 24)
    M = np.array(res["layers"][str(show)]["overlap"])
    order = sorted(range(len(names)), key=lambda i: (res["runs"][names[i]]["reward"], names[i]))
    fig, ax = plt.subplots(figsize=(1 + 0.6 * len(names), 0.6 * len(names) + 0.8))
    im = ax.imshow(M[np.ix_(order, order)], vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(names)), [names[i] for i in order], rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(names)), [names[i] for i in order], fontsize=8)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{M[order[i], order[j]]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if M[order[i], order[j]] > 0.6 else "black")
    ax.set_title(f"update-subspace overlap, layer {show}", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    p2 = os.path.join(out, "update_overlap_matrix.png")
    fig.savefig(p2, dpi=130)
    plt.close(fig)

    paths = [p1, p2]
    for layer, content in res.get("content", {}).items():
        concepts = list(next(iter(content.values())))
        fig, ax = plt.subplots(figsize=(13, 4))
        feats = [f for f in (("hidden", "#8c8b86", "full hidden state"), ("update", "#2a78d6", "update (H_run − H_base)"),
                             ("update_shared", "#1baf7a", f"update in shared {res['k']}-dim subspace"),
                             ("base_topk", "#eda100", f"control: base's own top-{res['k']} directions"),
                             ("update_random_k", "#cccccc", f"control: random {res['k']}-dim projection of update"))
                 if f[0] in next(iter(next(iter(content.values())).values()))]
        bw = 0.8 / len(feats)
        for f_i, (f, col, lab) in enumerate(feats):
            vals = [[content[n][c][f] for n in content] for c in concepts]
            x = np.arange(len(concepts)) + (f_i - (len(feats) - 1) / 2) * bw
            ax.bar(x, [np.mean(v) for v in vals], bw * 0.92, color=col, label=lab, zorder=3)
            for xi, v in zip(x, vals):
                ax.plot([xi] * len(v), v, "o", color="black", ms=2.5, zorder=4)
        ax.set_xticks(range(len(concepts)), concepts, rotation=20)
        ax.set_ylabel("probe test score (dots = runs)")
        ax.set_title(f"What the RL update encodes (layer {layer})")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        p = os.path.join(out, f"update_content_layer{layer}.png")
        fig.savefig(p, dpi=130)
        plt.close(fig)
        paths.append(p)
    return paths


def perturb_plots(results_path: str) -> list[str]:
    """Experiment 5 figures: representation sensitivity by layer per edit; action-change rates per model."""
    import numpy as np

    res = json.load(open(results_path))
    out = os.path.dirname(results_path)
    kinds = list(res["kinds"])[1:]
    models = res["models"]
    def col(n):
        for key, c in (("distance", COLORS["distance"]), ("semantic", COLORS["semantic"]), ("sparse", "#1baf7a")):
            if key in n:
                return c
        return COLORS["base"]
    fig, axes = plt.subplots(1, len(kinds), figsize=(4.2 * len(kinds), 3.8), sharey=True)
    for ax, kd in zip(axes, kinds):
        for n, m in models.items():
            ax.plot(m["kinds"][kd]["sensitivity"], color=col(n), lw=1.5 if n != "base" else 2,
                    ls="--" if n == "base" else "-", alpha=0.85, label=n)
        ax.set_title(kd, fontsize=10)
        ax.set_xlabel("layer")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("||h(edit) − h(orig)|| / random-pair distance")
    axes[0].legend(fontsize=7)
    fig.suptitle("Representation sensitivity to controlled edits (blue = distance runs, orange = semantic runs)")
    fig.tight_layout()
    p1 = os.path.join(out, "perturb_sensitivity.png")
    fig.savefig(p1, dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4))
    names = list(models)
    w = 0.8 / len(names)
    for i, n in enumerate(names):
        vals = [models[n]["kinds"][kd]["action_change"] for kd in kinds]
        ax.bar(np.arange(len(kinds)) + (i - len(names) / 2 + 0.5) * w, vals, w * 0.92, color=col(n), label=n, zorder=3)
    for j, kd in enumerate(kinds):
        f = models["base"]["kinds"][kd]["frac_optimal_changed"]
        ax.plot([j - 0.42, j + 0.42], [f, f], color="k", lw=1.2, ls=":", zorder=4)
    ax.set_xticks(range(len(kinds)), kinds)
    ax.set_ylabel("greedy action changes after the edit")
    ax.set_title("Policy sensitivity (dotted = how often the OPTIMAL action changes)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    p2 = os.path.join(out, "perturb_actions.png")
    fig.savefig(p2, dpi=130)
    plt.close(fig)
    return [p1, p2]
