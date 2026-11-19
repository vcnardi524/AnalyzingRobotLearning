"""Simple summary figures for the README (docs/figures/*.png). CPU only, reads saved results.

    python -m analysis.readme_figures

Colors follow the entity in every figure: distance = blue, semantic = orange, base = gray,
distance-vs-semantic = aqua (first three slots of the dataviz reference palette).
"""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = "docs/figures"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8c8b86"
GRPO = "results/grpo/pickupdist_7b_{}/metrics.jsonl"
PROBE = "results/probing/initial"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 11, "axes.titlesize": 13,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
})


def _save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def _end_label(ax, x, y, text, color, dy=0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", color=INK, fontsize=10,
                fontweight="bold")
    ax.plot([], [], color=color)


def training_curves():
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for run, color, label, dy in (("distance", BLUE, "distance reward", 7), ("semantic", ORANGE, "semantic reward", -7)):
        ms = [json.loads(line) for line in open(GRPO.format(run))]
        pts = [(m["iteration"], m["eval"]["success_rate"] * 100) for m in ms if "eval" in m]
        x, y = zip(*pts)
        ax.plot(x, y, color=color, lw=2, marker="o", ms=6, mec=SURFACE, mew=1.5, label=label)
        _end_label(ax, x[-1], y[-1], f"{label}  {y[-1]:.0f}%", color, dy)
    ax.set_xlim(-2, 104)
    ax.set_ylim(0, 100)
    ax.set_xlabel("GRPO iteration")
    ax.set_ylabel("greedy success on 50 held-out rooms (%)")
    ax.set_title("Both rewards teach the task: 22% → ~85% success")
    ax.legend(loc="lower right")
    _save(fig, "training_curves.png")


def observation_formats():
    rows = {}
    for name, label in (("pickupdist_7b_baseline", "Grid map"), ("pickupdist_7b_text_baseline", "Text description")):
        g = json.load(open(f"results/{name}/act_greedy/metrics.json"))["success_rate"] * 100
        s = json.load(open(f"results/{name}/groups_k8/metrics.json"))["success_rate"] * 100
        rows[label] = (g, s)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(2)
    w = 0.36
    for i, (label, color) in enumerate((("Grid map", GRAY), ("Text description", AQUA))):
        vals = rows[label]
        bars = ax.bar(x + (i - 0.5) * (w + 0.02), vals, w, color=color, label=label, zorder=3)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.0f}%", (b.get_x() + b.get_width() / 2, v), xytext=(0, 4), textcoords="offset points",
                        ha="center", color=INK, fontsize=10, fontweight="bold")
    ax.set_xticks(x, ["greedy (50 rooms)", "sampled, T=1 (8 rooms × 8)"])
    ax.set_ylim(0, 85)
    ax.set_ylabel("zero-shot success (%)")
    ax.set_title("Untrained Qwen-7B can't read the ASCII map; it can read text")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    _save(fig, "observation_formats.png")


def _band_mean(res, key, concept):
    return float(np.mean([res["probes"][key][concept][layer]["test"] for layer in res["band"]]))


def target_dir_over_training():
    res = json.load(open(os.path.join(PROBE, "results_v2.json")))
    its = sorted({int(k.split("_")[1]) for k in res["probes"] if "_" in k})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=False)
    for ax, concept, title in ((axes[0], "target_dir", "Direction to the target"),
                               (axes[1], "opt_action", "Best next action")):
        base = _band_mean(res, "base", concept) * 100
        for run, color, label, dy in (("distance", BLUE, "distance reward", 7), ("semantic", ORANGE, "semantic reward", -7)):
            y = [base] + [_band_mean(res, f"{run}_{it}", concept) * 100 for it in its]
            x = [0] + its
            ax.plot(x, y, color=color, lw=2, marker="o", ms=6, mec=SURFACE, mew=1.5, label=label)
            _end_label(ax, x[-1], y[-1], f"{y[-1]:.1f}%", color, dy)
        ax.set_xscale("symlog", linthresh=4)
        ax.set_xticks([0, 4, 12, 32, 80], ["0\n(base)", "4", "12", "32", "80"])
        ax.set_xlim(-0.3, 140)
        ax.set_xlabel("GRPO iteration")
        ax.set_ylabel(f"probe accuracy, layers {res['band'][0]}–{res['band'][-1]} (%)")
        ax.set_title(f"{title} ({concept})")
    axes[0].legend(loc="upper left")
    fig.suptitle("The distance reward makes spatial information more linearly readable; the semantic reward doesn't",
                 x=0.01, ha="left", fontsize=12, color=INK2)
    fig.tight_layout()
    _save(fig, "probe_over_training.png")


def probe_differences():
    res = json.load(open(os.path.join(PROBE, "results_v2.json")))
    last = max(int(k.split("_")[1]) for k in res["probes"] if "_" in k)
    order = [("target_dir", "direction to target (spatial)"), ("opt_action", "best next action (decision)"),
             ("dist", "actions to target, R² (spatial)"), ("target_color", "target's color, type-only missions (semantic)"),
             ("target_type", "target's type, color-only missions (semantic)"),
             ("target_closer", "target closer than wrong object (semantic)"), ("n_targets", "number of targets (semantic)")]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for i, (c, label) in enumerate(order):
        t = res["tests"][f"{c}|distance_{last}-semantic_{last}"]
        d, lo, hi = (v * 100 for v in (t["diff"], *t["ci95"]))
        sig = lo > 0 or hi < 0
        color = BLUE if sig and d > 0 else (ORANGE if sig else GRAY)
        ax.plot([lo, hi], [i, i], color=color, lw=2, solid_capstyle="round")
        ax.plot(d, i, "o", color=color, ms=8, mec=SURFACE, mew=1.5)
        ax.annotate(f"{d:+.1f}", (hi, i), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9,
                    color=INK if sig else INK2, fontweight="bold" if sig else "normal")
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(order)), [lbl for _, lbl in order])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("distance model − semantic model, probe score (points, 95% CI)")
    ax.set_title(f"Where the two models differ (iteration {last}, layers {res['band'][0]}–{res['band'][-1]})")
    ax.text(0.01, 0.98, "blue = significantly higher in the distance model\ngray = no significant difference",
            transform=ax.transAxes, ha="left", va="top", fontsize=9, color=INK2)
    _save(fig, "probe_differences.png")


def cka_by_layer():
    res = json.load(open(os.path.join(PROBE, "results.json")))
    last = res["iterations"][-1]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.axvspan(14, res["n_layers"] - 1, color="#f1f0ec", zorder=0)
    ax.text(14.3, 0.53, "layers GRPO changed", fontsize=9, color=INK2, va="bottom")
    for key, color, label in ((f"base|distance_{last}", BLUE, "base vs distance"),
                              (f"base|semantic_{last}", ORANGE, "base vs semantic"),
                              (f"distance_{last}|semantic_{last}", AQUA, "distance vs semantic")):
        y = res["cka"][key]
        ax.plot(range(len(y)), y, color=color, lw=2, label=label)
    ax.annotate("the two GRPO models stay\nmore alike than either is to base", (24, 0.805), xytext=(18.5, 0.93),
                fontsize=9, color=INK2, arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8})
    ax.set_xlim(0, res["n_layers"] - 0.5)
    ax.set_ylim(0.5, 1.02)
    ax.set_xlabel("layer (0 = embeddings)")
    ax.set_ylabel("linear CKA (1 = identical)")
    ax.set_title(f"How similar are the representations? (iteration {last})")
    ax.legend(loc="lower left")
    _save(fig, "cka_by_layer.png")


if __name__ == "__main__":
    observation_formats()
    training_curves()
    target_dir_over_training()
    probe_differences()
    cka_by_layer()
