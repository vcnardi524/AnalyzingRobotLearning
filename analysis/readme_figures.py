"""Simple summary figures for the README (results/figures/*.png). CPU only, reads saved results.

    python -m analysis.readme_figures

Colors follow the entity in every figure: distance = blue, semantic = orange, base = gray,
distance-vs-semantic = aqua (first three slots of the dataviz reference palette). Training seed is
shown by line style: seed 0 solid / filled markers, seed 1 dashed / hollow markers.
"""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = "results/figures"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8c8b86"
GRPO = "results/grpo/pickupdist_7b_{}/metrics.jsonl"
PROBE = "results/probing/initial"
SEEDS = [("", "initial", 80, "-", "seed 0"), ("_seed1", "seed1", 64, "--", "seed 1")]  # run suffix, probe tag, final it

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
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for run, color, label in (("distance", BLUE, "distance reward"), ("semantic", ORANGE, "semantic reward")):
        for suffix, _, _, ls, seed in SEEDS:
            ms = [json.loads(line) for line in open(GRPO.format(run + suffix))]
            pts = [(m["iteration"], m["eval"]["success_rate"] * 100) for m in ms if "eval" in m]
            x, y = zip(*pts)
            ax.plot(x, y, color=color, lw=2, ls=ls, marker="o", ms=6, mew=1.5,
                    mfc=color if ls == "-" else SURFACE, mec=color if ls == "--" else SURFACE, label=f"{label}, {seed}")
            ax.annotate(f"{y[-1]:.0f}%", (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=9, color=INK, fontweight="bold")
    ax.set_xlim(-2, 92)
    ax.set_ylim(0, 100)
    ax.set_xlabel("GRPO iteration")
    ax.set_ylabel("greedy success on 50 held-out rooms (%)")
    ax.set_title("Both rewards teach the task: 22% → 72–88% success (2 seeds each)")
    ax.legend(loc="lower right", fontsize=9, handlelength=4)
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
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), sharey=False)
    for ax, concept, title in ((axes[0], "target_dir", "Direction to the target"),
                               (axes[1], "opt_action", "Best next action")):
        for _, tag, _, ls, seed in SEEDS:
            res = json.load(open(os.path.join("results/probing", tag, "results_v2.json")))
            its = sorted({int(k.split("_")[1]) for k in res["probes"] if "_" in k})
            base = _band_mean(res, "base", concept) * 100
            for run, color, label in (("distance", BLUE, "distance reward"), ("semantic", ORANGE, "semantic reward")):
                y = [base] + [_band_mean(res, f"{run}_{it}", concept) * 100 for it in its]
                x = list(range(len(its) + 1))  # 0=base, then 4, 12, 32, final (80 for seed 0, 64 for seed 1)
                ax.plot(x, y, color=color, lw=2, ls=ls, marker="o", ms=6, mew=1.5,
                        mfc=color if ls == "-" else SURFACE, mec=color if ls == "--" else SURFACE, label=f"{label}, {seed}")
        ax.set_xticks(range(5), ["base", "4", "12", "32", "final\n(s0: 80, s1: 64)"])
        ax.set_xlim(-0.3, 4.3)
        ax.set_xlabel("GRPO iteration")
        ax.set_ylabel(f"probe accuracy, layers {res['band'][0]}–{res['band'][-1]} (%)")
        ax.set_title(f"{title} ({concept})")
    axes[0].legend(loc="upper left", fontsize=8, handlelength=4)
    fig.suptitle("The seed-0 gap (distance > semantic) does not replicate in seed 1: there it reverses for target_dir",
                 x=0.01, ha="left", fontsize=12, color=INK2)
    fig.tight_layout()
    _save(fig, "probe_over_training.png")


def probe_differences():
    order = [("target_dir", "direction to target (spatial)"), ("opt_action", "best next action (decision)"),
             ("dist", "actions to target, R² (spatial)"), ("target_color", "target's color, type-only missions (semantic)"),
             ("target_type", "target's type, color-only missions (semantic)"),
             ("target_closer", "target closer than wrong object (semantic)"), ("n_targets", "number of targets (semantic)")]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for k, (_, tag, last, ls, seed) in enumerate(SEEDS):
        res = json.load(open(os.path.join("results/probing", tag, "results_v2.json")))
        for i, (c, label) in enumerate(order):
            t = res["tests"][f"{c}|distance_{last}-semantic_{last}"]
            d, lo, hi = (v * 100 for v in (t["diff"], *t["ci95"]))
            sig = lo > 0 or hi < 0
            color = BLUE if sig and d > 0 else (ORANGE if sig else GRAY)
            y = i + (k - 0.5) * 0.34
            ax.plot([lo, hi], [y, y], color=color, lw=2, ls=ls, solid_capstyle="round")
            ax.plot(d, y, "o", ms=7, mew=1.5, mfc=color if k == 0 else SURFACE, mec=color if k else SURFACE, color=color)
            ax.annotate(f"{d:+.1f} ({seed}, it {last})", (hi, y), xytext=(5, 0), textcoords="offset points", va="center",
                        fontsize=8, color=INK if sig else INK2, fontweight="bold" if sig else "normal")
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(order)), [lbl for _, lbl in order])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-8, 22)
    ax.set_xlabel("distance model − semantic model, probe score (points, 95% CI, layers 19–28)")
    ax.set_title("Model differences per seed: none is consistent across both seeds")
    fig.text(0.99, -0.02, "blue = significantly higher in distance, orange = significantly higher in semantic, "
             "gray = not significant;  filled/solid = seed 0, hollow/dashed = seed 1", ha="right", va="top",
             fontsize=8, color=INK2)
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


def seed_vs_reward():
    res = json.load(open("results/probing/seed_compare.json"))
    kinds = ["same reward, different seed", "different reward, same seed", "different reward and seed"]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    for i, kind in enumerate(kinds):
        for pair, k in res["kind"].items():
            if k != kind:
                continue
            v = float(np.mean(res["cka"][pair][18:]))
            ax.plot(v, i, "o", ms=9, color=AQUA if "different reward" in kind else GRAY, mec=SURFACE, mew=1.5)
            ax.annotate(pair.replace("|", " vs ").replace("_s", " s"), (v, i), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=8, color=INK2)
    ax.set_yticks(range(len(kinds)), kinds)
    ax.invert_yaxis()
    ax.set_ylim(len(kinds) - 0.4, -0.7)
    ax.set_xlim(0.5, 0.95)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("linear CKA, layers 18–28, final checkpoints (1 = identical)")
    ax.set_title("Same-reward models differ as much as different-reward models")
    _save(fig, "seed_vs_reward.png")


def reward_vs_stage():
    """Held-out-seed classifier: reward (the question) vs training stage (positive control)."""
    rs = json.load(open("results/probing/final_reward_sig_main/results.json"))
    sc = json.load(open("results/probing/final_stage_ctrl_main/results.json"))
    layers = sorted(int(x) for x in rs["layers"])
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.38
    x = np.arange(len(layers))
    for k, (res, color, label) in enumerate(((sc, GRAY, "training stage (iteration 4 vs 32): control"),
                                             (rs, BLUE, "reward (distance vs semantic): the question"))):
        vals = [res["layers"][str(la)]["full_update"]["mean_state_acc"] * 100 for la in layers]
        bars = ax.bar(x + (k - 0.5) * (w + 0.02), vals, w, color=color, label=label, zorder=3)
        for b_, v in zip(bars, vals):
            ax.annotate(f"{v:.0f}", (b_.get_x() + b_.get_width() / 2, v), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=9, color=INK)
    ax.axhline(50, color=INK2, lw=1, ls="--")
    ax.text(len(layers) - 0.5, 51, "chance", fontsize=9, color=INK2, ha="right")
    ax.set_xticks(x, [f"layer {la}" for la in layers])
    ax.set_ylim(0, 100)
    ax.set_ylabel("held-out-seed accuracy (%)")
    ax.set_title("Can a classifier tell which reward trained a model? No; it can tell the training stage")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=9)
    ax.grid(axis="x", visible=False)
    _save(fig, "reward_vs_stage.png")


def branching_similarity():
    """Branching design: changing only the reward vs changing only the sampling seed."""
    res = json.load(open("results/report/branching.json"))["layers"]["24"]["by_category"]
    main = json.load(open("results/report/main.json"))["layers"]["24"]["by_category"]
    rows = [("only the sampling seed differs", res["sampling"]),
            ("only the reward differs (distance vs semantic)", res["reward"]),
            ("dense vs sparse (same sampling)", res["density+reward"]),
            ("different warm-up family", res["family"]),
            ("main runs: different training seed", main["family"])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
    for ax, m, title in ((axes[0], "cka", "CKA"), (axes[1], "rsa", "RSA (which states look alike)")):
        vals = [r[m]["mean"] for _, r in rows]
        sds = [r[m]["sd"] for _, r in rows]
        colors = [AQUA, BLUE, ORANGE, GRAY, "#c9c8c3"]
        ax.barh(range(len(rows)), vals, xerr=sds, color=colors, zorder=3, error_kw={"ecolor": INK2, "lw": 1})
        for i, (v, sd) in enumerate(zip(vals, sds)):
            ax.annotate(f"{v:.2f}", (v + sd, i), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9,
                        color=INK, fontweight="bold")
        ax.set_title(title, fontsize=11)
        ax.set_xlim(0.5, 1.0)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(rows)), [r for r, _ in rows])
    axes[0].invert_yaxis()
    fig.suptitle("Branching design (layer 24): changing the reward changes the representation no more than re-rolling "
                 "the sampling", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    _save(fig, "branching_similarity.png")


def early_collapse():
    """Training-rollout success over the first iterations: identical configs diverge after one update."""
    runs = (("distance_seed2", BLUE, "-", "distance, seed 2"), ("distance_seed2_rep", BLUE, ":", "distance, seed 2 (identical rerun)"),
            ("semantic_seed2", ORANGE, "-", "semantic, seed 2"), ("semantic_seed2_rep", ORANGE, ":", "semantic, seed 2 (identical rerun)"),
            ("branch_f0_distance_r0", GRAY, "-", "a warm-started branch (from iteration 8)"))
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, color, ls, label in runs:
        ms = [json.loads(line) for line in open(GRPO.format(name))]
        pts = [(m["iteration"], m["advantages"]["success_rate"] * 100) for m in ms if "advantages" in m and m["iteration"] <= 40]
        x, y = zip(*pts)
        ax.plot(x, y, color=color, ls=ls, lw=2, label=label)
    ax.annotate("identical first rollouts", (1, 41), xytext=(3, 92), fontsize=9, color=INK2,
                arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8})
    ax.annotate("after one update the reruns stop\nusing PICKUP: 0% success", (3, 0), xytext=(6, 18), fontsize=9,
                color=INK2, arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8})
    ax.set_xlabel("GRPO iteration")
    ax.set_ylabel("training-rollout success (%)")
    ax.set_ylim(-3, 103)
    ax.set_title("Why seeds matter: a fragile first update (identical configs, different fates)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, handlelength=3)
    _save(fig, "early_collapse.png")


if __name__ == "__main__":
    observation_formats()
    training_curves()
    target_dir_over_training()
    probe_differences()
    cka_by_layer()
    seed_vs_reward()
    reward_vs_stage()
    branching_similarity()
    early_collapse()
