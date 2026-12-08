"""Figures for the paper and slides -> results/figures/paper_*.png  (python -m analysis.full.paper_figures)

Inputs: results/games_<date>/{games,rollouts}.parquet (analysis/full/games.py), the time course, the hint ablation.
"""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = "results/figures"
GAMES = "results/games_20261206"
HINTS = "results/hint_ablation_20261206/hints_full/episodes.jsonl"
TC = "results/representation_timecourse_20261203/analysis/result.json"
GEOMETRY = "results/probe_geometry_7b_fine/main"
MAIN = r"^(distance|semantic)(_seed\d)?$"
BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#b5b5b5", "#191919", "#666666"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9a9a9a",
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 13,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 200,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#ececec", "axes.axisbelow": True})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"paper_{name}.png"))
    plt.close(fig)
    print("wrote", name)


def sets(d):
    r = d[d.set == "rooms250"]
    return {"full0": r[(r.view == "full") & (r.run == "base")], "partial0": r[(r.view == "partial") & (r.run == "base")],
            "full": r[(r.view == "full") & r.run.str.match(MAIN) & (r.iteration == 32)],
            "partial": r[(r.view == "partial") & (r.iteration == 80)]}


def learning(d):
    e = d[(d.set == "eval50") & ~d.run.str.contains("rep|strong|branch|warm")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, view in zip(axes, ("full", "partial")):
        for rw, c, ls in (("distance", BLUE, "-"), ("semantic", ORANGE, "--")):
            m = e[(e.view == view) & (e.reward == rw)].groupby(["iteration", "run"]).success.mean().unstack()
            m = m[m.notna().sum(axis=1) == 5]  # iterations every seed reached
            mu, sd = m.mean(axis=1), m.std(axis=1, ddof=1)
            ax.plot(m.index, mu, ls, color=c, lw=2, label=f"{rw} reward")
            ax.fill_between(m.index, mu - sd, mu + sd, color=c, alpha=0.15, lw=0)
        ax.set(title=f"{view.capitalize()} view", xlabel="training iteration", ylim=(0, 1))
    axes[0].set_ylabel("greedy success (50 held-out rooms)")
    axes[0].legend(loc="lower right")
    save(fig, "learning_curves")


def _bars(ax, x, per_run, color, w=0.36):
    ax.bar(x, np.mean(per_run), w, color=color, lw=0)
    if len(per_run) > 1:
        ax.scatter(x + np.linspace(-w / 4, w / 4, len(per_run)), per_run, s=14, color=INK, zorder=3, lw=0, alpha=0.7)
    ax.text(x, max(per_run) + 0.025, f"{100 * np.mean(per_run):.0f}%", ha="center", color=INK, fontsize=12)


def obstacles(d):
    s = sets(d)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, view in zip(axes, ("full", "partial")):
        for k, (key, name) in enumerate(((view + "0", "untrained"), (view, "after RL\n(10 runs)"))):
            x = s[key][s[key].optimal.notna()]
            b = x[x.blocked]
            o = x[~x.blocked & x.optimal.between(b.optimal.min(), b.optimal.max())]
            _bars(ax, k - 0.2, o.groupby("run").success.mean().values, BLUE)
            _bars(ax, k + 0.2, b.groupby("run").success.mean().values, ORANGE)
        ax.set(title=f"{view.capitalize()} view", xticks=[0, 1], xticklabels=["untrained", "after RL (10 runs)"], ylim=(0, 1.08))
    axes[0].set_ylabel("greedy success")
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE)]
    axes[0].legend(h, [f"direct route open ({o.room.nunique()} rooms, same distances)", f"object blocks the route ({b.room.nunique()} rooms)"],
                   loc="upper left", fontsize=10)
    save(fig, "obstacles")


def obstacles_training():
    t = pd.read_parquet(f"{GAMES}/rollouts.parquet")
    t = t[t.optimal.notna() & ~t.run.str.contains("rep")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    bins = [0, 8, 16, 24, 32, 48, 64, 80]
    for ax, view, x in zip(axes, ("full", "partial"), (t[t.run.str.match(MAIN)], t[t.view == "partial"])):
        x = x.assign(b=pd.cut(x.iteration, bins))
        for blocked, c, ls, lab in ((False, BLUE, "-", "route open"), (True, ORANGE, "--", "route blocked")):
            y = x[(x.blocked == blocked) & x.optimal.between(5, 11)]
            m = y.groupby(["b", "run"], observed=True).success.mean().unstack()
            mid = [i.mid for i in m.index]
            mu, se = m.mean(axis=1), m.std(axis=1, ddof=1) / np.sqrt(m.notna().sum(axis=1))
            ax.plot(mid, mu, ls, marker="o", color=c, lw=2, label=f"{lab} ({y.room.nunique()} rooms)")
            ax.fill_between(mid, mu - se, mu + se, color=c, alpha=0.15, lw=0)
        ax.set(title=f"{view.capitalize()} view", xlabel="training iteration", ylim=(0, 1))
        ax.legend(loc="center right", bbox_to_anchor=(1, 0.66), fontsize=10)
    axes[0].set_ylabel("success in training games (T = 1)")
    save(fig, "obstacles_training")


def same_rooms(d):
    s = sets(d)
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.6))
    for ax, view in zip(axes, ("full", "partial")):
        m = s[view].pivot(index="run", columns="room", values="success").astype(float)
        m = m[m.mean().sort_values(ascending=False, kind="stable").index]
        m = m.loc[sorted(m.index, key=lambda r: ("semantic" in r, r))]
        ax.imshow(m.values, aspect="auto", interpolation="nearest", cmap=matplotlib.colors.ListedColormap([ORANGE, "#dbe9fa"]))
        ax.axhline(4.5, color="white", lw=3)
        ax.set(yticks=[2, 7], yticklabels=["distance\n(5 seeds)", "semantic\n(5 seeds)"], title=f"{view.capitalize()} view")
        ax.grid(False)
        ax.set_xlabel("250 held-out rooms, easiest to hardest" if view == "partial" else "")
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#dbe9fa", ORANGE)]
    axes[0].legend(h, ["solved", "failed"], loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
    save(fig, "same_rooms")


def timecourse():
    r = json.load(open(TC))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for view, c, ls in (("partial", BLUE, "-"), ("full", ORANGE, "--")):
        rows = r[view]["per_iteration"]
        it, g = [x["iteration"] for x in rows], [x["gap24"] for x in rows]
        axes[0].plot(it, g, ls, color=c, lw=2, label=f"{view} view")
        sig = [(i, v) for i, v, x in zip(it, g, rows) if x["p24"] is not None and x["p24"] < 0.05]
        if sig:
            axes[0].scatter(*zip(*sig), s=60, color=c, zorder=3)
    axes[0].axhline(0, color=INK2, lw=1)
    axes[0].set(title="Do runs separate by reward?", xlabel="training iteration", ylabel="CKA gap, layer 24\n(same reward − different reward)")
    axes[0].legend(loc="upper left", title="dots: run-level p < 0.05", title_fontsize=10)
    rows = r["partial"]["per_iteration"]
    for rw, c, ls in (("distance", BLUE, "-"), ("semantic", ORANGE, "--")):
        axes[1].plot([x["iteration"] for x in rows], [x[f"visibility_{rw}"] for x in rows], ls, marker="o", color=c, lw=2, label=f"{rw} reward")
    axes[1].axhline(r["partial"]["base_visibility"], color=INK2, lw=1, ls=":")
    axes[1].text(80, r["partial"]["base_visibility"] - 0.012, "untrained", ha="right", va="top", color=INK2, fontsize=10)
    axes[1].set(title="Partial view: 'target in view?' axis", xlabel="training iteration", ylabel="share of layer-24 variance", ylim=(0, 0.65))
    axes[1].legend(loc="upper left")
    save(fig, "reward_gap")


def hints():
    if not os.path.exists(HINTS):
        print("hints: not finished")
        return
    e = pd.DataFrame([json.loads(x) for x in open(HINTS)])
    names = {"normal": "all hints", "no_front": "no 'in front\nof you' line", "no_offsets": "no relative\npositions", "coords_only": "neither\n(coordinates only)"}
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for k, v in enumerate(names):
        g = e[e.variant == v].groupby("model").success.mean()
        _bars(ax, k - 0.2, [g["base"]], GREY)
        _bars(ax, k + 0.2, g.drop("base").values, BLUE)
    ax.set(xticks=range(4), xticklabels=names.values(), ylabel="greedy success (250 held-out rooms)", ylim=(0, 1.02), xlabel="what the prompt spells out (full view)")
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (GREY, BLUE)]
    ax.legend(h, ["untrained", "after RL (10 runs)"], loc="upper right")
    save(fig, "hints")


def know_vs_do():
    r = json.load(open("results/know_vs_do_20261206/result.json"))
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2))

    def pair(ax, k, u, t, up=0.025):
        ax.bar(k - 0.2, u[0], 0.36, color=GREY, lw=0)
        ax.bar(k + 0.2, t[0], 0.36, color=BLUE, lw=0, yerr=[[t[0] - t[1]], [t[2] - t[0]]], error_kw={"lw": 1.5, "ecolor": INK})
        ax.text(k - 0.2, u[0] + up, f"{u[0]:.2f}", ha="center", color=INK)
        ax.text(k + 0.2, t[2] + up, f"{t[0]:.2f}", ha="center", color=INK)
    u, t = r["blocked"]["full|untrained"], r["blocked"]["full|after RL"]
    pair(axes[0], 0, u["auc_same_distance"]["24"], t["auc_same_distance"]["24"])
    base = r["blocked"]["full|text_baseline_auc"]
    axes[0].axhline(base, color=INK2, lw=1, ls=":")
    axes[0].text(-0.58, base + 0.006, "words\nonly", ha="left", color=INK2, fontsize=10)
    axes[0].set(title="Known: 'the route is blocked'", xticks=[0], xticklabels=["probe on layer 24"], ylabel="AUC (0.5 = chance)", ylim=(0.5, 1), xlim=(-0.6, 0.5))
    pair(axes[1], 0, u["right_open"], t["right_open"])
    pair(axes[1], 1, u["right_blocked"], t["right_blocked"])
    axes[1].set(title="Not used: what the policy does", xticks=[0, 1], xticklabels=["route open", "route blocked,\ndetour needed"], ylabel="right first action", ylim=(0, 1.15), yticks=[0, 0.2, 0.4, 0.6, 0.8, 1])
    h = r["hints"]
    for k, v in enumerate(("normal_full_text", "coordinates_only")):
        pair(axes[2], k, h["target_direction|24|untrained"][v], h["target_direction|24|after RL"][v])
    axes[2].axhline(0.25, color=INK2, lw=1, ls=":")
    axes[2].text(1.48, 0.262, "chance", ha="left", color=INK2, fontsize=10)
    axes[2].set(title="Not computed: target direction", xticks=[0, 1], xticklabels=["prompt with\nhints", "coordinates\nonly"], ylabel="probe accuracy (layer 24)", ylim=(0, 1), xlim=(-0.5, 1.85))
    axes[1].legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (GREY, BLUE)], ["untrained", "after RL (10 runs)"], loc="upper right")
    save(fig, "know_vs_do")


def probe_rotation(layer="24"):
    """Base-model probes vs refitted probes on the trained full-view models (analysis/full/geometry_tests.py)."""
    t = json.load(open(f"{GEOMETRY}/tests.json"))["layers"][layer]["transfer"]
    names = {"facing": "Which way the agent faces", "target_dir": "Direction of the target",
             "n_targets": "Number of targets", "opt_action": "Best next action"}
    fig, axes = plt.subplots(1, 4, figsize=(14, 4), sharey=True)
    for ax, (c, name) in zip(axes, names.items()):
        d = pd.DataFrame(t[c])
        base = d[d.it == 0].iloc[0]
        for key, col, ls, lab in (("own_probe", "#0f8a6d", "-", "probe refitted on the trained model"),
                                  ("base_probe", "#a13fb5", "--", "untrained model's probe, unchanged")):
            g = d[d.it > 0].groupby("it")[key]
            x = [0, *g.mean().index]
            mu, sd = np.array([base[key], *g.mean()]), np.array([0, *g.std(ddof=1)])
            ax.plot(x, mu, ls, color=col, lw=2, label=lab)
            ax.fill_between(x, mu - sd, mu + sd, color=col, alpha=0.15, lw=0)
            ax.text(33, mu[-1], f"{100 * mu[-1]:.0f}%", va="center", color=INK, fontsize=11)
        ax.axhline(base.baseline, color=INK2, lw=1, ls=":", label="always guessing the commoner class")
        ax.set(title=name, xlabel="training iteration", ylim=(0.4, 1.03), xlim=(0, 38), xticks=[0, 8, 16, 24, 32])
    axes[0].set_ylabel("accuracy on held-out rooms")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(os.path.join(OUT, "paper_probe_rotation.png"))
    plt.close(fig)
    print("wrote probe_rotation")


def example_room(d, room=1065):
    import analysis.full.state as S

    from minigrid.core.constants import DIR_TO_VEC
    s = sets(d)["full"]
    env = S.new_env()
    env.reset(room)
    lab = S.compute_labels(env)
    img = env.u.grid.render(64, env.u.agent_pos, env.u.agent_dir)
    tx, ty = lab["selected_target"]
    _, path = S.bfs(env, {(tx, ty)})
    fig, ax = plt.subplots(figsize=(5, 5.6))
    ax.imshow(img)
    xy = np.array([(64 * p[0] + 32, 64 * p[1] + 32) for p in path])
    ax.plot(xy[:, 0], xy[:, 1], color="white", lw=3, ls="--", label="shortest solution")
    ax.add_patch(plt.Circle((64 * tx + 32, 64 * ty + 32), 30, fill=False, color="white", lw=2.5))
    n = int(s[s.room == room].success.sum())
    ax.set_title(f"\"{env.u.mission}\"\n{lab['ready_distance'] + 1} actions needed, {n} of 10 trained models solve it", fontsize=11)
    ax.axis("off")
    ax.text(0.5, -0.04, "dashed: shortest walk to the circled target", transform=ax.transAxes, ha="center", color=INK2, fontsize=10)
    save(fig, "example_blocked_room")


def main():
    d = pd.read_parquet(f"{GAMES}/games.parquet")
    learning(d)
    obstacles(d)
    obstacles_training()
    same_rooms(d)
    timecourse()
    hints()
    know_vs_do()
    probe_rotation()
    example_room(d)


if __name__ == "__main__":
    main()
