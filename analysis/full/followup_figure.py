"""results/figures/paper_reward_signal.png from the saved follow-up results. python -m analysis.full.followup_figure"""

import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

D, S, N = "#2a78d6", "#eb6834", "#8a8984"


def main():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    f, ax = plt.subplots(1, 3, figsize=(13.5, 3.9))
    G = pd.read_parquet("results/reward_signal_20261207/groups.parquet")
    G = G[G.pair == "distance vs semantic"]
    T = G.groupby(["view", "outcome", "run"])[["aa", "bb", "ab"]].sum()
    T["cos"] = T.ab / np.sqrt(T.aa * T.bb)
    kinds = ["all won", "mixed", "all lost"]
    for j, (v, c) in enumerate((("full", "#3d3c39"), ("partial", N))):
        for i, k in enumerate(kinds):
            y = T.loc[(v, k)].cos.dropna().values
            x = i + (j - 0.5) * 0.36
            ax[0].bar(x, y.mean(), 0.32, color=c, label=f"{v} view" if i == 0 else None)
            ax[0].scatter(np.full(len(y), x), y, s=7, color="white", edgecolor="black", lw=0.4, zorder=3)
            ax[0].text(x, 1.04, f"{y.mean():.2f}", ha="center", fontsize=9)
    ax[0].set_xticks(range(3), ["all 8 games won", "some won", "all 8 lost"])
    ax[0].axhline(0, color="black", lw=0.7)
    ax[0].set_ylim(-0.45, 1.15)
    ax[0].set_ylabel("cosine of the two training signals")
    ax[0].legend(frameon=False, loc="lower left", fontsize=9)
    ax[0].set_title("Same games, scored by both rewards:\nthey disagree mainly when every attempt fails", fontsize=10.5)

    C = pd.read_parquet("results/reward_conflict_20261207/games.parquet")
    C = C[C.conflict & ~C.run.str.contains("branch|warm|base")]
    for i, (v, it) in enumerate((("full", 32), ("partial", 80))):
        for k, m in enumerate(("opt_sparse", "opt_semantic")):
            for j, (r, c) in enumerate((("distance", D), ("semantic", S))):
                y = 100 * C[(C.view == v) & (C.iteration == it) & (C.reward == r)].groupby("run")[m].mean().values
                x = 2 * i + k + (j - 0.5) * 0.36
                ax[1].bar(x, y.mean(), 0.32, color=c, label=f"trained with {r}" if i + k == 0 else None)
                ax[1].scatter(np.full(len(y), x), y, s=7, color="white", edgecolor="black", lw=0.4, zorder=3)
                ax[1].text(x, y.max() + 2, f"{y.mean():.0f}" if y.mean() >= 1 or y.mean() == 0 else f"{y.mean():.1f}", ha="center", fontsize=9)
    ax[1].set_xticks(range(4), ["shortest\nroute", "semantic\noptimum"] * 2)
    ax[1].text(0.5, 90, "full view", ha="center", color="#52514e")
    ax[1].text(2.5, 90, "partial view", ha="center", color="#52514e")
    ax[1].set_ylim(0, 122)
    ax[1].set_yticks(range(0, 101, 20))
    ax[1].set_ylabel("% of games (144 conflict rooms)")
    ax[1].legend(frameon=False, fontsize=9, loc="upper center", ncol=2)
    ax[1].set_title("Rooms where the rewards want different routes:\nalmost nobody plays the semantic optimum", fontsize=10.5)

    g = json.load(open("results/residual_geometry_20261207/result.json"))["partial"]["gaps"]
    names = ["raw states", "visibility removed", "all task variables removed"]
    for j, (k, c) in enumerate(zip(names, ("#3d3c39", "#1baf7a", "#a5d9c4"))):
        for i, lay in enumerate(("13", "19", "24", "28")):
            q = g[k].get(lay) or g[k][int(lay)]
            ax[2].bar(i + (j - 1) * 0.26, q["gap"], 0.23, color=c, label=k if i == 0 else None)
    ax[2].set_xticks(range(4), ["layer 13", "layer 19", "layer 24", "layer 28"])
    ax[2].axhline(0, color="black", lw=0.7)
    ax[2].set_ylabel("reward gap (same minus cross CKA)")
    ax[2].set_ylim(-0.015, 0.115)
    ax[2].legend(frameon=False, fontsize=9, loc="upper left")
    ax[2].set_title("Partial view: the reward gap is\n\"target in view?\" and little else", fontsize=10.5)
    f.tight_layout()
    f.savefig("results/figures/paper_reward_signal.png", dpi=170)


if __name__ == "__main__":
    main()
