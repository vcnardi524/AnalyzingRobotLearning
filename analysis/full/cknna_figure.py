"""CKNNA (Huh et al. 2024): how alike are two models among states that are close together in both? Same-reward vs different-reward pairs of runs.
python -m analysis.full.cknna_figure  ->  results/figures/cknna_same_vs_cross.png   (reads the saved pairwise.csv of both views)"""

from itertools import combinations

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analysis.full.games import FULL, P5  # noqa: E402
from analysis.full.reward_axis import models_for, perm_gap  # noqa: E402

TEAL, GREY, NAVY = "#047C91", "#768590", "#003660"


def main():
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False, "axes.labelcolor": "#3D4952"})
    f, axes = plt.subplots(1, 2, figsize=(10.4, 4.9), sharey=True)
    rng = np.random.default_rng(0)
    for ax, (view, root, it) in zip(axes, (("full", FULL, 32), ("partial", P5, 80))):
        D = pd.read_csv(root + "/analysis_cknna/pairwise.csv")
        models = models_for(view)[0]
        for i, lay in enumerate((19, 24, 28)):
            x = D[(D.layer == lay) & D.a.isin(models) & D.b.isin(models)]
            V = {frozenset((r.a, r.b)): r.cknna_k10 for r in x.itertuples()}
            assert len(V) == 45
            g = perm_gap(models, lambda a, b: V[frozenset((a, b))])  # noqa: B023
            rew = lambda m: "distance" in m  # noqa: E731
            for j, (same, c) in enumerate(((True, GREY), (False, TEAL))):
                y = [V[frozenset(p)] for p in combinations(models, 2) if (rew(p[0]) == rew(p[1])) == same]
                assert len(y) == (20 if same else 25)
                xx = i + (j - 0.5) * 0.36
                ax.scatter(xx + rng.uniform(-0.1, 0.1, len(y)), y, s=20, color=c, alpha=0.45, lw=0)
                ax.plot([xx - 0.14, xx + 0.14], [np.mean(y)] * 2, color=c, lw=4, solid_capstyle="butt",
                        label=("same reward" if same else "different rewards") if i == 0 else None)
            print(f"{view:8s} layer {lay}: same {g['same']:.3f} different {g['cross']:.3f} gap {g['gap']:+.3f} p {g['p']:.3f}")
            ax.text(i, 1.012, f"p = {g['p']:.2f}" if g["p"] >= 0.1 else f"p = {g['p']:.3f}", ha="center", fontsize=12, color=NAVY)
        ax.set_xticks(range(3), ["layer 19", "layer 24", "layer 28"])
        ax.set_title(f"{view.capitalize()} view (iteration {it})", loc="left", fontweight="bold", color=NAVY, fontsize=14, pad=14)
        ax.grid(axis="y", color="#CFD9DD", lw=0.7)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("CKNNA, k = 10 (higher = more alike)")
    lo = min(c.get_offsets()[:, 1].min() for a in axes for c in a.collections)
    axes[0].set_ylim(np.floor(lo * 20) / 20, 1.03)
    axes[1].legend(frameon=False, loc="lower left", fontsize=12, bbox_to_anchor=(0, 0.02))
    f.text(0.01, 0.005, "Dots: pairs of runs (20 same-reward, 25 different-reward), 480 test states. Lines: means. p: one-sided run-level permutation, not corrected.", fontsize=10, color="#3D4952")
    f.tight_layout(rect=(0, 0.035, 1, 1))
    f.savefig("results/figures/cknna_same_vs_cross.png", dpi=200)


if __name__ == "__main__":
    main()
