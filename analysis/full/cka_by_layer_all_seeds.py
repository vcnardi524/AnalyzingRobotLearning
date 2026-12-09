"""CKA by layer over all 5 + 5 independent full-view runs at iteration 32, from the saved all-pairs matrix.
python -m analysis.full.cka_by_layer_all_seeds  ->  results/figures/cka_by_layer_all_seeds.png"""

import json
from itertools import combinations

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SRC = "results/cka_matrix_7b_v2/full/cka_matrix.json"
IT = 32  # the last checkpoint every run reached
NAVY, TEAL, GREY, ORANGE = "#003660", "#047C91", "#768590", "#C77B1E"


def load():
    d = json.load(open(SRC))
    m, C = d["models"], np.array(d["cka"], dtype=float)  # layer x model x model
    base = [i for i, x in enumerate(m) if x["iteration"] == 0]
    run = {r: [i for i, x in enumerate(m) if x["iteration"] == IT and x["reward"] == r] for r in ("distance", "semantic")}
    assert len(base) == 1 and all(len(v) == 5 for v in run.values())
    p = {f"untrained vs {r} (5 runs)": C[:, base[0], run[r]] for r in run}
    same = [q for r in run for q in combinations(run[r], 2)]
    cross = [(a, b) for a in run["distance"] for b in run["semantic"]]
    assert (len(same), len(cross)) == (20, 25)
    p["trained vs trained, same reward (20 pairs)"] = np.array([C[:, a, b] for a, b in same]).T
    p["trained vs trained, different rewards (25 pairs)"] = np.array([C[:, a, b] for a, b in cross]).T
    return p


def main():
    p = load()
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False, "text.color": NAVY, "axes.labelcolor": "#3D4952"})
    f, ax = plt.subplots(figsize=(8.6, 5))
    x = np.arange(1, 29)
    for (k, v), c, ls in zip(p.items(), (NAVY, ORANGE, GREY, TEAL), ("-", "-", "--", "-")):
        mu, sd = v[1:29].mean(1), v[1:29].std(1, ddof=1)
        if "pairs" in k:
            ax.fill_between(x, mu - sd, np.minimum(mu + sd, 1), color=c, alpha=0.18, lw=0)
        ax.plot(x, mu, ls, color=c, lw=2.4, label=k)
    ax.set(xlabel="layer", ylabel="linear CKA (1 = identical)", xlim=(1, 28), ylim=(0.45, 1.01), xticks=[1, 5, 10, 15, 20, 25, 28])
    ax.grid(axis="y", color="#CFD9DD", lw=0.7)
    ax.legend(frameon=False, loc="lower left", fontsize=12)
    ax.set_title("Different-reward models are about as alike as same-reward models", fontsize=13, fontweight="bold", loc="left")
    f.text(0.01, 0.005, "Full view, iteration 32, 5 distance + 5 semantic runs, 2,445 states. Lines: mean. Bands: ±1 SD over pairs.", fontsize=9.5, color="#3D4952")
    f.tight_layout(rect=(0, 0.03, 1, 1))
    f.savefig("results/figures/cka_by_layer_all_seeds.png", dpi=200)
    for k, v in p.items():
        print(f"{k:50s} layers 1-13 {v[1:14].mean():.3f}  18-28 {v[18:29].mean():.3f}  L21 {v[21].mean():.3f}  L24 {v[24].mean():.3f}  L28 {v[28].mean():.3f}")
    return p


if __name__ == "__main__":
    main()
