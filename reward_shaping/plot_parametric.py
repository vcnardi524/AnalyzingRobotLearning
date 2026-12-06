"""Render the four views of the certified Phase 4 semantic envelope."""
import argparse
from fractions import Fraction
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


def plot(folder):
    figures = folder / "figures"
    figures.mkdir(exist_ok=True)
    data = json.loads((folder / "room_0_coefficient_certificates.json").read_text())["discounts"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    values, frontier, heatmap, threshold = axes.ravel()
    gammas = []
    grid = next(iter(data.values()))["grid"]
    rows = []
    for gamma, record in data.items():
        number = float(Fraction(gamma))
        gammas.append(number)
        label = f"{number:.2f}"
        segments = record["envelope"]
        color = values.plot([], [], label=label)[0].get_color()
        pairs = []
        for segment in segments:
            a, b = (float(Fraction(segment[k])) for k in ("A", "B"))
            low, high = (float(Fraction(segment[k])) for k in ("low", "high"))
            values.plot([low, high], [a + low*b, a + high*b], color=color)
            pairs.append((b, a))
        frontier.plot(*zip(*pairs), "o-", color=color)
        rows.append([record["queries"][x]["lengths"] for x in grid])
        if len(segments) > 1:
            for segment in segments[:-1]:
                threshold.scatter(number, float(Fraction(segment["high"])), color=color, zorder=3)
        else:
            threshold.scatter(number, 4, facecolors="none", edgecolors=color, zorder=3)
    values.set(xlabel="Semantic coefficient", ylabel="Optimal return", title="Certified value envelope")
    values.legend(title="Discount")
    frontier.set(xlabel="Discounted semantic return B", ylabel="Discounted sparse return A",
                 title="Supported pairs on [0, 4]")
    heatmap.imshow(np.array([[max(x) for x in row] for row in rows]),
                   aspect="auto", cmap="YlGnBu", vmin=7, vmax=14)
    heatmap.set(xticks=range(len(grid)), xticklabels=grid, yticks=range(len(gammas)),
                yticklabels=[f"{g:.2f}" for g in gammas], xlabel="Semantic coefficient",
                ylabel="Discount", title="All optimal lengths on the requested grid")
    for y, row in enumerate(rows):
        for x, lengths in enumerate(row):
            heatmap.text(x, y, "/".join(map(str,lengths)), ha="center", va="center",
                         color="white" if max(lengths) == 14 else "black")
    threshold.set(xlabel="Discount", ylabel="Semantic coefficient",
                  title="Certified breakpoints (open circles: none in [0, 4])", ylim=(0, 4.4))
    fig.savefig(figures / "parametric.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("artifacts/exact_optima"))
    plot(parser.parse_args().folder)
