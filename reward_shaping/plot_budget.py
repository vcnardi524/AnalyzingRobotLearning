"""Visualize budget-pilot checkpoints and variation across fixed rooms."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

LABELS = {"SPARSE":"Sparse","DISTANCE":"Standard distance","SEMANTIC_STRONG":"Strong semantic"}


def main():
    folder = Path("artifacts/phase5_budget")
    with (folder/"checkpoints.csv").open() as source:
        rows = list(csv.DictReader(source))
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in rows:
        key = row["condition"],float(row["gamma"])
        grouped[key][int(row["interactions"])][int(row["room"])].append(row)
    fig,axes = plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for ax,(metric,title) in zip(axes, (("success","Greedy success"),("task_regret","Original task regret"),
                                       ("q_states","Q-table states")),strict=True):
        for (setting,gamma),checkpoints in grouped.items():
            x = sorted(checkpoints)
            room_means = [[mean(float(row[metric]) for row in rows) for rows in checkpoints[t].values()]
                          for t in x]
            line, = ax.plot(range(len(x)),[mean(y) for y in room_means],"o-",
                            label=f"{LABELS[setting]}, γ={gamma:g}")
            ax.fill_between(range(len(x)),[min(y) for y in room_means],[max(y) for y in room_means],
                            alpha=0.10,color=line.get_color())
        ax.set(xticks=range(4),xticklabels=("0","50k","200k","1M"),xlabel="Training interactions",title=title)
    axes[0].legend(fontsize=8)
    fig.suptitle("Budget pilot · curves average room means, shading spans the five rooms")
    fig.savefig(folder/"budget_curves.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
