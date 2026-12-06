"""Plot room frontiers, aggregate regimes, and the seed-0 discount boundary."""
import csv
from fractions import Fraction as F
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from .discount_boundary import pair


def plot(folder):
    figures = folder / "figures"
    figures.mkdir(exist_ok=True)
    rooms = [json.loads((folder/f"room_{seed}.json").read_text()) for seed in range(10)]
    boundary = json.loads((folder/"room_0_discount_boundary.json").read_text())
    fig,axes = plt.subplots(2,5,figsize=(16,7),layout="constrained")
    for room,ax in zip(rooms,axes.ravel(),strict=True):
        for gamma,record in room["envelopes"].items():
            if not record["exact"]:
                continue
            points = [(float(F(s["B"])),float(F(s["A"]))) for s in record["segments"]]
            ax.plot(*zip(*points),"o-",label=f"γ = {float(F(gamma)):.2f}")
        ax.set(title=f'{room["seed"]} · {room["mission"]}',xlabel="Discounted semantic B",
               ylabel="Discounted sparse A")
        ax.legend(fontsize="small")
    fig.savefig(figures / "room_frontiers.pdf")
    plt.close(fig)

    fig,axes = plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for ax,gamma in zip(axes,("1","19/20"),strict=True):
        for room in rooms:
            y = room["seed"]
            segments = room["envelopes"][gamma].get("segments",[])
            for segment in segments:
                x0,x1 = (float(F(segment[k])) for k in ("low","high"))
                change = segment["relation_to_sparse"] != "equal"
                color = "#a84925" if change else "#227b85"
                ax.plot([x0,x1],[y,y],color=color,lw=5,solid_capstyle="butt")
                ax.text((x0+x1)/2,y+0.17,"/".join(map(str,segment["interior"]["lengths"])),
                        color=color,fontsize=8,ha="center")
                if 0 < x1 < 4:
                    ax.scatter(x1,y,color="black",s=13,zorder=4)
        ax.set(xlim=(0,4),ylim=(-0.5,9.65),yticks=range(10),xlabel="Semantic coefficient",
               ylabel="Room seed",title=f"γ = {float(F(gamma)):.2f}")
    fig.suptitle("Optimal lengths by room. Teal preserves sparse optima; orange changes them.")
    fig.savefig(figures / "aggregate_regimes.pdf")
    plt.close(fig)

    fig,ax = plt.subplots(figsize=(8,4.8),layout="constrained")
    xs = np.linspace(0.975,1,300)
    ys = [float(a/b) if b>0 else np.nan for a,b in map(pair,xs)]
    ax.plot(xs,ys,label="Pairwise 7↔14 candidate",color="#364f88")
    gamma_x, gamma_y = [0.99,1], [2.3717257084790484,9/7]
    empty = []
    for gamma,query in boundary["queries"].items():
        segments = query["envelope"]
        if len(segments)==1:
            empty.append(float(gamma))
        else:
            gamma_x.extend([float(gamma)]*(len(segments)-1))
            gamma_y.extend(float(F(s["high"])) for s in segments[:-1])
    ax.scatter(gamma_x,gamma_y,color="#a84925",zorder=4,label="Certified global breakpoint")
    ax.scatter(empty,[4]*len(empty),facecolors="white",edgecolors="#a84925",zorder=4,
               label="No breakpoint on [0, 4]")
    ax.axhline(4,color="0.5",ls=":")
    ax.axvline(boundary["decimal"],color="0.5",ls=":")
    ax.set(xlabel="Discount γ",ylabel="Semantic coefficient c",ylim=(1,6),title="Seed 0 · discount boundary")
    ax.legend()
    fig.savefig(figures / "discount_boundary.pdf")
    plt.close(fig)

    with (folder/"conditions.csv").open("w",newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("seed","gamma","condition","exact","value","optimal_lengths",
                         "optimal_initial_actions","success_outcomes","relation_to_sparse",
                         "witness_sparse","witness_shaping","witness_discounted_sparse",
                         "witness_discounted_shaping","seconds"))
        for room in rooms:
            for key,record in room["conditions"].items():
                gamma,condition = key.split(":")
                witness = record.get("slope_extreme_witnesses",[{}])[0]
                writer.writerow((room["seed"],gamma,condition,record["exact"],record.get("value"),
                                 record.get("lengths"),record.get("initial_actions"),record.get("outcomes"),
                                 record.get("relation_to_sparse"),witness.get("sparse_undiscounted"),
                                 witness.get("undiscounted_shaping"),witness.get("A"),
                                 witness.get("discounted_shaping"),record["seconds"]))


if __name__ == "__main__":
    plot(Path("artifacts/exact_optima"))
