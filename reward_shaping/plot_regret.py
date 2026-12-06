"""Plot and export exact Phase 5 regret summaries."""
from fractions import Fraction as F
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from .robustness import CONDITIONS

LABELS = ("Sparse","Dist","Dist ×4","Sem","Sem ×4")
GAMMAS = ("1","19/20")
KINDS = ("undiscounted","discounted")


def at(curve,c,kind):
    point = curve["endpoints"].get(str(c))
    if point is None:
        point = next(s for s in curve["segments"] if F(s["low"]) < c < F(s["high"]))
    return tuple(map(F,point[kind]))


def lines(ax,curve,kind,color,label):
    ax.plot([],[],color=color,label=label)
    for s in curve["segments"]:
        y = float(F(s[kind][0]))
        ax.plot([float(F(s["low"])),float(F(s["high"]))],[y,y],color=color)
    for c,p in curve["endpoints"].items():
        lo,hi = map(F,p[kind])
        x = float(F(c))
        if lo != hi:
            ax.plot([x,x],[float(lo),float(hi)],"o-",color=color,markersize=3)


def draw_matrix(ax,values,high,title):
    image = ax.imshow(values,vmin=0,vmax=high,cmap="magma")
    ax.set(xticks=range(5),xticklabels=LABELS,yticks=range(5),yticklabels=LABELS,title=title)
    ax.tick_params(labelsize=7)
    for i,j in np.ndindex(values.shape):
        value = values[i,j]
        ax.text(j,i,f"{value:.2f}",ha="center",va="center",
                color="white" if value < high*0.6 else "black",fontsize=7)
    return image


def main():
    folder = Path("artifacts/exact_regret")
    figures = folder / "figures"
    figures.mkdir(exist_ok=True)
    rooms = [json.loads((folder/f"room_{i}.json").read_text()) for i in range(10)]
    agg = {}
    with PdfPages(figures / "task_regret.pdf") as pdf:
        for gamma in GAMMAS:
            fig,axes = plt.subplots(2,5,figsize=(15,6),layout="constrained",sharex=True)
            for room,ax in zip(rooms,axes.ravel(),strict=True):
                for kind,color in zip(KINDS,("#274d80","#b25535"),strict=True):
                    lines(ax,room["task"][gamma],kind,color,kind)
                ax.set(title=f'Room {room["seed"]}',xlabel="Semantic coefficient",ylabel="Task regret")
            axes[0,0].legend(fontsize=7)
            fig.suptitle(f"Exact task regret · γ = {float(F(gamma)):.2f}")
            pdf.savefig(fig)
            plt.close(fig)
        fig,axes = plt.subplots(1,2,figsize=(10,4),layout="constrained")
        for ax,gamma in zip(axes,GAMMAS,strict=True):
            curves = [r["task"][gamma] for r in rooms]
            endpoints = sorted({F(x) for curve in curves for x in curve["endpoints"]})
            aggregate = {"segments":[],"endpoints":{}}
            def mean_at(c):
                return {k:[str(sum(at(curve,c,k)[i] for curve in curves)/len(curves))
                           for i in (0,1)] for k in KINDS}
            for lo,hi in zip(endpoints,endpoints[1:]):
                aggregate["segments"].append(dict(low=str(lo),high=str(hi),**mean_at((lo+hi)/2)))
            aggregate["endpoints"] = {str(c):mean_at(c) for c in endpoints}
            agg[gamma]=aggregate
            for kind,color in zip(KINDS,("#274d80","#b25535"),strict=True):
                lines(ax,aggregate,kind,color,kind)
            ax.set(title=f"γ = {float(F(gamma)):.2f}",xlabel="Semantic coefficient",ylabel="Mean task regret")
        axes[0].legend()
        pdf.savefig(fig)
        plt.close(fig)
        fig,axes = plt.subplots(2,2,figsize=(11,7),layout="constrained")
        for row,gamma in zip(axes,GAMMAS,strict=True):
            for ax,kind in zip(row,KINDS,strict=True):
                matrix = [[float(F(room["task"][gamma]["conditions"][label][kind][1]))
                           for label,_,_ in CONDITIONS] for room in rooms]
                img=ax.imshow(matrix,cmap="magma",aspect="auto",vmin=0,vmax=0.35)
                ax.set(title=f"γ = {float(F(gamma)):.2f} · {kind}",xticks=range(5),xticklabels=LABELS,
                       yticks=range(10),ylabel="Room seed")
        fig.colorbar(img,ax=axes.ravel(),label="Maximum optimal task regret")
        pdf.savefig(fig)
        plt.close(fig)
    (folder/"aggregate_task.json").write_text(json.dumps(agg,indent=2)+"\n")

    cross_aggregate = {}
    with PdfPages(figures / "cross_reward.pdf") as pdf:
        for gamma in GAMMAS:
            def arrays(room,key,bound=None):
                return np.array([[float(F(v[key] if bound is None else v[key][bound]))
                                  for v in source["destinations"].values()]
                                 for source in room["cross"][gamma].values()])
            data = [arrays(room,"representative_regret") for room in rooms]
            high = max(float(d.max()) for d in data) or 1
            fig,axes = plt.subplots(2,5,figsize=(15,6),layout="constrained")
            for i,(ax,matrix) in enumerate(zip(axes.ravel(),data,strict=True)):
                image=draw_matrix(ax,matrix,high,f"Room {i}")
            fig.colorbar(image,ax=axes.ravel(),label="Raw regret")
            fig.suptitle(f"Representative cross-reward regret · γ = {float(F(gamma)):.2f} · rows source, columns destination")
            pdf.savefig(fig)
            plt.close(fig)
            exact = all(source["exact"] for room in rooms for source in room["cross"][gamma].values())
            means = [np.mean(data,axis=0), np.mean([arrays(r,"regret_range",0) for r in rooms],axis=0),
                     np.mean([arrays(r,"regret_range",1) for r in rooms],axis=0)]
            cross_aggregate[gamma]=dict(exact=exact,representative=means[0].tolist(),
                                       lower=means[1].tolist(),upper=means[2].tolist())
            fig,axes=plt.subplots(1,3,figsize=(11,4),layout="constrained")
            for ax,matrix,title in zip(axes,means,("Representative","Lower endpoint","Upper endpoint"),strict=True):
                image=draw_matrix(ax,matrix,high,title)
            fig.colorbar(image,ax=axes,label="Mean raw regret")
            fig.suptitle(f"Mean cross-reward regret across ten rooms · γ = {float(F(gamma)):.2f}")
            pdf.savefig(fig)
            plt.close(fig)
    (folder/"aggregate_cross.json").write_text(json.dumps(cross_aggregate,indent=2)+"\n")


if __name__ == "__main__":
    main()
