"""Aggregate Phase 6 by independent training replicate and fixed room."""
import csv
from collections import Counter, defaultdict
from fractions import Fraction as F
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from .full_learning import DISCOUNTS, OUTPUT, SETTINGS, TOL

NAMES = dict(sparse="Sparse",distance="Distance",distance_strong="Strong distance",
             semantic="Semantic",semantic_strong="Strong semantic")
METRICS = ("success","sparse_reward","discounted_return","episode_return","length","successful_length",
           "full_matches","partial_matches","additional_full","additional_partial","wrong_pickups",
           "wrong_drops","reward_optimal","shaped_gap","task_regret","q_states","training_seconds",
           "completed_episodes","incomplete_episode_actions","cumulative_train_regret","average_train_regret",
           "cumulative_original_regret","average_original_regret")


def load_runs(folder, spec, directory="runs"):
    paths = [folder/directory/f'{spec["key"]}_s{seed}.json' for seed in range(10)]
    return [json.loads(p.read_text()) for p in paths if p.exists()]


def write_csv(path, rows):
    with path.open("w",newline="") as file:
        writer = csv.DictWriter(file,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stat(values):
    clean = [v for v in values if v is not None]
    return dict(mean=mean(clean) if clean else None,
                seed_sd=stdev(clean) if len(clean)>1 else None,n=len(clean))


def group_stats(rows):
    return {metric:stat([row[metric] for row in rows]) for metric in METRICS}


def strict_read(folder):
    manifest = json.loads((folder/"manifest.json").read_text())
    specs = {s["key"]:s for s in manifest["primary"]+manifest["extras"]}
    runs = {key:load_runs(folder,spec) for key,spec in specs.items()}
    for key,spec in specs.items():
        assert [r["seed"] for r in runs[key]] == list(range(10)), key
        assert all(r["spec"] == spec for r in runs[key]), key
        for run in runs[key]:
            assert [p["interactions"] for p in run["checkpoints"]] == manifest["checkpoints"]
            assert all(len(p["trials"]) == manifest["eval_trials"] for p in run["checkpoints"])
            assert all(p["shaped_gap"] >= -TOL for p in run["checkpoints"])
            previous = None
            for p in run["checkpoints"]:
                complete = p["interactions"] - p["incomplete_episode_actions"]
                assert p["completed_episodes"] <= complete <= 49*p["completed_episodes"]
                if previous is not None:
                    assert p["cumulative_train_regret"] >= previous["cumulative_train_regret"]-TOL
                    assert p["cumulative_original_regret"] >= previous["cumulative_original_regret"]-TOL
                assert all(t["length"]==len(t["trajectory_action_ids"]) for t in p["trials"])
                previous = p
    return manifest,runs


def summarize(folder):
    manifest,runs = strict_read(folder)
    room_rows, finals, primary_groups, transition_rows, checkpoint_export = [],[],defaultdict(list),[],[]
    transitions = []
    for spec in manifest["primary"]+manifest["extras"]:
        for run in runs[spec["key"]]:
            for checkpoint in run["checkpoints"]:
                checkpoint_export.append(dict(key=spec["key"],room=spec["room"],gamma=spec["gamma"],
                    reward=spec["label"],coefficient=spec["c"],learning_seed=run["seed"],
                    **{k:v for k,v in checkpoint.items() if k not in ("trials","learning_deviation")},
                    learning_deviation_low=checkpoint["learning_deviation"][0],
                    learning_deviation_high=checkpoint["learning_deviation"][1]))
    write_csv(folder/"checkpoints.csv",checkpoint_export)
    for spec in manifest["primary"]:
        entries = runs[spec["key"]]
        for index,interaction in enumerate(manifest["checkpoints"]):
            points = [run["checkpoints"][index] for run in entries]
            metrics = group_stats(points)
            row = dict(room=spec["room"],gamma=spec["gamma"],reward=spec["label"],interactions=interaction,
                       **{f"{k}_{sub}":value for k,m in metrics.items() for sub,value in m.items()})
            room_rows.append(row)
            primary_groups[spec["gamma"],spec["label"],interaction].append((spec,points,metrics))
        last = [run["checkpoints"][-1] for run in entries]
        induced = [float(F(x)) for x in spec["task_range"]]
        finals.append(dict(room=spec["room"],gamma=spec["gamma"],reward=spec["label"],
            induced=induced,total=mean(p["task_regret"] for p in last),
            deviation=[mean(p["learning_deviation"][i] for p in last) for i in (0,1)],
            outperform_any=sum(p["learning_deviation"][0]<-TOL for p in last),
            outperform_all=sum(p["learning_deviation"][1]<-TOL for p in last),
            task_regret_runs=[p["task_regret"] for p in last]))
    write_csv(folder/"room_learning.csv",room_rows)

    aggregate = []
    for (gamma,label,interactions),groups in primary_groups.items():
        row = dict(gamma=gamma,reward=label,interactions=interactions)
        for metric in METRICS:
            values = [m[metric]["mean"] for _,_,m in groups if m[metric]["mean"] is not None]
            within = [m[metric]["seed_sd"] for _,_,m in groups if m[metric]["seed_sd"] is not None]
            row[f"{metric}_mean"] = mean(values) if values else None
            row[f"{metric}_room_sd"] = stdev(values) if len(values)>1 else None
            row[f"{metric}_mean_seed_sd"] = mean(within) if within else None
            # Fixed-room mean, independent random-seed indices and matched seed labels.
            by_seed = [[points[s][metric] for _,points,_ in groups if points[s][metric] is not None]
                       for s in range(10)]
            seed_means = [mean(v) for v in by_seed if v]
            row[f"{metric}_seed_mean_sd"] = stdev(seed_means) if len(seed_means)>1 else None
        aggregate.append(row)
    write_csv(folder/"aggregate_learning.csv",aggregate)

    matched = []
    for gamma in DISCOUNTS:
        for label in SETTINGS[1:]:
            for idx,n in enumerate(manifest["checkpoints"]):
                baseline = primary_groups[gamma,"sparse",n]
                other = primary_groups[gamma,label,n]
                for metric in ("success","task_regret","average_original_regret"):
                    deltas = []
                    seed_means = defaultdict(list)
                    for (a,xs,_),(b,ys,_) in zip(baseline,other,strict=True):
                        assert a["room"]==b["room"]
                        values = [y[metric]-x[metric] for x,y in zip(xs,ys,strict=True)
                                  if x[metric] is not None and y[metric] is not None]
                        for seed,(x,y) in enumerate(zip(xs,ys,strict=True)):
                            if x[metric] is not None and y[metric] is not None:
                                seed_means[seed].append(y[metric]-x[metric])
                        if values:
                            deltas.append(mean(values))
                    if deltas:
                        matched.append(dict(gamma=gamma,reward=label,interactions=n,metric=metric,
                            mean=mean(deltas),room_sd=stdev(deltas),
                            matched_seed_mean_sd=stdev([mean(v) for v in seed_means.values()])))
    write_csv(folder/"matched_vs_sparse.csv",matched)

    coefficient_points = {}
    for spec in manifest["transitions"]:
        points = [r["checkpoints"][-1] for r in runs[spec["key"]]]
        coefficient_points[spec["room"],spec["gamma"],F(spec["c"])] = points
        hist = Counter(t["length"] for point in points for t in point["trials"] if t["success"])
        all_lengths = Counter(t["length"] for point in points for t in point["trials"])
        matches = [sum(t["length"] in spec["lengths"] for t in point["trials"])/len(point["trials"])
                   for point in points]
        transitions.append(dict(**spec,metrics=group_stats(points),success_lengths=dict(hist),trajectory_lengths=dict(all_lengths),
                                optimal_length_rate=stat(matches)))
        transition_rows.append(dict(room=spec["room"],gamma=spec["gamma"],coefficient=spec["c"],
            exact_optimal_lengths="/".join(map(str,spec["lengths"])),exact_value=spec["value"],
            optimal_length_rate=mean(matches),**{f"{k}_{sub}":value for k,m in group_stats(points).items()
                                                for sub,value in m.items()}))
    write_csv(folder/"coefficient_learning.csv",transition_rows)
    paired = []
    for room,gamma in sorted({(room,gamma) for room,gamma,_ in coefficient_points}):
        cert = json.loads((Path("artifacts/exact_optima")/f"room_{room}.json").read_text())
        for segment in cert["envelopes"][gamma]["segments"][:-1]:
            breakpoint = F(segment["high"])
            low,high = breakpoint*F(9,10),breakpoint*F(11,10)
            x,y = coefficient_points[room,gamma,low],coefficient_points[room,gamma,high]
            for metric in ("success","successful_length","additional_full","additional_partial",
                           "reward_optimal","task_regret","shaped_gap"):
                values = [b[metric]-a[metric] for a,b in zip(x,y,strict=True)
                          if a[metric] is not None and b[metric] is not None]
                paired.append(dict(room=room,gamma=gamma,breakpoint=str(breakpoint),low=str(low),high=str(high),
                                   metric=metric,**stat(values)))
    write_csv(folder/"paired_coefficient_differences.csv",paired)
    diagnostics = []
    selection = json.loads((folder/"diagnostic_selection.json").read_text())
    for spec in selection["specs"]:
        extensions = load_runs(folder,spec,"diagnostic")
        assert [run["seed"] for run in extensions]==selection["seeds"]
        for current in extensions:
            first = runs[spec["key"]][current["seed"]]["checkpoints"][-1]
            diagnostics.append(dict(room=spec["room"],gamma=spec["gamma"],seed=current["seed"],
                checkpoints=[{k:p[k] for k in ("interactions","shaped_gap","success","reward_optimal",
                    "successful_length","additional_full","additional_partial","task_regret","worker_peak_mib")}
                    for p in [first]+current["checkpoints"]]))
    summary = dict(finals=finals,transitions=transitions,diagnostics=diagnostics,
                   primary_runs=sum(len(runs[s["key"]]) for s in manifest["primary"]),
                   coefficient_extra_runs=sum(len(runs[s["key"]]) for s in manifest["extras"]),
                   worker_peak_mib=max(p["worker_peak_mib"] for r in runs.values() for run in r for p in run["checkpoints"]),
                   raw_eval_trials=sum(len(p["trials"]) for r in runs.values() for run in r for p in run["checkpoints"]))
    (folder/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    return manifest,aggregate,summary


def save(fig,folder,name):
    figures = folder / "figures"
    figures.mkdir(exist_ok=True)
    fig.savefig(figures / f"{name}.pdf")
    plt.close(fig)


def figures(folder,manifest,aggregate,summary):
    ticks = manifest["checkpoints"]
    labels = ["0","10k","25k","50k","100k","200k","500k","1M"]
    for metrics,name in [
        ((("success","Greedy success"),("task_regret","Greedy original-task regret"),
         ("q_states","Q-table states")),"learning"),
        ((("cumulative_original_regret","Cumulative original-task regret"),
          ("average_original_regret","Original regret per completed episode"),
          ("completed_episodes","Completed exploratory episodes")),"training_regret"),
    ]:
        fig,axes = plt.subplots(2,3,figsize=(13,6),layout="constrained")
        for row,gamma in zip(axes,DISCOUNTS,strict=True):
            for ax,(metric,title) in zip(row,metrics,strict=True):
                for condition in SETTINGS:
                    data = sorted((d for d in aggregate if d["gamma"]==gamma and d["reward"]==condition),
                                  key=lambda d:d["interactions"])
                    y = np.array([d[f"{metric}_mean"] if d[f"{metric}_mean"] is not None else np.nan
                                  for d in data])
                    spread = np.array([d[f"{metric}_seed_mean_sd"] or 0 for d in data])
                    x = np.arange(len(ticks))
                    line, = ax.plot(x,y,marker=".",label=NAMES[condition])
                    ax.fill_between(x,y-spread,y+spread,color=line.get_color(),alpha=.10)
                ax.set(title=f"{title} · γ={float(F(gamma)):g}",xticks=range(len(ticks)),
                       xticklabels=labels,xlabel="Training interactions")
        axes[0,0].legend(fontsize=7)
        save(fig,folder,name)

    fig,axes = plt.subplots(2,2,figsize=(12,6),layout="constrained",sharex=True)
    for row,gamma in zip(axes,DISCOUNTS,strict=True):
        for ax,condition in zip(row,("semantic","semantic_strong"),strict=True):
            d = [v for v in summary["finals"] if v["gamma"]==gamma and v["reward"]==condition]
            xs = [v["room"] for v in d]
            for field,name,color,shift in (("induced","Reward-induced","#bd6a22",-0.18),
                                           ("deviation","Learning-induced","#39788e",0.18)):
                center = [mean(v[field]) for v in d]
                error = [(v[field][1]-v[field][0])/2 for v in d]
                ax.bar(np.array(xs)+shift,center,width=.34,color=color,label=name,yerr=error)
            ax.plot(xs,[v["total"] for v in d],"ko",label="Sum")
            ax.axhline(0,color="0.5",lw=.6)
            ax.set(title=f"{NAMES[condition]} · γ={float(F(gamma)):g}",ylabel="Original-task regret",
                   xlabel="Room seed",xticks=xs)
    axes[0,0].legend(fontsize=8)
    save(fig,folder,"decomposition")

    fig,axes = plt.subplots(2,5,figsize=(15,5.8),layout="constrained")
    for row,gamma in zip(axes,DISCOUNTS,strict=True):
        for ax,condition in zip(row,SETTINGS,strict=True):
            data = sorted((d for d in aggregate if d["gamma"]==gamma and d["reward"]==condition),
                          key=lambda d:d["interactions"])
            x = np.arange(len(ticks))
            y = np.array([d["shaped_gap_mean"] for d in data])
            spread = np.array([d["shaped_gap_seed_mean_sd"] or 0 for d in data])
            ax.plot(x,y,marker=".",color="#345d77")
            ax.fill_between(x,y-spread,y+spread,color="#345d77",alpha=.13)
            ax.set(title=f"{NAMES[condition]} · γ={float(F(gamma)):g}",
                   xticks=range(len(ticks)),xticklabels=labels,xlabel="Training interactions",
                   ylabel="Own-objective gap")
            ax.tick_params(axis="x",labelsize=7)
    save(fig,folder,"objective_gaps")

    if summary["diagnostics"]:
        fig,ax = plt.subplots(figsize=(7,4.5),layout="constrained")
        colors = {}
        for entry in summary["diagnostics"]:
            room = entry["room"]
            x = [p["interactions"]/1e6 for p in entry["checkpoints"]]
            y = [p["shaped_gap"] for p in entry["checkpoints"]]
            if room not in colors:
                line, = ax.plot(x,y,marker=".",alpha=.65,label=f"Room {room}")
                colors[room] = line.get_color()
            else:
                ax.plot(x,y,marker=".",color=colors[room],alpha=.65)
        ax.set(xlabel="Training interactions (millions)",ylabel="Own-objective gap",
               title="Strong semantic, γ=1 · paired diagnostic continuations",xticks=[1,2,3,5])
        ax.legend()
        save(fig,folder,"diagnostic")

    groups = defaultdict(list)
    for record in summary["transitions"]:
        groups[record["room"],record["gamma"]].append(record)
    fig,axes = plt.subplots(len(groups),3,figsize=(13,2.1*len(groups)),layout="constrained")
    for row,((room,gamma),records) in zip(axes,groups.items(),strict=True):
        x = [float(F(r["c"])) for r in records]
        certificate = json.loads((Path("artifacts/exact_optima")/f"room_{room}.json").read_text())
        segments = certificate["envelopes"][gamma]["segments"]
        for ax,metric,title in zip(row,("successful_length","additional_full","additional_partial"),
                                  ("Successful length","Additional full-match probability",
                                   "Additional partial-match probability"),strict=True):
            for j,s in enumerate(segments):
                a,b = float(F(s["low"])),float(F(s["high"]))
                ax.axvspan(a,b,color=("#deebf1","#f6e6cd","#e0edde")[j%3],alpha=.8)
                if metric=="successful_length":
                    for length in s["interior"]["lengths"]:
                        ax.hlines(length,a,b,ls="--",lw=1,color="#5c626a")
            y = [r["metrics"][metric]["mean"] for r in records]
            sd = [r["metrics"][metric]["seed_sd"] or 0 for r in records]
            ax.errorbar(x,y,yerr=sd,marker=".",lw=1,capsize=2,color="#264566")
            ax.set(xlim=(-.05,4.05),title=f"Room {room}, γ={float(F(gamma)):g} · {title}",
                   xlabel="Semantic coefficient")
            if metric != "successful_length":
                ax.set_ylim(-.08,1.12)
    save(fig,folder,"behavioral_transitions")

    fig,axes = plt.subplots(len(groups),2,figsize=(10,2.1*len(groups)),layout="constrained")
    for row,((room,gamma),records) in zip(axes,groups.items(),strict=True):
        for ax,metric,title in zip(row,("reward_optimal","task_regret"),("Reward-optimal probability",
                "Original-task regret"),strict=True):
            cert = json.loads((Path("artifacts/exact_optima")/f"room_{room}.json").read_text())
            for s in cert["envelopes"][gamma]["segments"][:-1]:
                ax.axvline(float(F(s["high"])),ls="--",lw=.8,color="#a16a32")
            ax.errorbar([float(F(r["c"])) for r in records],
                        [r["metrics"][metric]["mean"] for r in records],
                        yerr=[r["metrics"][metric]["seed_sd"] or 0 for r in records],
                        marker=".",lw=1,capsize=2)
            ax.set(title=f"Room {room}, γ={float(F(gamma)):g} · {title}",
                   xlim=(-.05,4.05),xlabel="Semantic coefficient")
    save(fig,folder,"transition_optimality")


if __name__ == "__main__":
    figures(OUTPUT,*summarize(OUTPUT))
