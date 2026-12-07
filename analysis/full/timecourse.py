"""How do the representation comparisons change over training, per reward and per view?

Input: the time-course extraction (experiments/representation_timecourse.json): every saved checkpoint
(iterations 1-80) of 5 distance + 5 semantic runs, partial and full view, balanced final-test states (480),
layers 19/24, action scores. Per iteration:

  reward gap      mean same-reward CKA - mean cross-reward CKA (layer 24 and 19), with an exact run-level permutation p
  clustering      fraction of runs whose nearest neighbour (highest CKA) was trained with the same reward (4/9 = chance with 5 vs 5 runs)
  drift           CKA to the base model, per run (1 = unchanged)
  convergence     CKA to the run's own final checkpoint
  visibility      (partial) share of layer-24 variance on the "target visible vs out of view" axis, per reward
  decisions       top-action agreement between runs (same / cross reward), accuracy vs the optimal action
  success         greedy eval success from each run's training log (eval/iter_NNNN.jsonl, 50 rooms)
Phases: early (1-8), middle (12-32), late (48-80).

python -m analysis.full.timecourse --root results/representation_timecourse_<date> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from itertools import combinations

import numpy as np

from analysis.full.analyze import cka
from analysis.full.ids import read_jsonl, write_json

PHASES = {"early (1-8)": (1, 8), "middle (12-32)": (12, 32), "late (48-80)": (48, 80)}
A4 = ("TURN_LEFT", "TURN_RIGHT", "MOVE_FORWARD", "PICKUP")


class Shards:
    def __init__(self, act_root):
        self.root = act_root

    def load(self, cid, layer):
        d = os.path.join(self.root, cid, "balanced")
        p = os.path.join(d, f"layer_{layer}.npy")
        if not os.path.exists(p):
            return None, None
        return open(os.path.join(d, "prompt_ids.txt")).read().split(), np.load(p).astype(np.float32)

    def logp(self, cid):
        d = os.path.join(self.root, cid, "balanced")
        return open(os.path.join(d, "prompt_ids.txt")).read().split(), np.load(os.path.join(d, "action_logprobs.npy"))


def _perm_gap(models, val, rew):
    V = {(a, b): val(a, b) for a, b in combinations(models, 2)}

    def gap(grp):
        s = [v for (a, b), v in V.items() if (a in grp) == (b in grp)]
        c = [v for (a, b), v in V.items() if (a in grp) != (b in grp)]
        return float(np.mean(s) - np.mean(c)), float(np.mean(s)), float(np.mean(c))
    g, s, c = gap({m for m in models if rew[m] == "distance"})
    if len(models) < 4:
        return {"gap": g, "same": s, "cross": c, "p": None}
    null = [gap(set(x))[0] for x in combinations(models, len(models) // 2)] if len(models) % 2 == 0 else \
        [gap(set(x))[0] for x in combinations(models, sum(rew[m] == "distance" for m in models))]
    return {"gap": g, "same": s, "cross": c, "p": float(np.mean([n >= g - 1e-12 for n in null]))}


def _success(ck):
    d = ck["checkpoint_directory"]
    run_dir = os.path.dirname(os.path.dirname(d))
    p = os.path.join(run_dir, "eval", f"iter_{ck['iteration']:04d}.jsonl")
    if not os.path.exists(p):
        return None
    eps = read_jsonl(p)
    return float(np.mean([e["summary"]["success"] for e in eps]))


def analyze_view(tc_root, view):
    sel = json.load(open(os.path.join(tc_root, "frozen_inputs", f"selection_{view}.json")))
    sh = Shards(os.path.join(tc_root, f"timecourse_{view}", "activations"))
    rows = {r["prompt_id"]: r for r in read_jsonl(os.path.join(sel["dataset_root"], "balanced", "states.jsonl"))}
    cks = [c for c in sel["checkpoints"] if c["checkpoint_id"] != "base"]
    by_iter = defaultdict(dict)
    for c in cks:
        by_iter[c["iteration"]][c["run_name"]] = c
    runs = sorted({c["run_name"] for c in cks})
    rew = {r: ("distance" if "distance" in r else "semantic") for r in runs}
    final = {r: max((c for c in cks if c["run_name"] == r), key=lambda c: c["iteration"])["checkpoint_id"] for r in runs}
    pids0, base24 = sh.load("base", 24)
    _, base19 = sh.load("base", 19)
    finals = {r: sh.load(final[r], 24)[1] for r in runs}
    vis = np.array([bool(rows[p]["labels"].get("target_visible", True)) for p in pids0]) if view == "partial" else None
    opt = np.array([A4.index(rows[p]["labels"]["unique_optimal_action"]) for p in pids0])
    out = []
    for it in sorted(by_iter):
        present = {r: by_iter[it][r]["checkpoint_id"] for r in runs if r in by_iter[it]}
        if min(sum(rew[r] == rw for r in present) for rw in ("distance", "semantic")) < 2:
            continue  # an early-stopped run's last iteration (e.g. 46, 50): too few runs to compare
        X24 = {r: sh.load(c, 24)[1] for r, c in present.items()}
        X19 = {r: sh.load(c, 19)[1] for r, c in present.items()}
        if any(v is None for v in X24.values()):
            continue
        ms = sorted(present)
        row = {"iteration": it, "n_runs": len(ms), "n_distance": sum(rew[m] == "distance" for m in ms)}
        g24 = _perm_gap(ms, lambda a, b: cka(X24[a], X24[b]), rew)
        g19 = _perm_gap(ms, lambda a, b: cka(X19[a], X19[b]), rew)
        row.update({"gap24": g24["gap"], "p24": g24["p"], "same24": g24["same"], "cross24": g24["cross"],
                    "gap19": g19["gap"], "p19": g19["p"]})
        # nearest-neighbour reward purity
        C = {(a, b): cka(X24[a], X24[b]) for a in ms for b in ms if a != b}
        row["nn_same_reward"] = float(np.mean([rew[max((b for b in ms if b != a), key=lambda b: C[(a, b)])] == rew[a] for a in ms]))
        for rw in ("distance", "semantic"):
            g = [m for m in ms if rew[m] == rw]
            row[f"drift_{rw}"] = float(np.mean([cka(base24, X24[m]) for m in g]))
            row[f"to_final_{rw}"] = float(np.mean([cka(finals[m], X24[m]) for m in g]))
            if vis is not None:
                sh_ = []
                for m in g:
                    X = X24[m]
                    u = X[vis].mean(0) - X[~vis].mean(0)
                    u /= np.linalg.norm(u)
                    Xc = X - X.mean(0)
                    sh_.append(float(((Xc @ u) ** 2).sum() / (Xc ** 2).sum()))
                row[f"visibility_{rw}"] = float(np.mean(sh_))
            acts = {m: np.argmax(sh.logp(present[m])[1][:, :4], 1) for m in g}
            row[f"accuracy_{rw}"] = float(np.mean([np.mean(acts[m] == opt) for m in g]))
            su = [_success(by_iter[it][m]) for m in g]
            su = [x for x in su if x is not None]
            row[f"success_{rw}"] = float(np.mean(su)) if su else None
        acts = {m: np.argmax(sh.logp(present[m])[1][:, :4], 1) for m in ms}
        agr = _perm_gap(ms, lambda a, b: float(np.mean(acts[a] == acts[b])), rew)
        row.update({"agree_same": agr["same"], "agree_cross": agr["cross"]})
        out.append(row)
        print(f"{view} iteration {it}: gap24 {row['gap24']:+.3f} (p={row['p24']}) nn-purity {row['nn_same_reward']:.2f}", flush=True)
    base_vis = None
    if vis is not None:
        u = base24[vis].mean(0) - base24[~vis].mean(0)
        u /= np.linalg.norm(u)
        Xc = base24 - base24.mean(0)
        base_vis = float(((Xc @ u) ** 2).sum() / (Xc ** 2).sum())
    return out, base_vis


def _phase_table(rows, keys):
    res = {}
    for ph, (lo, hi) in PHASES.items():
        g = [r for r in rows if lo <= r["iteration"] <= hi]
        res[ph] = {k: (float(np.mean([r[k] for r in g if r.get(k) is not None])) if any(r.get(k) is not None for r in g) else None)
                   for k in keys}
    return res


def _plot(all_rows, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    panels = [("gap24", "reward gap, CKA layer 24\n(same - cross reward)"), ("nn_same_reward", "nearest neighbour has the same reward"),
              ("drift", "CKA to the base model (layer 24)"), ("to_final", "CKA to own final checkpoint"),
              ("visibility", "variance share on 'target visible?' axis"), ("success", "greedy success (training eval)")]
    for ax, (k, title) in zip(axes.flat, panels):
        for view, rows in all_rows.items():
            it = [r["iteration"] for r in rows]
            ls = "-" if view == "partial" else "--"
            if k in ("gap24", "nn_same_reward"):
                ax.plot(it, [r[k] for r in rows], ls, marker="o", ms=3, label=view)
            else:
                for rw, col in (("distance", "#1f77b4"), ("semantic", "#d62728")):
                    vals = [r.get(f"{k}_{rw}") for r in rows]
                    if any(v is not None for v in vals):
                        ax.plot(it, vals, ls, color=col, marker="o", ms=3, label=f"{view} {rw}")
        ax.set_xscale("symlog", linthresh=8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("training iteration")
        ax.set_ylabel({"gap24": "CKA difference", "nn_same_reward": "fraction of runs", "drift": "linear CKA", "to_final": "linear CKA",
                       "visibility": "fraction of variance", "success": "success rate"}[k])
        if k == "gap24":
            ax.axhline(0, color="k", lw=0.5)
        if k == "nn_same_reward":
            ax.axhline(4 / 9, color="k", lw=0.5)  # chance: 4 of the 9 other runs share the reward (5 vs 5)
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "timecourse.png"), dpi=130)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m analysis.full.timecourse")
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--views", default="partial,full")
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    all_rows, lines = {}, ["# Representation comparisons over training", ""]
    keys = ["gap24", "gap19", "nn_same_reward", "drift_distance", "drift_semantic", "to_final_distance", "to_final_semantic",
            "visibility_distance", "visibility_semantic", "accuracy_distance", "accuracy_semantic", "agree_same", "agree_cross",
            "success_distance", "success_semantic"]
    result = {}
    for view in a.views.split(","):
        rows, base_vis = analyze_view(a.root, view)
        all_rows[view] = rows
        result[view] = {"per_iteration": rows, "phases": _phase_table(rows, keys), "base_visibility": base_vis}
        lines += [f"## {view} view", "", "| iteration | runs | reward gap L24 (p) | gap L19 | NN same reward | drift D / S | to final D / S |"
                  + (" visibility D / S |" if view == "partial" else "") + " agree same / cross | success D / S |",
                  "|---" * (9 if view == "partial" else 8) + "|"]
        for r in rows:
            p24 = f"{r['p24']:.3f}" if r["p24"] is not None else "-"
            vis = f" {r['visibility_distance']:.2f} / {r['visibility_semantic']:.2f} |" if view == "partial" else ""
            sd = "-" if r["success_distance"] is None else f"{r['success_distance']:.2f}"
            ss = "-" if r["success_semantic"] is None else f"{r['success_semantic']:.2f}"
            lines.append(f"| {r['iteration']} | {r['n_distance']}+{r['n_runs'] - r['n_distance']} | {r['gap24']:+.3f} ({p24}) | "
                         f"{r['gap19']:+.3f} | {r['nn_same_reward']:.2f} | {r['drift_distance']:.2f} / {r['drift_semantic']:.2f} | "
                         f"{r['to_final_distance']:.2f} / {r['to_final_semantic']:.2f} |{vis} {r['agree_same']:.2f} / "
                         f"{r['agree_cross']:.2f} | {sd} / {ss} |")
        lines += ["", "Phases (means over iterations in each bin):", ""]
        for ph, v in result[view]["phases"].items():
            vis = f", visibility D/S {v['visibility_distance']:.2f}/{v['visibility_semantic']:.2f}" if view == "partial" else ""
            lines.append(f"- {ph}: reward gap {v['gap24']:+.3f}, NN same reward {v['nn_same_reward']:.2f}, drift D/S "
                         f"{v['drift_distance']:.2f}/{v['drift_semantic']:.2f}{vis}")
        if base_vis is not None:
            lines.append(f"- base model visibility share: {base_vis:.2f}")
        lines.append("")
    _plot(all_rows, a.out)
    write_json(os.path.join(a.out, "result.json"), result)
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
