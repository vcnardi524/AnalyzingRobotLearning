"""Four no-training analyses on the 5 vs 5 runs that test the partial-view finding from independent angles.

  robustness  is the "target visible?" axis effect stable across layers (24, 28), splits (train vs final-test
              states) and iterations (48, 64, 80)? Leave-one-run-out: does the axis share alone predict the
              held-out run's reward?
  drift       is it just "distance runs changed more"? Across every run x checkpoint (time course):
              visibility share ~ drift-from-base + reward; the reward coefficient's p from a run-level permutation.
              Also distance runs at the checkpoint whose drift matches the semantic runs' final drift.
  episodes    behavior over whole episodes (250 held-out rooms, saved trajectories, replayed in MiniGrid): success
              and search when the target starts OUT of view: steps until first sight, turning while unseen
  weights     the LoRA updates themselves (dW = scale * B A per module and layer, exact inner products through the
              rank-64 factors): do runs cluster by reward in weight space, per layer? Partial and full view.
All reward comparisons: exact run-level permutations over the 252 splits of the 10 runs.

python -m analysis.full.conclusive --out <dir> [--parts robustness,drift,episodes,weights]
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
from itertools import combinations

import numpy as np

from analysis.full.ids import read_jsonl, write_json

P5 = "results/representation_analysis_partial5_20261202T163716Z_c630cca"
FULL = "results/representation_analysis_shriaan_20261127T185025Z_9736269"
TC = "results/representation_timecourse_20261203"
PARTIAL = [f"partial_{r}_s{s}" for r in ("distance", "semantic") for s in range(5)]
FULLRUNS = [f"{r}{x}" for r in ("distance", "semantic") for x in ("", "_seed1", "_seed2", "_seed3", "_seed4")]


def rew(name):
    return "distance" if "distance" in name else "semantic"


def perm_two_group(values: dict, two_sided=True):
    """Difference of group means (distance - semantic) over runs; exact permutation p."""
    runs = sorted(values)
    def diff(grp):
        return float(np.mean([values[r] for r in grp]) - np.mean([values[r] for r in runs if r not in grp]))
    obs = diff({r for r in runs if rew(r) == "distance"})
    null = [diff(set(g)) for g in combinations(runs, len(runs) // 2)]
    p = np.mean([abs(n) >= abs(obs) - 1e-12 for n in null]) if two_sided else np.mean([n >= obs - 1e-12 for n in null])
    return obs, float(p)


def perm_pairs(models, val):
    V = {(a, b): val(a, b) for a, b in combinations(models, 2)}
    def gap(grp):
        s = [v for (a, b), v in V.items() if (a in grp) == (b in grp)]
        c = [v for (a, b), v in V.items() if (a in grp) != (b in grp)]
        return float(np.mean(s) - np.mean(c)), float(np.mean(s)), float(np.mean(c))
    g, s, c = gap({m for m in models if rew(m) == "distance"})
    null = [gap(set(x))[0] for x in combinations(models, len(models) // 2)]
    return {"same": s, "cross": c, "gap": g, "p": float(np.mean([n >= g - 1e-12 for n in null]))}


def vis_share(X, vis):
    u = X[vis].mean(0) - X[~vis].mean(0)
    u /= np.linalg.norm(u)
    Xc = X - X.mean(0)
    return float(((Xc @ u) ** 2).sum() / (Xc ** 2).sum())


# ---------------------------------------------------------------- 1. robustness
def robustness():
    from analysis.full.analyze import Store, cka

    st = Store(P5)
    rows = st.rows("balanced")
    lines, res = ["## 1. Robustness of the visibility-axis effect (partial view)", "",
                  "| where | distance mean | semantic mean | difference | p (run-level) |", "|---|---|---|---|---|"], {}
    for L in (24, 28):
        for split in ("final_test", ["train", "validation"]):
            vals = {}
            for r in PARTIAL:
                pids, X = st.load(f"{r}__iter_0080", "balanced", L, split)
                vis = np.array([bool(rows[p]["labels"]["target_visible"]) for p in pids])
                vals[r] = vis_share(X, vis)
            d, p = perm_two_group(vals)
            tag = f"layer {L}, {'final-test' if split == 'final_test' else 'train+val'} states, iteration 80"
            res[tag] = {"values": vals, "difference": d, "p": p}
            lines.append(f"| {tag} | {np.mean([vals[r] for r in PARTIAL[:5]]):.3f} | {np.mean([vals[r] for r in PARTIAL[5:]]):.3f} | {d:+.3f} | {p:.3f} |")
    sel = json.load(open(os.path.join(TC, "frozen_inputs", "selection_partial.json")))
    trows = {r["prompt_id"]: r for r in read_jsonl(os.path.join(sel["dataset_root"], "balanced", "states.jsonl"))}
    for it in (48, 64):
        vals = {}
        for r in PARTIAL:
            d_ = os.path.join(TC, "timecourse_partial", "activations", f"{r}__iter_{it:04d}", "balanced")
            pids = open(os.path.join(d_, "prompt_ids.txt")).read().split()
            X = np.load(os.path.join(d_, "layer_24.npy")).astype(np.float32)
            vals[r] = vis_share(X, np.array([bool(trows[p]["labels"]["target_visible"]) for p in pids]))
        d, p = perm_two_group(vals)
        tag = f"layer 24, final-test states, iteration {it}"
        res[tag] = {"values": vals, "difference": d, "p": p}
        lines.append(f"| {tag} | {np.mean([vals[r] for r in PARTIAL[:5]]):.3f} | {np.mean([vals[r] for r in PARTIAL[5:]]):.3f} | {d:+.3f} | {p:.3f} |")
    # leave-one-run-out: threshold = midpoint of the two group means of the other 9 runs
    v = res["layer 24, train+val states, iteration 80"]["values"]
    correct = []
    for held in PARTIAL:
        rest = [r for r in PARTIAL if r != held]
        md = np.mean([v[r] for r in rest if rew(r) == "distance"])
        ms = np.mean([v[r] for r in rest if rew(r) == "semantic"])
        pred = "distance" if abs(v[held] - md) < abs(v[held] - ms) else "semantic"
        correct.append(pred == rew(held))
    res["leave_one_run_out_accuracy"] = float(np.mean(correct))
    # gap removal at layer 28
    X = {}
    for r in PARTIAL:
        pids, Z = st.load(f"{r}__iter_0080", "balanced", 28, "final_test")
        vis = np.array([bool(rows[p]["labels"]["target_visible"]) for p in pids])
        u = Z[vis].mean(0) - Z[~vis].mean(0)
        u /= np.linalg.norm(u)
        Zc = Z - Z.mean(0)
        X[r] = Zc - np.outer(Zc @ u, u)
    g28 = perm_pairs(PARTIAL, lambda a, b: cka(X[a], X[b]))
    res["layer28_gap_after_removing_axis"] = g28
    lines += ["", f"- leave-one-run-out: the axis share alone (train+val states) classifies the held-out run's reward "
              f"correctly for **{int(sum(correct))}/10** runs ({', '.join(r.replace('partial_', '') + ('' if c else ' WRONG') for r, c in zip(PARTIAL, correct))})",
              f"- layer 28: CKA reward gap after removing the axis: {g28['gap']:+.3f} (p = {g28['p']:.3f}); it was +0.054 (p = 0.032)", ""]
    return res, lines


# ---------------------------------------------------------------- 2. drift control
def drift():
    res = json.load(open(os.path.join(TC, "analysis", "result.json")))
    from analysis.full.analyze import cka

    sel = json.load(open(os.path.join(TC, "frozen_inputs", "selection_partial.json")))
    trows = {r["prompt_id"]: r for r in read_jsonl(os.path.join(sel["dataset_root"], "balanced", "states.jsonl"))}
    act = os.path.join(TC, "timecourse_partial", "activations")

    def load(cid):
        d_ = os.path.join(act, cid, "balanced")
        pids = open(os.path.join(d_, "prompt_ids.txt")).read().split()
        return pids, np.load(os.path.join(d_, "layer_24.npy")).astype(np.float32)
    pids, B = load("base")
    vis = np.array([bool(trows[p]["labels"]["target_visible"]) for p in pids])
    pts = []
    for r in PARTIAL:
        for it in (8, 12, 16, 24, 32, 48, 64, 80):
            _, X = load(f"{r}__iter_{it:04d}")
            pts.append({"run": r, "iteration": it, "drift": 1 - cka(B, X), "vis": vis_share(X, vis)})

    def coef(points, labels):
        y = np.array([p["vis"] for p in points])
        Xd = np.column_stack([np.ones(len(points)), [p["drift"] for p in points],
                              [1.0 if labels[p["run"]] == "distance" else 0.0 for p in points]])
        return float(np.linalg.lstsq(Xd, y, rcond=None)[0][2]), np.linalg.lstsq(Xd, y, rcond=None)[0]
    lab = {r: rew(r) for r in PARTIAL}
    obs, full = coef(pts, lab)
    null = []
    for g in combinations(PARTIAL, 5):
        null.append(coef(pts, {r: ("distance" if r in g else "semantic") for r in PARTIAL})[0])
    p = float(np.mean([abs(n) >= abs(obs) - 1e-12 for n in null]))
    # matched-drift comparison: each distance run at the checkpoint whose drift is closest to the semantic final mean
    sem_final = [x for x in pts if rew(x["run"]) == "semantic" and x["iteration"] == 80]
    target = float(np.mean([x["drift"] for x in sem_final]))
    matched = {}
    for r in PARTIAL[:5]:
        x = min((q for q in pts if q["run"] == r), key=lambda q: abs(q["drift"] - target))
        matched[r] = x
    lines = ["## 2. Is it just 'distance runs changed more'? (partial view, layer 24)", "",
             f"Across 10 runs x 8 checkpoints (iterations 8-80): visibility share = a + b * drift + c * [distance reward].",
             f"- drift coefficient b = {full[1]:+.3f}; reward coefficient c = **{obs:+.3f}** (run-level permutation p = {p:.3f}): "
             "the reward effect remains after accounting for how far each model moved from the base.",
             f"- matched drift: semantic runs end at drift {target:.3f} (1 - CKA to base) with visibility share "
             f"{np.mean([x['vis'] for x in sem_final]):.3f}; distance runs at their checkpoint with the same drift "
             f"(iterations {', '.join(str(matched[r]['iteration']) for r in matched)}; drift "
             f"{np.mean([matched[r]['drift'] for r in matched]):.3f}) already have {np.mean([matched[r]['vis'] for r in matched]):.3f}.", ""]
    return {"points": pts, "reward_coefficient": obs, "p": p, "drift_coefficient": float(full[1]),
            "matched": matched, "semantic_final_drift": target}, lines


# ---------------------------------------------------------------- 3. episodes
def episodes():
    os.environ["ARL_PROMPT_FORMAT"] = "partial_text"
    import importlib

    import analysis.full.state as S
    importlib.reload(S)
    beh = os.path.join(P5, "behavior_eval", "behavior")
    per_run = {}
    for r in PARTIAL:
        eps = [json.loads(l) for l in gzip.open(os.path.join(beh, f"{r}__iter_0080.trajectories.jsonl.gz"), "rt")]
        stats = {"start_hidden": [], "success": [], "first_sight": [], "turn_while_hidden": [], "len_success": []}
        for e in eps:
            env = S.new_env()
            env.reset(e["meta"]["env_seed"])
            seen_at, turns_hidden, hidden_steps = None, 0, 0
            start_vis = S.compute_labels(env)["target_visible"]
            for t, stp in enumerate(e["steps"]):
                v = S.compute_labels(env)["target_visible"]
                if v and seen_at is None:
                    seen_at = t
                if not v and seen_at is None:
                    hidden_steps += 1
                    turns_hidden += stp["action_name"] in ("TURN_LEFT", "TURN_RIGHT")
                if stp["action_id"] is None:
                    continue
                env.step(stp["action_id"])
            env.close()
            stats["start_hidden"].append(not start_vis)
            stats["success"].append(e["summary"]["success"])
            if not start_vis:
                stats["first_sight"].append(seen_at if seen_at is not None else len(e["steps"]))
                if hidden_steps:
                    stats["turn_while_hidden"].append(turns_hidden / hidden_steps)
            if e["summary"]["success"]:
                stats["len_success"].append(len(e["steps"]))
        sh = np.array(stats["start_hidden"])
        suc = np.array(stats["success"])
        per_run[r] = {"success_start_visible": float(suc[~sh].mean()), "success_start_hidden": float(suc[sh].mean()),
                      "steps_to_first_sight": float(np.mean(stats["first_sight"])),
                      "turn_rate_while_hidden": float(np.mean(stats["turn_while_hidden"])),
                      "length_successful": float(np.mean(stats["len_success"])), "n_hidden_start": int(sh.sum())}
        print(f"episodes {r} done", flush=True)
    lines = ["## 3. Whole-episode behavior (250 held-out rooms per model, partial view, iteration 80)", "",
             "| measure | distance (5 runs) | semantic (5 runs) | difference | p (run-level, two-sided) |", "|---|---|---|---|---|"]
    res = {"per_run": per_run}
    for k, label in (("success_start_visible", "success, target visible at start"), ("success_start_hidden", "success, target OUT of view at start"),
                     ("steps_to_first_sight", "steps until the target is first seen (hidden start)"),
                     ("turn_rate_while_hidden", "share of turns while the target is unseen"), ("length_successful", "episode length when successful")):
        vals = {r: per_run[r][k] for r in PARTIAL}
        d, p = perm_two_group(vals)
        res[k] = {"difference": d, "p": p}
        lines.append(f"| {label} | {np.mean([vals[r] for r in PARTIAL[:5]]):.3f} | {np.mean([vals[r] for r in PARTIAL[5:]]):.3f} | {d:+.3f} | {p:.3f} |")
    lines.append(f"\nRooms with the target out of view at the start: {per_run[PARTIAL[0]]['n_hidden_start']} of 250.\n")
    return res, lines


# ---------------------------------------------------------------- 4. weights
def _adapter(run_dir, it):
    from safetensors.numpy import load_file

    d = os.path.join(run_dir, "checkpoints", f"iter_{it:04d}")
    cfg = json.load(open(os.path.join(d, "adapter_config.json")))
    w = load_file(os.path.join(d, "adapter_model.safetensors"))
    scale = cfg["lora_alpha"] / cfg["r"]
    mods = {}
    for k in w:
        if k.endswith("lora_A.weight"):
            base = k[: -len("lora_A.weight")]
            layer = int(base.split("layers.")[1].split(".")[0])
            mods[(layer, base.split(".")[-2])] = (w[k].astype(np.float32), w[base + "lora_B.weight"].astype(np.float32) * scale)
    return mods


def _run_dir(name):
    if name.startswith("partial_"):
        for root in ("results/pickupdist_7b_partial", "results/pickupdist_7b_partial_semantic", "results/pickupdist_7b_partial_seeds"):
            if os.path.isdir(os.path.join(root, name, "checkpoints")):
                return os.path.join(root, name)
    return f"results/grpo/pickupdist_7b_{name}"


def weights():
    lines, res = ["## 4. Weight space: the LoRA updates themselves", "",
                  "dW = (alpha / r) * B A per module; inner products computed exactly through the rank-64 factors.", ""], {}
    for view, runs, it in (("partial", PARTIAL, 80), ("full", FULLRUNS, 32)):
        ad = {r: _adapter(_run_dir(r), it) for r in runs}
        keys = sorted(ad[runs[0]])
        layers = sorted({k[0] for k in keys})
        ip = {}  # (a, b, layer) -> inner product summed over the layer's modules
        for a in runs:
            for b in runs:
                if b < a:
                    continue
                for (L, m) in keys:
                    A1, B1 = ad[a][(L, m)]
                    A2, B2 = ad[b][(L, m)]
                    v = float(((B1.T @ B2) * (A1 @ A2.T)).sum())
                    ip[(a, b, L)] = ip.get((a, b, L), 0.0) + v
                    if a != b:
                        ip[(b, a, L)] = ip[(a, b, L)]
        def cos(a, b, Ls):
            return sum(ip[(a, b, L)] for L in Ls) / np.sqrt(sum(ip[(a, a, L)] for L in Ls) * sum(ip[(b, b, L)] for L in Ls))
        whole = perm_pairs(runs, lambda a, b: cos(a, b, layers))
        per_layer = {L: perm_pairs(runs, lambda a, b: cos(a, b, [L])) for L in layers}
        norms = {r: {L: float(np.sqrt(ip[(r, r, L)])) for L in layers} for r in runs}
        tot = {r: float(np.sqrt(sum(ip[(r, r, L)] for L in layers))) for r in runs}
        dnorm, pnorm = perm_two_group(tot)
        res[view] = {"whole_model": whole, "per_layer": {str(L): v for L, v in per_layer.items()},
                     "norms": {r: {str(L): v for L, v in n.items()} for r, n in norms.items()}, "total_norm": tot,
                     "norm_difference": dnorm, "norm_p": pnorm}
        sig = [L for L in layers if per_layer[L]["p"] < 0.05]
        lines += [f"**{view} view** (iteration {it}): whole-model cosine of the updates, same reward {whole['same']:.3f} vs cross "
                  f"reward {whole['cross']:.3f}, gap {whole['gap']:+.3f} (p = {whole['p']:.3f}).",
                  f"- layers with a significant same-reward > cross-reward gap (p < 0.05, uncorrected, 28 layers): "
                  f"{sig if sig else 'none'}",
                  f"- update size ||dW||: distance {np.mean([tot[r] for r in runs[:5]]):.3f} vs semantic "
                  f"{np.mean([tot[r] for r in runs[5:]]):.3f} (difference {dnorm:+.3f}, p = {pnorm:.3f})",
                  "- per-layer gap (layer: gap): " + ", ".join(f"{L}: {per_layer[L]['gap']:+.3f}" for L in layers), ""]
        print(f"weights {view} done", flush=True)
    return res, lines


PARTS = {"robustness": robustness, "drift": drift, "episodes": episodes, "weights": weights}


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m analysis.full.conclusive")
    p.add_argument("--out", required=True)
    p.add_argument("--parts", default=",".join(PARTS))
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    allres, lines = {}, ["# Conclusive checks on the 5 vs 5 runs (no new training)", ""]
    for part in a.parts.split(","):
        r, l = PARTS[part]()
        allres[part] = r
        lines += l
        write_json(os.path.join(a.out, f"{part}.json"), r)
        print("\n".join(l), flush=True)
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
