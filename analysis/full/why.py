"""Why do rewards converge, why does the distance reward emphasize "is the target in view?", and why do different
weights give the same solution? Existing runs only (5 distance + 5 semantic per view), no training.

  signal       (why 2) training rollouts, replayed in MiniGrid to know whether the target was in view at every step.
               Per reward: how much of the reward signal visibility explains (eta^2 of the per-step reward and of the
               return-to-go on visibility), how often reward arrives while the target is unseen, and whether episodes
               that keep the target in view more get higher advantages. Scale-free measures (the two rewards
               have different scales). By training phase.
  amplify      (why 1) is RL amplifying features the base model already has? Share of each run's representation
               change (h - h_base) that lies in the base model's top principal components (vs the share a random
               subspace of that size would get); alignment of each run's visibility axis with the base model's.
  levels       (why 3) weights -> activations -> decisions: similarity of the change at each level for different-seed
               pairs and same-seed pairs (same LoRA init + training rooms, different reward).

python -m analysis.full.why --out <dir> [--parts signal,amplify,levels]
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from itertools import combinations
from multiprocessing import Pool

import numpy as np

from analysis.full.conclusive import FULL, FULLRUNS, P5, PARTIAL, _adapter, _run_dir, perm_two_group, rew
from analysis.full.ids import write_json

PHASES = {"early (1-8)": (1, 8), "middle (12-32)": (12, 32), "late (36-80)": (36, 80)}
ITERS = list(range(2, 81, 4))  # every 4th training iteration


def _eta2(y, g):
    """Share of the variance of y explained by the binary grouping g (point-biserial r^2)."""
    y, g = np.asarray(y, float), np.asarray(g, bool)
    if g.all() or (~g).all() or y.var() == 0:
        return 0.0
    m = y.mean()
    between = g.mean() * (y[g].mean() - m) ** 2 + (~g).mean() * (y[~g].mean() - m) ** 2
    return float(between / y.var())


def _replay_run(run):
    os.environ["ARL_PROMPT_FORMAT"] = "partial_text"
    import importlib

    import analysis.full.state as S
    importlib.reload(S)
    from minigrid.core.constants import IDX_TO_COLOR, IDX_TO_OBJECT

    def visible(env):
        typ, col = S.parse_mission(env.u.mission)
        img = S.partial_obs(env).image
        seen = {(IDX_TO_OBJECT[int(c[0])], IDX_TO_COLOR[int(c[1])]) for row in img for c in row}
        return any((t is None or t == o) and (cc is None or cc == c) for o, c in seen if o in ("ball", "box", "key")
                   for t, cc in [(typ, col)])
    d = _run_dir(run)
    out = []
    for it in ITERS:
        p = os.path.join(d, "rollouts", f"iter_{it:04d}.jsonl")
        if not os.path.exists(p):
            continue
        groups = defaultdict(list)
        for line in open(p):
            e = json.loads(line)
            env = S.new_env()
            env.reset(e["meta"]["env_seed"])
            vis, rews = [], []
            for stp in e["steps"]:
                vis.append(visible(env))
                rews.append(float(stp["reward"]) + float(stp.get("info", {}).get("shaping", 0.0)))
                if stp["action_id"] is not None:
                    env.step(stp["action_id"])
            env.close()
            rtg = np.cumsum(rews[::-1])[::-1].tolist()
            groups[e["meta"]["group_id"]].append({"vis": vis, "r": rews, "rtg": rtg, "ret": sum(rews)})
        for gid, eps in groups.items():
            rets = np.array([x["ret"] for x in eps])
            sd = rets.std()
            for x in eps:
                adv = 0.0 if sd < 1e-6 else (x["ret"] - rets.mean()) / sd
                out.append({"iteration": it, "vis": x["vis"], "r": x["r"], "rtg": x["rtg"], "adv": adv,
                            "frac_visible": float(np.mean(x["vis"]))})
    return run, out


def signal():
    with Pool(10) as p:
        data = dict(p.map(_replay_run, PARTIAL))
    per_run = {}
    for run, eps in data.items():
        per_run[run] = {}
        for ph, (lo, hi) in PHASES.items() | {("all", (1, 80))}:
            E = [e for e in eps if lo <= e["iteration"] <= hi]
            vis = np.concatenate([e["vis"] for e in E]).astype(bool)
            r = np.concatenate([e["r"] for e in E])
            rtg = np.concatenate([e["rtg"] for e in E])
            nz = r != 0
            adv = np.array([e["adv"] for e in E])
            fv = np.array([e["frac_visible"] for e in E])
            keep = adv != 0
            per_run[run][ph] = {
                "eta2_reward": _eta2(r, vis),
                "eta2_return_to_go": _eta2(rtg, vis),
                "share_of_nonzero_rewards_while_unseen": float(np.mean(~vis[nz])) if nz.any() else 0.0,
                "share_of_reward_mass_while_unseen": float(np.abs(r[~vis]).sum() / max(np.abs(r).sum(), 1e-9)),
                "corr_advantage_frac_visible": float(np.corrcoef(adv[keep], fv[keep])[0, 1]) if keep.sum() > 2 else 0.0,
                "n_steps": int(len(r)), "frac_steps_unseen": float(np.mean(~vis))}
    lines = ["## Why 2: does visibility explain more of the reward signal under the distance reward?", "",
             "Training rollouts (every 4th iteration, 64 episodes each), replayed in MiniGrid. eta^2 = share of the variance "
             "explained by 'target in view or not'. p = exact run-level permutation (two-sided).", "",
             "| phase | measure | distance (5) | semantic (5) | difference | p |", "|---|---|---|---|---|---|"]
    res = {"per_run": per_run}
    for ph in ["all"] + list(PHASES):
        for k, label in (("eta2_return_to_go", "visibility explains return-to-go (eta^2)"),
                         ("eta2_reward", "visibility explains the per-step reward (eta^2)"),
                         ("share_of_reward_mass_while_unseen", "share of reward mass earned while the target is unseen"),
                         ("corr_advantage_frac_visible", "corr(advantage, share of the episode with the target in view)")):
            vals = {r: per_run[r][ph][k] for r in PARTIAL}
            d, p = perm_two_group(vals)
            res[f"{ph}|{k}"] = {"difference": d, "p": p}
            lines.append(f"| {ph} | {label} | {np.mean([vals[r] for r in PARTIAL[:5]]):.3f} | "
                         f"{np.mean([vals[r] for r in PARTIAL[5:]]):.3f} | {d:+.3f} | {p:.3f} |")
    lines.append(f"\nSteps with the target unseen: distance {np.mean([per_run[r]['all']['frac_steps_unseen'] for r in PARTIAL[:5]]):.2f}, "
                 f"semantic {np.mean([per_run[r]['all']['frac_steps_unseen'] for r in PARTIAL[5:]]):.2f} of all training steps.\n")
    return res, lines


def amplify():
    from analysis.full.analyze import Store

    lines, res = ["## Why 1: is RL amplifying features the base model already has?", ""], {}
    for view, root, runs, it in (("partial", P5, PARTIAL, 80), ("full", FULL, FULLRUNS, 32)):
        st = Store(root)
        _, Bfit = st.load("base", "balanced", 24, ["train", "validation"])
        pids, B = st.load("base", "balanced", 24, "final_test")
        U = np.linalg.svd(Bfit - Bfit.mean(0), full_matrices=False)[2]  # base principal directions
        D = B.shape[1]
        rows = {}
        for r in runs:
            _, X = st.load(f"{r}__iter_{it:04d}", "balanced", 24, "final_test")
            dH = X - B
            dHc = dH - dH.mean(0)
            tot = (dHc ** 2).sum()
            rows[r] = {f"top{k}": float(((dHc @ U[:k].T) ** 2).sum() / tot) for k in (8, 32, 128)}
            m = dH.mean(0)  # the constant part of the change (same shift for every state)
            rows[r]["constant_shift_share"] = float(len(dH) * (m ** 2).sum() / (dH ** 2).sum())
        res[view] = rows
        lines += [f"**{view} view** (layer 24): share of the state-dependent change h - h_base inside the base model's top-k "
                  "principal directions (a random k-dim subspace would hold k/3584):", "",
                  "| k | distance | semantic | random subspace |", "|---|---|---|---|"]
        for k in (8, 32, 128):
            lines.append(f"| {k} | {np.mean([rows[r][f'top{k}'] for r in runs[:5]]):.3f} | "
                         f"{np.mean([rows[r][f'top{k}'] for r in runs[5:]]):.3f} | {k / D:.3f} |")
        lines.append(f"\nShare of the change that is one constant shift (the same for every state): distance "
                     f"{np.mean([rows[r]['constant_shift_share'] for r in runs[:5]]):.2f}, semantic "
                     f"{np.mean([rows[r]['constant_shift_share'] for r in runs[5:]]):.2f}.\n")
        if view == "partial":
            rws = st.rows("balanced")
            vis = np.array([bool(rws[p]["labels"]["target_visible"]) for p in pids])
            ub = B[vis].mean(0) - B[~vis].mean(0)
            ub /= np.linalg.norm(ub)
            al = {}
            for r in runs:
                _, X = st.load(f"{r}__iter_{it:04d}", "balanced", 24, "final_test")
                u = X[vis].mean(0) - X[~vis].mean(0)
                al[r] = float(abs(u @ ub) / np.linalg.norm(u))
            res["visibility_alignment_with_base"] = al
            sep_base = float(np.linalg.norm(B[vis].mean(0) - B[~vis].mean(0)))
            sep = {}
            for r in runs:
                _, X = st.load(f"{r}__iter_{it:04d}", "balanced", 24, "final_test")
                sep[r] = float(np.linalg.norm(X[vis].mean(0) - X[~vis].mean(0)) / sep_base)
            res["visibility_separation_vs_base"] = sep
            lines += [f"Visibility axis: cosine with the base model's own visibility axis: distance "
                      f"{np.mean([al[r] for r in runs[:5]]):.2f}, semantic {np.mean([al[r] for r in runs[5:]]):.2f} "
                      f"(random directions: about {1 / np.sqrt(D):.3f}). Visible-vs-unseen separation relative to the base "
                      f"model: distance x{np.mean([sep[r] for r in runs[:5]]):.2f}, semantic x{np.mean([sep[r] for r in runs[5:]]):.2f}.", ""]
    return res, lines


def levels():
    from analysis.full.analyze import Store

    lines, res = ["## Why 3: weights -> activations -> decisions", "",
                  "Mean pairwise similarity of what training changed, for runs with different seeds and for runs with the same "
                  "seed (same LoRA initialization and training rooms) but a different reward.", "",
                  "| view | level | different seeds | same seed, different reward |", "|---|---|---|---|"], {}
    for view, root, runs, it in (("partial", P5, PARTIAL, 80), ("full", FULL, FULLRUNS, 32)):
        seed = {r: (int(r[-1]) if r[-1].isdigit() else 0) for r in runs}
        ad = {r: _adapter(_run_dir(r), it) for r in runs}
        keys = sorted(ad[runs[0]])

        def ipw(a, b):
            return sum(float(((ad[a][k][1].T @ ad[b][k][1]) * (ad[a][k][0] @ ad[b][k][0].T)).sum()) for k in keys)
        nw = {r: ipw(r, r) for r in runs}
        st = Store(root)
        base = {L: st.load("base", "balanced", L, "final_test")[1] for L in (13, 19, 24, 28)}
        dh = {(r, L): st.load(f"{r}__iter_{it:04d}", "balanced", L, "final_test")[1] - base[L] for r in runs for L in base}
        lp = {r: st.logp(f"{r}__iter_{it:04d}", "balanced")[1][:, :4] for r in runs}
        lpb = st.logp("base", "balanced")[1][:, :4]
        measures = {"weights (LoRA dW)": lambda a, b: ipw(a, b) / np.sqrt(nw[a] * nw[b])}
        for L in (13, 19, 24, 28):
            measures[f"activation change, layer {L}"] = (lambda L: lambda a, b: float(
                (dh[(a, L)] * dh[(b, L)]).sum() / np.sqrt((dh[(a, L)] ** 2).sum() * (dh[(b, L)] ** 2).sum())))(L)
        measures["action-preference change"] = lambda a, b: float(
            ((lp[a] - lpb - (lp[a] - lpb).mean(1, keepdims=True)) * (lp[b] - lpb - (lp[b] - lpb).mean(1, keepdims=True))).sum()
            / np.sqrt(((lp[a] - lpb - (lp[a] - lpb).mean(1, keepdims=True)) ** 2).sum()
                      * ((lp[b] - lpb - (lp[b] - lpb).mean(1, keepdims=True)) ** 2).sum()))
        measures["same top action"] = lambda a, b: float(np.mean(lp[a].argmax(1) == lp[b].argmax(1)))
        res[view] = {}
        for name, f in measures.items():
            diff = [f(a, b) for a, b in combinations(runs, 2) if seed[a] != seed[b]]
            same = [f(a, b) for a, b in combinations(runs, 2) if seed[a] == seed[b]]
            res[view][name] = {"different_seeds": float(np.mean(diff)), "same_seed": float(np.mean(same))}
            lines.append(f"| {view} | {name} | {np.mean(diff):.3f} | {np.mean(same):.3f} |")
        print(f"levels {view} done", flush=True)
    lines.append("")
    return res, lines


PARTS = {"signal": signal, "amplify": amplify, "levels": levels}


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m analysis.full.why")
    p.add_argument("--out", required=True)
    p.add_argument("--parts", default=",".join(PARTS))
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    lines = ["# Why? Mechanism checks on the 5 vs 5 runs (no new training)", ""]
    for part in a.parts.split(","):
        r, l = PARTS[part]()
        write_json(os.path.join(a.out, f"{part}.json"), r)
        lines += l
        print("\n".join(l), flush=True)
    with open(os.path.join(a.out, f"summary_{a.parts.replace(',', '_')}.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
