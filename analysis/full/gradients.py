"""Do the two rewards give the same policy gradient on the same games? (GPU, backward passes only, nothing is trained)

For a checkpoint k, the saved games of iteration k+1 were played by exactly that model. We take those games, give them the advantages each reward would
have assigned (reward_signal.py), and compute the gradient of the training loss for each reward at the checkpoint's weights. At the weights that played the games
the probability ratio is 1, so the loss gradient is -sum(advantage * grad log p), and gradients of groups simply add up.

Fixed before looking at results:
  data       20 independent runs (5 + 5 per view), checkpoints 1, 4, 8, 16, 32; up to 48 model calls per room group, the same calls for every reward
  primary    cosine of the distance and semantic gradients, next to the cosine of the advantages on the same calls
  signals    distance, semantic, sparse, and semantic advantages shuffled among the calls of a group (control)
  reference  gradient of half of the rooms vs the other half under ONE reward: how much the choice of rooms alone changes the direction
  check      log-probabilities recomputed here must match those stored when the games were played (mean gap < 0.05), or the batch is refused
Not the full training step: training takes several clipped Adam steps on shuffled minibatches.
python -m analysis.full.gradients --out <dir>     then     python -m analysis.full.gradients --analyze <dir>
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random

import numpy as np

ITS = (1, 4, 8, 16, 32)
SIG = ("distance", "semantic", "sparse", "shuffled")


def runs():
    g = [f"results/grpo/pickupdist_7b_{r}{s}" for r in ("distance", "semantic") for s in ("", "_seed1", "_seed2", "_seed3", "_seed4")]
    return g + sorted(glob.glob("results/pickupdist_7b_partial*/partial_*_s[0-9]"))


def batch(run, k, cap):
    """Samples of the games played by checkpoint k, with one advantage per signal: [(group index, wins, sample, (D, S, sparse, shuffled))]."""
    import analysis.full.state as S
    from analysis.full.reward_signal import COEF, rescore
    from training.advantages import assign_advantages, gigpo_advantages
    from training.samples import build_samples

    c = json.load(open(os.path.join(run, "config.json")))["grpo"]
    E = [json.loads(x) for x in open(os.path.join(run, "rollouts", f"iter_{k + 1:04d}.jsonl"))]
    R = [rescore(e, S) for e in E]
    per = {}
    for name, kind, co in (("distance", 1, COEF["distance"]), ("semantic", 2, COEF["semantic"]), ("sparse", 0, 0.0)):
        T = [{"meta": e["meta"], "summary": e["summary"], "steps": [{"reward": r[0][t], "obs_text": s["obs_text"], "info": {"shaping": co * r[kind][t]}}
              for t, s in enumerate(e["steps"])]} for e, r in zip(E, R)]
        A = (gigpo_advantages(T, c["step_gamma"], c["step_weight"], c["advantage_scale"]) if c["advantage_mode"] == "gigpo"
             else assign_advantages(T, "shaped", c["advantage_scale"]))[0]
        per[name] = build_samples(E, A, c["invalid_attempts"], drop_zero_advantage=False)
    wins, gid = {}, []
    for e in E:
        g = e["meta"]["group_id"]
        if g not in wins:
            gid.append(g)
        wins[g] = wins.get(g, 0) + bool(e["summary"]["success"])
    rng = random.Random(k)
    out = []
    for gi, g in enumerate(gid):
        idx = [i for i, s in enumerate(per["distance"]) if s.group_id == g]
        idx = sorted(rng.sample(idx, cap)) if len(idx) > cap else idx
        sh = [per["semantic"][i].advantage for i in idx]
        rng.shuffle(sh)
        out += [(gi, wins[g], per["distance"][i], (per["distance"][i].advantage, per["semantic"][i].advantage, per["sparse"][i].advantage, x)) for i, x in zip(idx, sh)]
    return out, len(gid), [wins[g] for g in gid]


def compute(a):
    import torch

    from runner.config import ModelConfig
    from training.config import GRPOConfig
    from training.learner import Learner
    from training.loss import collate, token_logprobs

    os.makedirs(a.out, exist_ok=True)
    L = Learner(ModelConfig(id="Qwen/Qwen2.5-7B-Instruct", backend="vllm", dtype="bfloat16"), GRPOConfig(gradient_checkpointing=False), seed=0)
    L.model.eval()  # no dropout in either mode
    P = [(n, p) for n, p in L.model.named_parameters() if p.requires_grad]
    layer = [int(n.split(".layers.")[1].split(".")[0]) for n, _ in P]
    params = [p for _, p in P]
    jobs = [(r, k) for k in ITS for r in runs()]
    if a.limit:
        jobs = jobs[: a.limit]
    for run, k in jobs:
        f = os.path.join(a.out, f"{os.path.basename(run)}__{k:04d}.npz")
        if os.path.exists(f):
            continue
        S, n, wins = batch(run, k, a.cap)
        L.load_checkpoint(os.path.join(run, "checkpoints", f"iter_{k:04d}"))
        acc = [[None] * n for _ in SIG]
        gaps = []
        mb = a.micro if "partial" not in run else max(1, a.micro // 2)
        for gi in range(n):
            G = sorted((s for s in S if s[0] == gi), key=lambda s: len(s[2].prompt_token_ids))
            for i in range(0, len(G), mb):
                part = G[i:i + mb]
                b = L._to_device(collate([s[2] for s in part], L.pad_id))
                with L._autocast():
                    lp = token_logprobs(L.model, b)
                m = b["completion_mask"]
                gaps += ((lp.detach() - b["old_logprobs"]).abs() * m).sum(1).div(m.sum(1)).tolist()
                tot = (lp * m).sum(1)
                adv = torch.tensor([s[3] for s in part], device=tot.device)
                live = [j for j in range(len(SIG)) if adv[:, j].abs().sum() > 0]
                for q, j in enumerate(live):
                    g = torch.autograd.grad(-(tot * adv[:, j]).sum(), params, retain_graph=q < len(live) - 1)
                    if acc[j][gi] is None:
                        acc[j][gi] = [x.detach().clone() for x in g]
                    else:
                        torch._foreach_add_(acc[j][gi], list(g))
        gap = float(np.mean(gaps))
        flat = [acc[j][gi] for j in range(len(SIG)) for gi in range(n)]
        K = np.zeros((28, len(flat), len(flat)))
        for pi in range(len(params)):
            rows = [torch.zeros_like(params[pi]).flatten() if v is None else v[pi].flatten() for v in flat]
            M = torch.stack(rows).float()
            K[layer[pi]] += (M @ M.T).double().cpu().numpy()
        A = np.array([s[3] for s in S])
        np.savez(f, gram=K, n_groups=n, wins=np.array(wins), group=np.array([s[0] for s in S]), adv=A, tokens=np.array([s[2].n_completion for s in S]), logprob_gap=gap)
        del acc, flat
        torch.cuda.empty_cache()
        print(f"{os.path.basename(run)} {k}: {len(S)} calls, logprob gap {gap:.4f}, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.0f} GiB", flush=True)
        if gap > 0.05:
            raise SystemExit("the checkpoint does not match the games it should have played")


def analyze(d):
    import pandas as pd

    from analysis.full.reward_signal_parts import flip

    rows = []
    for f in sorted(glob.glob(os.path.join(d, "*__*.npz"))):
        z = np.load(f)
        run, k = os.path.basename(f)[:-4].rsplit("__", 1)
        n, K, w = int(z["n_groups"]), z["gram"], z["wins"]
        tot = K.sum(0)

        def gcos(M, a, b, ga, gb):
            va, vb = np.zeros(len(M)), np.zeros(len(M))
            va[[SIG.index(a) * n + g for g in ga]] = 1
            vb[[SIG.index(b) * n + g for g in gb]] = 1
            q = np.sqrt((va @ M @ va) * (vb @ M @ vb))
            return float(va @ M @ vb / q) if q > 0 else np.nan

        def acos(a, b, gs):
            m = np.isin(z["group"], gs)
            x, y = z["adv"][m, SIG.index(a)], z["adv"][m, SIG.index(b)]
            q = np.sqrt((x * x).sum() * (y * y).sum())
            return float((x * y).sum() / q) if q > 0 else np.nan
        sets = {"all": list(range(n)), "at least one win": [g for g in range(n) if w[g] > 0], "all lost": [g for g in range(n) if w[g] == 0]}
        base = {"run": run.replace("pickupdist_7b_", ""), "view": "partial" if "partial" in run else "full", "iteration": int(k), "gap": float(z["logprob_gap"])}
        for s, gs in sets.items():
            if not gs:
                continue
            r = {**base, "groups": s}
            for a, b in (("distance", "semantic"), ("distance", "sparse"), ("semantic", "sparse"), ("distance", "shuffled")):
                r[f"grad {a}-{b}"], r[f"adv {a}-{b}"] = gcos(tot, a, b, gs, gs), acos(a, b, gs)
            if s == "all":
                h = [(list(range(0, n, 2)), list(range(1, n, 2)))]
                r["rooms distance"] = np.mean([gcos(tot, "distance", "distance", x, y) for x, y in h])
                r["rooms semantic"] = np.mean([gcos(tot, "semantic", "semantic", x, y) for x, y in h])
                for lo, hi in ((0, 9), (10, 18), (19, 27)):
                    r[f"layers {lo}-{hi}"] = gcos(K[lo:hi + 1].sum(0), "distance", "semantic", gs, gs)
            rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(d, "cosines.csv"), index=False)
    A = R[R.groups == "all"]
    L = ["# Gradient agreement between the two rewards", "", f"{A.run.nunique()} runs, {len(A)} batches (checkpoints {sorted(A.iteration.unique().tolist())}). Largest mean log-probability gap to the stored games: {A.gap.max():.4f}.", "",
         "Cosine, mean over runs (each run averaged over its checkpoints).", "", "| view | groups | distance vs semantic: advantages | **gradients** | lowest run | highest run | distance vs sparse: gradients | semantic vs sparse: gradients | shuffled control: gradients |", "|---|---|---|---|---|---|---|---|---|"]
    for (v, g), x in R.groupby(["view", "groups"], sort=False):
        m = x.groupby("run")[[c for c in x if c.startswith(("grad", "adv"))]].mean()
        q = m["grad distance-semantic"]
        L.append(f"| {v} | {g} | {m['adv distance-semantic'].mean():.2f} | **{q.mean():.2f}** | {q.min():.2f} | {q.max():.2f} | {m['grad distance-sparse'].mean():.2f} | {m['grad semantic-sparse'].mean():.2f} | {m['grad distance-shuffled'].mean():.2f} |")
    L += ["", "## Over training, all groups", "", "| view | checkpoint | runs | advantages | gradients | same reward, other rooms | gradients minus advantages | p |", "|---|---|---|---|---|---|---|---|"]
    for (v, k), x in A.groupby(["view", "iteration"], sort=False):
        x = x.dropna(subset=["grad distance-semantic"])
        diff, pv = flip((x["grad distance-semantic"] - x["adv distance-semantic"]).values)
        L.append(f"| {v} | {k} | {len(x)} | {x['adv distance-semantic'].mean():.2f} | {x['grad distance-semantic'].mean():.2f} | {x[['rooms distance', 'rooms semantic']].mean().mean():.2f} | {diff:+.2f} | {pv:.3f} |")
    L += ["", "## By depth, all groups", "", "| view | layers 0-9 | layers 10-18 | layers 19-27 |", "|---|---|---|---|"]
    for v, x in A.groupby("view", sort=False):
        m = x.groupby("run")[["layers 0-9", "layers 10-18", "layers 19-27"]].mean().mean()
        L.append(f"| {v} | " + " | ".join(f"{q:.2f}" for q in m) + " |")
    open(os.path.join(d, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out")
    p.add_argument("--analyze")
    p.add_argument("--cap", type=int, default=48)
    p.add_argument("--micro", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args(argv)
    if a.out:
        compute(a)
    analyze(a.analyze or a.out)


if __name__ == "__main__":
    main()
