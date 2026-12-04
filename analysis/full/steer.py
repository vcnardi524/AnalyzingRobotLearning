"""Activation steering along the "target visible vs out of view" axis (partial-view models).

The reward difference under partial view lives on this one axis (reward_axis.py). Is it USED by the policy?
For each model: direction u = mean(target visible) - mean(out of view) of its own layer-24 states (balanced
train+val), unit length; sigma = std of the projections. Add alpha * sigma * u to the layer-24 residual at EVERY
token (prompt and answer), alpha in (-3, -1.5, +1.5, +3), and score the actions on balanced final-test prompts.
Control: a random unit direction with the same alpha * sigma. Clean and steered passes use fixed shapes.

Measures per model and alpha: mean KL(clean || steered) over the 4 used actions, how often the top action
changes, accuracy vs the optimal action. Distance vs semantic models: run-level permutation of the sensitivity.

GPU:  python -m analysis.full.steer --stage gpu --root <partial run dir> --out <dir>
CPU:  python -m analysis.full.steer --stage analyze --root <gpu out dir> --out <dir>
"""

from __future__ import annotations

import argparse
import os
from itertools import combinations

import numpy as np

from analysis.full.ids import read_jsonl, stable_seed, write_json, write_jsonl

LAYER = 24
ALPHAS = (-3.0, -1.5, 1.5, 3.0)
N_PROMPTS = 240
A4 = ("TURN_LEFT", "TURN_RIGHT", "MOVE_FORWARD", "PICKUP")


class Steer:
    def __init__(self, model, layer):
        from analysis.full.gpu import _blocks

        self.vec = None
        self.h = _blocks(model).layers[layer - 1].register_forward_hook(self._hook)

    def _hook(self, _m, _i, out):
        if self.vec is None:
            return None
        h = out[0] if isinstance(out, tuple) else out
        h = h + self.vec.to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    def close(self):
        self.h.remove()


def run_gpu(args):
    import torch
    from peft import PeftModel

    from analysis.full.analyze import Store
    from analysis.full.gpu import action_completions, batched, load_model, render_ids
    from analysis.full.reward_axis import models_for

    st = Store(args.root)
    models, _ = models_for("partial")
    ck = {c["checkpoint_id"]: c for c in st.sel["checkpoints"]}
    rows = st.rows("balanced")
    test_ids = sorted(p for p, r in rows.items() if r["split"] == "final_test")
    test_ids = sorted(test_ids, key=lambda p: stable_seed("steer-prompts", p))[:N_PROMPTS]
    prompt_rows = [rows[p] for p in test_ids]
    model, tok, revision, _ = load_model()
    ids = [render_ids(tok, r["messages"]) for r in prompt_rows]
    fixed = {"pad_to": max(len(x) for x in ids), "fill_to": args.batch_size}
    out_rows, pm, prev = [], None, None
    rng = np.random.default_rng(stable_seed("steer-random") % 2**32)
    for m in models:
        pids, X = st.load(m, "balanced", LAYER, ["train", "validation"])
        vis = np.array([bool(rows[p]["labels"]["target_visible"]) for p in pids])
        u = X[vis].mean(0) - X[~vis].mean(0)
        u /= np.linalg.norm(u)
        sigma = float(((X - X.mean(0)) @ u).std())
        r = rng.standard_normal(X.shape[1]).astype(np.float32)
        r /= np.linalg.norm(r)
        if pm is None:
            pm = PeftModel.from_pretrained(model, ck[m]["checkpoint_directory"], adapter_name=m).eval()
        else:
            pm.load_adapter(ck[m]["checkpoint_directory"], adapter_name=m)
        pm.set_adapter(m)
        if prev is not None:
            pm.delete_adapter(prev)
        prev = m
        steer = Steer(pm, LAYER)
        _, clean, _, _ = batched(pm, tok, prompt_rows, [], True, args.batch_size, **fixed)
        for dname, vec in (("visibility", u), ("random", r)):
            for a in ALPHAS:
                steer.vec = torch.tensor(a * sigma * vec, dtype=torch.float32).cuda()
                _, lp, _, _ = batched(pm, tok, prompt_rows, [], True, args.batch_size, **fixed)
                steer.vec = None
                for i, row in enumerate(prompt_rows):
                    out_rows.append({"model": m, "direction": dname, "alpha": a, "sigma": sigma, "prompt_id": row["prompt_id"],
                                     "target_visible": bool(row["labels"]["target_visible"]),
                                     "optimal": row["labels"]["unique_optimal_action"],
                                     "clean": [float(x) for x in clean[i, :4]], "steered": [float(x) for x in lp[i, :4]]})
            print(f"{m} {dname} done", flush=True)
        steer.close()
        torch.cuda.empty_cache()
    os.makedirs(args.out, exist_ok=True)
    write_jsonl(os.path.join(args.out, "steering.jsonl"), out_rows)
    write_json(os.path.join(args.out, "config.json"), {"layer": LAYER, "alphas": ALPHAS, "n_prompts": len(prompt_rows),
                                                       "models": models, "model_revision": revision})
    print("steering done", flush=True)


def analyze(src, out):
    import pandas as pd

    from analysis.full.reward_axis import reward_of

    df = pd.DataFrame(read_jsonl(os.path.join(src, "steering.jsonl")))

    def sm(v):
        v = np.array(v)
        e = np.exp(v - v.max())
        return e / e.sum()
    df["kl"] = [float((sm(c) * np.log(sm(c) / sm(s))).sum()) for c, s in zip(df.clean, df.steered)]
    df["flip"] = [int(np.argmax(c)) != int(np.argmax(s)) for c, s in zip(df.clean, df.steered)]
    df["acc_steered"] = [A4[int(np.argmax(s))] == o for s, o in zip(df.steered, df.optimal)]
    df["acc_clean"] = [A4[int(np.argmax(c))] == o for c, o in zip(df.clean, df.optimal)]
    df["reward"] = df.model.map(reward_of)
    summ = df.groupby(["direction", "alpha", "reward"]).agg(kl=("kl", "mean"), flip=("flip", "mean"),
                                                            acc=("acc_steered", "mean"), acc_clean=("acc_clean", "mean")).reset_index()
    summ.to_csv(os.path.join(out, "summary.csv"), index=False)
    per_model = df.groupby(["model", "reward", "direction"]).agg(flip=("flip", "mean"), kl=("kl", "mean")).reset_index()
    lines = ["# Steering along the 'target visible vs out of view' axis (partial view, layer 24, every token)", "",
             "alpha in units of the axis's own spread (sigma). Random = random direction, same size.", "",
             "| direction | alpha | distance: top action changes | semantic: top action changes | distance KL | semantic KL | distance acc | semantic acc |",
             "|---|---|---|---|---|---|---|---|"]
    for (d, a), g in summ.groupby(["direction", "alpha"]):
        gd, gs = g[g.reward == "distance"].iloc[0], g[g.reward == "semantic"].iloc[0]
        lines.append(f"| {d} | {a:+.1f} | {gd.flip:.3f} | {gs.flip:.3f} | {gd.kl:.3f} | {gs.kl:.3f} | {gd.acc:.3f} | {gs.acc:.3f} |")
    clean_acc = df.drop_duplicates(["model", "prompt_id"]).groupby("reward")["acc_clean"].mean()
    lines += ["", "Clean accuracy vs optimal action: " + ", ".join(f"{k} {v:.3f}" for k, v in clean_acc.items())]
    vis = per_model[per_model.direction == "visibility"].set_index("model")
    rnd = per_model[per_model.direction == "random"].set_index("model")
    sens = {m: vis.loc[m, "flip"] - rnd.loc[m, "flip"] for m in vis.index}
    models = sorted(sens)

    def gap(grp):
        return float(np.mean([sens[m] for m in grp]) - np.mean([sens[m] for m in models if m not in grp]))
    obs = gap({m for m in models if reward_of(m) == "distance"})
    null = [gap(set(x)) for x in combinations(models, len(models) // 2)]
    p = float(np.mean([abs(n) >= abs(obs) - 1e-12 for n in null]))
    lines += ["", f"Sensitivity to the visibility axis beyond random (top-action change rate, visibility - random, averaged over "
              f"alphas): distance {np.mean([sens[m] for m in models if reward_of(m) == 'distance']):.3f}, semantic "
              f"{np.mean([sens[m] for m in models if reward_of(m) == 'semantic']):.3f}; difference {obs:+.3f}, two-sided "
              f"run-level permutation p = {p:.3f}", "",
              "Per model (visibility - random): " + ", ".join(f"{m.replace('partial_', '').replace('__iter_0080', '')} {sens[m]:+.3f}" for m in models)]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    write_json(os.path.join(out, "result.json"), {"sensitivity_beyond_random": sens, "reward_difference": obs, "p": p})
    print("\n".join(lines))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m analysis.full.steer")
    p.add_argument("--stage", required=True, choices=["gpu", "analyze"])
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=32)
    a = p.parse_args(argv)
    a.batch_size = int(a.batch_size)
    run_gpu(a) if a.stage == "gpu" else analyze(a.root, a.out)


if __name__ == "__main__":
    main()
