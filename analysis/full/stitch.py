"""Cross-model stitching (after Hazy Research, "Plato's Key", 2026): does one model's decision-point state WORK in
another model after a closed-form rotation + global scale?

For donor d and recipient r at layer L:
  map      h' = s * (h_d - mu_d) R + mu_r, with R orthogonal (Procrustes) and s one global scale, fitted on the
           balanced train+validation states (1,920 rows) both models already have (extract_all shards)
  swap     donor reads prompt B; its mapped last-token state replaces the recipient's at L while it reads prompt A
  measure  effect = change in the recipient's log-odds (B's correct action vs A's) and transfer = whether its top
           action (of the 4 used ones) becomes B's correct action
The 200 patching pairs come from rooms (seeds 30000+) that the map never saw. Both directions (B into A, A into B).
Conditions: self (d = r, identity), same reward, cross reward, plus an unmapped swap (raw donor state, no rotation).
Clean and patched passes use fixed shapes (pad length, batch size) so self-swaps are exact.

GPU:  python -m analysis.full.stitch --stage gpu --root <run dir> --models <ids> --out <dir>
CPU:  python -m analysis.full.stitch --stage analyze --out <dir>
"""

from __future__ import annotations

import argparse
import json
import os
from itertools import combinations

import numpy as np

from analysis.full.ids import read_jsonl, write_json, write_jsonl

ACTIONS = ("TURN_LEFT", "TURN_RIGHT", "MOVE_FORWARD", "PICKUP", "DROP")
LAYERS = (19, 24)  # default; --layers overrides. 13 dropped: no reward effect there and the cost is per layer


def reward_of(cid):
    for r in ("distance", "semantic", "sparse"):
        if r in cid:
            return r
    return None


def fit_map(Xd, Xr, device=None):
    """Orthogonal Procrustes + one global scale: returns (mu_d, mu_r, R, s). On a GPU when device is given
    (a 3584x3584 SVD takes ~1 s there vs ~30 s in float64 on 8 CPU cores)."""
    if device is not None:
        import torch

        A0 = torch.tensor(Xd, device=device, dtype=torch.float32)
        B0 = torch.tensor(Xr, device=device, dtype=torch.float32)
        mu_d, mu_r = A0.mean(0), B0.mean(0)
        A, B = A0 - mu_d, B0 - mu_r
        U, S, Vh = torch.linalg.svd(A.T @ B, full_matrices=False)
        R = U @ Vh
        s = S.sum() / (A ** 2).sum()
        return mu_d.cpu().numpy(), mu_r.cpu().numpy(), R.cpu().numpy(), float(s)
    mu_d, mu_r = Xd.mean(0), Xr.mean(0)
    A, B = (Xd - mu_d).astype(np.float64), (Xr - mu_r).astype(np.float64)
    U, S, Vt = np.linalg.svd(A.T @ B, full_matrices=False)
    R = U @ Vt
    s = S.sum() / (A ** 2).sum()
    return mu_d, mu_r, R, s


def apply_map(m, X):
    mu_d, mu_r, R, s = m
    return (s * (X.astype(np.float32) - mu_d) @ R + mu_r).astype(np.float32)


def map_r2(m, Xd, Xr):
    P = apply_map(m, Xd)
    return float(1 - ((P - Xr) ** 2).sum() / ((Xr - Xr.mean(0)) ** 2).sum())


def run_gpu(args):
    import torch
    from peft import PeftModel

    from analysis.full.analyze import Store
    from analysis.full.gpu import Capture, action_completions, batched, forward_batch, load_model, render_ids

    store = Store(args.root)
    models = args.models.split(",")
    ck = {c["checkpoint_id"]: c for c in store.sel["checkpoints"]}
    rows = {r["prompt_id"]: r for r in read_jsonl(os.path.join(args.root, "datasets", "patching", "states.jsonl"))}
    pairs = read_jsonl(os.path.join(args.root, "datasets", "patching", "pairs.jsonl"))
    prompt_rows = [rows[p] for p in sorted(rows)]
    pidx = {r["prompt_id"]: i for i, r in enumerate(prompt_rows)}
    os.makedirs(args.out, exist_ok=True)

    layers = tuple(int(x) for x in args.layers.split(","))
    model, tok, revision, _ = load_model()
    # 1. maps between every ordered pair of models, from the balanced train+validation states (fitted on the GPU)
    maps, quality = {}, []
    for L in layers:
        fit = {m: store.load(m, "balanced", L, ["train", "validation"]) for m in models}
        test = {m: store.load(m, "balanced", L, "final_test") for m in models}
        for d in models:
            for r in models:
                if d == r:
                    continue
                assert fit[d][0] == fit[r][0]
                maps[(d, r, L)] = fit_map(fit[d][1], fit[r][1], device="cuda")
                quality.append({"donor": d, "recipient": r, "layer": L, "scale": float(maps[(d, r, L)][3]),
                                "heldout_r2_mapped": map_r2(maps[(d, r, L)], test[d][1], test[r][1]),
                                "heldout_r2_unmapped": float(1 - ((test[d][1] - test[r][1]) ** 2).sum()
                                                             / ((test[r][1] - test[r][1].mean(0)) ** 2).sum())})
        print(f"maps fitted for layer {L}", flush=True)
    write_jsonl(os.path.join(args.out, "map_quality.jsonl"), quality)

    comps = action_completions(tok)
    ids = [render_ids(tok, r["messages"]) for r in prompt_rows]
    fixed = {"pad_to": max(len(x) for x in ids), "fill_to": args.batch_size}
    a_idx = {a: i for i, a in enumerate(ACTIONS)}

    # 2. every model's clean states (layers) and clean action scores on the patching prompts
    pm, prev, states, clean = None, None, {}, {}
    for m in models:
        if pm is None:
            pm = PeftModel.from_pretrained(model, ck[m]["checkpoint_directory"], adapter_name=m).eval()
        else:
            pm.load_adapter(ck[m]["checkpoint_directory"], adapter_name=m)
        pm.set_adapter(m)
        if prev is not None:
            pm.delete_adapter(prev)
        prev = m
        st, lp, _, _ = batched(pm, tok, prompt_rows, list(layers), True, args.batch_size, **fixed)
        states[m], clean[m] = st, lp
        print(f"clean pass {m}", flush=True)

    # 3. swaps: recipient r reads the target prompt; its layer-L last-token state is replaced
    out_rows = []
    for r in models:
        pm.load_adapter(ck[r]["checkpoint_directory"], adapter_name=r)
        pm.set_adapter(r)
        if prev != r:
            pm.delete_adapter(prev)
        prev = r
        cap = Capture(pm, list(layers))
        # preflight: a self-swap with the identity must not change the scores
        chk = list(range(min(args.batch_size, len(ids))))
        cap.patch = {24: torch.tensor(states[r][24][chk]).cuda()}
        _, p0, _ = forward_batch(pm, tok, [ids[i] for i in chk], cap, True, comps, **fixed)
        cap.patch = {}
        dev = float(np.abs(p0 - clean[r][chk]).max())
        if dev >= 1e-4:
            raise RuntimeError(f"self-swap changed scores by {dev}")
        for L in layers:
            jobs = []  # (pair, direction, condition, donor, target index, vector)
            for pr in pairs:
                ia, ib = pidx[pr["prompt_a_id"]], pidx[pr["prompt_b_id"]]
                for direction, (t, src) in (("b_into_a", (ia, ib)),):  # one direction (cost); pairs are symmetric by design
                    jobs.append((pr, direction, "self", r, t, states[r][L][src]))
                    for d in models:
                        if d == r:
                            continue
                        cond = "same_reward" if reward_of(d) == reward_of(r) else "cross_reward"
                        jobs.append((pr, direction, cond, d, t, apply_map(maps[(d, r, L)], states[d][L][src][None])[0]))
                        if L == layers[-1]:  # no-rotation comparison at the last layer only (cost)
                            jobs.append((pr, direction, cond + "_unmapped", d, t, states[d][L][src]))
            for b in range(0, len(jobs), args.batch_size):
                chunk = jobs[b:b + args.batch_size]
                cap.patch = {L: torch.tensor(np.stack([j[5] for j in chunk])).cuda()}
                _, plp, _ = forward_batch(pm, tok, [ids[j[4]] for j in chunk], cap, True, comps, **fixed)
                cap.patch = {}
                for j, (pr, direction, cond, d, t, _) in enumerate(chunk):
                    ca, cb = a_idx[pr["correct_action_a"]], a_idx[pr["correct_action_b"]]
                    src_correct, tgt_correct = (cb, ca) if direction == "b_into_a" else (ca, cb)
                    clean_lo = clean[r][t, src_correct] - clean[r][t, tgt_correct]
                    lo = plp[j, src_correct] - plp[j, tgt_correct]
                    out_rows.append({"recipient": r, "donor": d, "layer": L, "condition": cond,
                                     "pair_id": pr["pair_id"], "pair_type": pr["pair_type"], "direction": direction,
                                     "effect": float(lo - clean_lo),
                                     "transfer": bool(int(np.argmax(plp[j, :4])) == src_correct),
                                     "clean_already_source": bool(int(np.argmax(clean[r][t, :4])) == src_correct)})
            print(f"recipient {r} layer {L}: {len(jobs)} swaps", flush=True)
        cap.close()
        torch.cuda.empty_cache()
    write_jsonl(os.path.join(args.out, "swaps.jsonl"), out_rows)
    write_json(os.path.join(args.out, "config.json"), {"root": args.root, "models": models, "layers": list(layers),
                                                       "pairs": len(pairs), "model_revision": revision,
                                                       "map": "orthogonal Procrustes + global scale, centered"})
    print("stitching done", flush=True)


def analyze(src, out):
    import pandas as pd

    os.makedirs(out, exist_ok=True)
    df = pd.DataFrame(read_jsonl(os.path.join(src, "swaps.jsonl")))
    q = pd.DataFrame(read_jsonl(os.path.join(src, "map_quality.jsonl")))
    models = sorted(set(df.recipient))
    lines = ["# Cross-model stitching", "",
             "Donor's decision-point state (prompt B) -> rotation + scale -> recipient reading prompt A. "
             "Effect = change in log-odds toward B's answer; transfer = recipient's top action becomes B's answer.", ""]
    summ = (df.groupby(["layer", "condition"]).agg(effect=("effect", "mean"), transfer=("transfer", "mean"), n=("effect", "size"))
            .reset_index())
    summ.to_csv(os.path.join(out, "summary_by_condition.csv"), index=False)
    lines += ["| layer | self | same reward | cross reward | same, unmapped | cross, unmapped |", "|---|---|---|---|---|---|"]
    for L in sorted(df.layer.unique()):
        s = summ[summ.layer == L].set_index("condition")

        def f(c):
            return f"{s.loc[c, 'transfer']:.3f} ({s.loc[c, 'effect']:+.2f})" if c in s.index else "-"
        lines.append(f"| {L} | {f('self')} | {f('same_reward')} | {f('cross_reward')} | {f('same_reward_unmapped')} | "
                     f"{f('cross_reward_unmapped')} |")
    lines += ["", "Cells: transfer rate (mean log-odds effect).", ""]
    # model-pair level, relative to the recipient's own self-swap; run-level permutation of reward labels
    res = {}
    for L in sorted(df.layer.unique()):
        g = df[(df.layer == L) & df.condition.isin(["same_reward", "cross_reward", "self"])]
        selfm = g[g.condition == "self"].groupby("recipient")["transfer"].mean()
        pm = g[g.condition != "self"].groupby(["recipient", "donor"])["transfer"].mean().reset_index()
        pm["rel"] = pm.apply(lambda x: x["transfer"] / max(selfm[x["recipient"]], 1e-9), axis=1)
        rew = {m: reward_of(m) for m in models}

        def gap(lab):
            same = pm[[lab[a] == lab[b] for a, b in zip(pm.recipient, pm.donor)]]["rel"].mean()
            cross = pm[[lab[a] != lab[b] for a, b in zip(pm.recipient, pm.donor)]]["rel"].mean()
            return same - cross, same, cross
        obs, same, cross = gap(rew)
        half = len(models) // 2
        null = []
        for grp in combinations(models, half):
            lab = {m: ("x" if m in grp else "y") for m in models}
            null.append(gap(lab)[0])
        p = float(np.mean([n >= obs - 1e-12 for n in null]))
        res[int(L)] = {"same_reward_relative_transfer": float(same), "cross_reward_relative_transfer": float(cross),
                       "gap": float(obs), "p_run_permutation": p, "n_permutations": len(null),
                       "self_transfer_mean": float(selfm.mean())}
        lines.append(f"- layer {L}: transfer relative to self-swap: same reward {same:.3f}, cross reward {cross:.3f}, "
                     f"gap {obs:+.3f}, run-level permutation p = {p:.3f} ({len(null)} relabelings)")
    qq = q.groupby("layer")[["heldout_r2_mapped", "heldout_r2_unmapped"]].mean()
    lines += ["", "Map quality on held-out balanced states (R^2): "
              + ", ".join(f"layer {L}: mapped {r.heldout_r2_mapped:.3f} vs unmapped {r.heldout_r2_unmapped:.3f}" for L, r in qq.iterrows())]
    with open(os.path.join(out, "summary.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    write_json(os.path.join(out, "result.json"), res)
    print("\n".join(lines))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m analysis.full.stitch")
    p.add_argument("--stage", required=True, choices=["gpu", "analyze"])
    p.add_argument("--root", default=None)
    p.add_argument("--models", default=None, help="comma-separated checkpoint ids")
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--layers", default=",".join(map(str, LAYERS)))
    a = p.parse_args(argv)
    a.batch_size = int(a.batch_size)
    run_gpu(a) if a.stage == "gpu" else analyze(a.root or a.out, a.out)  # analyze: --root = the GPU run's directory


if __name__ == "__main__":
    main()
