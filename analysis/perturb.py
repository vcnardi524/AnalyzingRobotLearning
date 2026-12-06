"""Experiment 5: what is each model's representation (and policy) sensitive to?

    python -m analysis.perturb [--n-states 400] [--out results/probing/perturb]

Take held-out probe states (test-split rooms) and make one controlled edit to each, at the level of
the environment (so labels such as the optimal action are recomputed):

  move_target          move a target object to another empty cell          task-relevant, spatial
  move_distractor      move a wrong object to another empty cell           mostly irrelevant, spatial
  recolor_distractor   give a wrong object a new color that still doesn't match the mission
                                                                           irrelevant, attribute
  swap_mission         rewrite the mission to name a different object in the room
                                                                           task-relevant, semantic

Each edited state is rendered as the exact training prompt. For base + the final checkpoint of every
training run, measure:
  representation sensitivity   per layer: mean ||h(edited) - h(original)|| / mean ||h(a) - h(b)|| over random
                               pairs of different states (0 = ignores the edit, 1 = as different as an unrelated room)
  action change rate           how often the greedy action changes
  appropriate response         P(action changes | optimal action changed) vs P(action changes | it did not)
  optimal-action accuracy      greedy action == BFS-optimal action, on all prompts

If the reward shaped what a model attends to, distance-reward models should react more to spatial
edits and semantic-reward models more to attribute/mission edits, consistently across seeds.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import time

import numpy as np

from analysis import probe_data
from environments.observation_encoder import encode
from policy.action_parser import parse
from policy.prompt import build_messages
from training.rewards import ShapedEnv

KINDS = ("original", "move_target", "move_distractor", "recolor_distractor", "swap_mission")
COLORS = ("red", "green", "blue", "purple", "yellow", "grey")


def perturbed_state(state: dict, kind: str, rng: random.Random) -> dict | None:
    """Apply one edit to a probe state; returns prompt + labels, or None if the edit is impossible."""
    from minigrid.envs.babyai.core.verifier import ObjDesc

    env = ShapedEnv(probe_data.ENV_ID, "none", full_obs=True)
    env.reset(state["seed"])
    x, y, d = state["agent"]
    probe_data._place(env, x, y, d)
    u, g = env.u, env.u.grid
    objs = {(i, j): o for i in range(1, g.width - 1) for j in range(1, g.height - 1)
            if (o := g.get(i, j)) is not None and o.can_pickup()}
    targets = sorted(p for p, o in objs.items() if env.match(o) == "full")
    wrong = sorted(p for p, o in objs.items() if env.match(o) != "full")
    empty = [(i, j) for i in range(1, g.width - 1) for j in range(1, g.height - 1)
             if g.get(i, j) is None and (i, j) != (x, y)]
    if kind in ("move_target", "move_distractor"):
        pool = targets if kind == "move_target" else wrong
        if not pool or not empty:
            return None
        src = min(pool, key=lambda p: abs(p[0] - x) + abs(p[1] - y)) if kind == "move_target" else rng.choice(pool)
        dst = rng.choice(empty)
        g.set(*dst, objs[src])
        g.set(*src, None)
    elif kind == "recolor_distractor":
        if not wrong:
            return None
        o = objs[rng.choice(wrong)]
        desc = u.instrs.desc
        options = [c for c in COLORS if c != o.color and not ((desc.type is None or o.type == desc.type)
                                                              and (desc.color is None or c == desc.color))]
        o.color = rng.choice(options)
    elif kind == "swap_mission":
        if not wrong:
            return None
        o = objs[rng.choice(wrong)]
        u.instrs.desc = ObjDesc(o.type, o.color)
        u.mission = f"pick up {u.instrs.desc.surface(u)}"
    obs = env._obs({"mission": u.mission})
    lab = probe_data.labels_for(env, state["seed"], x, y, d)
    env.close()
    if lab is None:
        return None
    msgs = build_messages(obs.mission, encode(obs, "full_text"), [], 0, probe_data.ACTIONS, False,
                          obs_format="full_text", history_format="none")
    return {"messages": msgs, **lab}


def build_pairs(n_states: int, rng_seed: int = 0) -> list[dict]:
    rng = random.Random(rng_seed)
    states = [s for s in probe_data.build(range(0, 250)) if s["seed"] % 5 == 0]  # test-split rooms
    rng.shuffle(states)
    out = []
    for s in states:
        variants = {k: perturbed_state(s, k, random.Random(hash((s["seed"], tuple(s["agent"]), k)) % 2**31))
                    for k in KINDS}
        if all(v is not None for v in variants.values()):
            out.append({"seed": s["seed"], "agent": s["agent"], "variants": variants})
        if len(out) >= n_states:
            break
    return out


def final_checkpoints(iteration: str = "max") -> dict[str, str]:
    """name -> adapter dir of every finished training run: its last kept checkpoint, or iter_<iteration>."""
    out = {}
    for d in sorted(glob.glob("results/grpo/pickupdist_7b_*")):
        name = os.path.basename(d)[len("pickupdist_7b_"):]
        if name.startswith("pilot") or not os.path.exists(os.path.join(d, "checkpoints")):
            continue
        if not (os.path.exists(os.path.join(d, "DONE")) or "stopped" in open(glob.glob(f"{d}/slurm-*.out")[-1]).read()):
            continue
        its = [int(n[5:]) for n in os.listdir(os.path.join(d, "checkpoints")) if n.startswith("iter_")]
        it = max(its) if iteration == "max" else int(iteration)
        if it not in its:
            continue
        reward, _, seed = name.partition("_seed")
        out[f"{reward}_s{seed or 0}"] = os.path.join(d, "checkpoints", f"iter_{it:04d}")
    return out


def greedy_actions(model, tok, prompts: list[list[int]], batch_size=32, device="cuda") -> list[str | None]:
    import torch

    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out: list[str | None] = [None] * len(prompts)
    with torch.no_grad():
        for b in range(0, len(order), batch_size):
            idx = order[b:b + batch_size]
            L = max(len(prompts[i]) for i in idx)
            ids = torch.full((len(idx), L), pad, dtype=torch.long)
            att = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx):
                ids[r, L - len(prompts[i]):] = torch.tensor(prompts[i])
                att[r, L - len(prompts[i]):] = 1
            gen = model.generate(input_ids=ids.to(device), attention_mask=att.to(device), max_new_tokens=12,
                                 do_sample=False, pad_token_id=pad, top_p=None, top_k=None, temperature=None)
            for r, i in enumerate(idx):
                res = parse(tok.decode(gen[r, L:], skip_special_tokens=True), probe_data.ACTIONS)
                out[i] = res.action_name if res.ok else None
    return out


def metrics(H: np.ndarray, actions: list, pairs: list[dict], rng_seed=0) -> dict:
    """H: (n_pairs * len(KINDS), layers, d) in pair-major order; actions likewise."""
    n, k = len(pairs), len(KINDS)
    H = H.reshape(n, k, H.shape[1], H.shape[2]).astype(np.float32)
    act = np.array(actions, dtype=object).reshape(n, k)
    orig = H[:, 0]
    perm = np.random.default_rng(rng_seed).permutation(n)
    perm = np.where(perm == np.arange(n), (perm + 1) % n, perm)
    rand = np.linalg.norm(orig - orig[perm], axis=-1).mean(0)  # (layers,)
    out = {"random_pair_distance": rand.tolist(), "kinds": {}}
    opt = np.array([[p["variants"][kd]["opt_action"] for kd in KINDS] for p in pairs], dtype=object)
    out["optimal_accuracy"] = float(np.mean([a == o for a, o in zip(act.ravel(), opt.ravel()) if o is not None]))
    for j, kd in enumerate(KINDS[1:], 1):
        sens = (np.linalg.norm(H[:, j] - orig, axis=-1).mean(0) / rand).tolist()
        changed = act[:, j] != act[:, 0]
        known = np.array([opt[i, 0] is not None and opt[i, j] is not None for i in range(n)])
        opt_changed = np.array([known[i] and opt[i, j] != opt[i, 0] for i in range(n)])
        opt_same = known & ~opt_changed
        out["kinds"][kd] = {
            "sensitivity": sens,
            "action_change": float(changed.mean()),
            "change_if_optimal_changed": float(changed[opt_changed].mean()) if opt_changed.any() else None,
            "change_if_optimal_same": float(changed[opt_same].mean()) if opt_same.any() else None,
            "frac_optimal_changed": float(opt_changed[known].mean()) if known.any() else None,
        }
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-states", type=int, default=400)
    p.add_argument("--out", default="results/probing/perturb")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--iteration", default="32", help="checkpoint of every run (32 = past the plateau, in all runs)")
    p.add_argument("--manifest", default=None, help="JSON {name: adapter dir} instead of scanning results/grpo "
                                                     "(missing checkpoints are skipped)")
    a = p.parse_args(argv)
    if os.path.exists(os.path.join(a.out, "results.json")):
        raise SystemExit(f"{a.out} already has results")
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    pairs = build_pairs(a.n_states)
    with open(os.path.join(a.out, "pairs.jsonl"), "w") as f:
        for pr in pairs:
            f.write(json.dumps(pr) + "\n")
    flat = [{"messages": pr["variants"][k]["messages"]} for pr in pairs for k in KINDS]
    if a.manifest:
        ckpts = {n: d for n, d in json.load(open(a.manifest)).items()
                 if os.path.exists(os.path.join(d, "adapter_model.safetensors"))}
    else:
        ckpts = final_checkpoints(a.iteration)
    print(f"{len(pairs)} states x {len(KINDS)} variants; models: base + {list(ckpts)} ({time.time() - t0:.0f}s)", flush=True)

    from analysis.extract import last_token_states, load_base, render, with_adapters

    model, tok, _ = load_base(a.model)
    pm = with_adapters(model, ckpts)
    prompts = [render(tok, s["messages"]) for s in flat]
    results = {"n_states": len(pairs), "kinds": KINDS, "checkpoints": ckpts, "models": {}}
    for name in ["base"] + list(ckpts):
        if name == "base":
            with pm.disable_adapter():
                H = last_token_states(pm, tok, flat, a.batch_size)
                acts = greedy_actions(pm, tok, prompts)
        else:
            pm.set_adapter(name)
            H = last_token_states(pm, tok, flat, a.batch_size)
            acts = greedy_actions(pm, tok, prompts)
        results["models"][name] = metrics(H, acts, pairs)
        m = results["models"][name]
        print(f"{name:12s} opt-acc {m['optimal_accuracy']:.2f} | " + " | ".join(
            f"{k} sens@24 {v['sensitivity'][24]:.2f} act {v['action_change']:.2f}" for k, v in m["kinds"].items())
            + f"  ({time.time() - t0:.0f}s)", flush=True)
    path = os.path.join(a.out, "results.json")
    json.dump(results, open(path, "w"), indent=1)
    print("wrote", path)
    from analysis.plots import perturb_plots

    for f in perturb_plots(path):
        print("figure:", f)


if __name__ == "__main__":
    main()
