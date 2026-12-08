"""GPU stages: behavior evaluation (vLLM), activation extraction + action scoring, activation patching (HF).

Activations are the residual stream at the LAST prompt token, captured with forward hooks:
layer 0 = embedding output, layer L = output of transformer block L (before the final norm). This differs
from ``output_hidden_states``, whose last entry is AFTER the final norm.

Action scores: raw log-probability of the full completion '{"action": "<A>"}<|im_end|>' for each of the five
actions, computed in the same forward pass (prompt KV cache repeated 5x). The shared '{"action": "' prefix adds
the same constant to every action, so differences between actions are exact.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import time

import numpy as np

from analysis.full.ids import atomic_write_text, read_jsonl, sha256_file, stable_seed, write_json, write_jsonl

ACTIONS = ("TURN_LEFT", "TURN_RIGHT", "MOVE_FORWARD", "PICKUP", "DROP")
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"


# ---------------------------------------------------------------- model helpers

def load_model(dtype="bfloat16"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from policy.llm import resolve_model_revision

    path, revision = resolve_model_revision(MODEL_ID)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=getattr(torch, dtype)).to("cuda").eval()
    return model, tok, revision, path


def render_ids(tok, messages) -> list[int]:
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tok(text, add_special_tokens=False)["input_ids"]


def action_completions(tok) -> list[list[int]]:
    end = tok.convert_tokens_to_ids("<|im_end|>")
    return [tok(f'{{"action": "{a}"}}', add_special_tokens=False)["input_ids"] + [end] for a in ACTIONS]


def _blocks(model):
    """The Qwen2Model (has .embed_tokens and .layers), whether or not the model is wrapped by peft."""
    for m in model.modules():
        if hasattr(m, "embed_tokens") and hasattr(m, "layers"):
            return m
    raise RuntimeError("no decoder with embed_tokens + layers found")


class Capture:
    """Forward hooks recording the last-position residual at chosen layers; optionally REPLACING it (patching)."""

    def __init__(self, model, layers: list[int]):
        self.inner = _blocks(model)
        self.layers = sorted(layers)
        self.store: dict[int, "torch.Tensor"] = {}
        self.patch: dict[int, "torch.Tensor"] = {}  # layer -> (B, H) replacement for the last position
        self.handles = []
        for L in self.layers:
            mod = self.inner.embed_tokens if L == 0 else self.inner.layers[L - 1]
            self.handles.append(mod.register_forward_hook(self._hook(L)))

    def _hook(self, L):
        def fn(_mod, _inp, out):
            if not self.active:
                return None  # action-scoring continuation pass: never record or patch there
            h = out[0] if isinstance(out, tuple) else out
            if L in self.patch:
                h = h.clone()
                h[:, -1, :] = self.patch[L].to(h.dtype)
                self.store[L] = h[:, -1, :].float()
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            self.store[L] = h[:, -1, :].float()
            return None
        return fn

    active = True

    def close(self):
        for h in self.handles:
            h.remove()


def forward_batch(model, tok, ids_list, cap: Capture | None, score: bool, comps=None, pad_to=None, fill_to=None):
    """Left-padded prompt pass (+ hooks), then optional action scoring with the repeated KV cache.
    Returns (layer -> (B,H) float32 numpy, logp (B,5) or None, last5 token ids).

    pad_to / fill_to fix the tensor shape (sequence length / batch size, dummy rows are dropped), so a prompt's
    numbers do not depend on which prompts share its batch: needed when clean and patched runs are compared."""
    import torch

    n_real = len(ids_list)
    if fill_to and n_real < fill_to:
        ids_list = list(ids_list) + [ids_list[0]] * (fill_to - n_real)
        if cap is not None and cap.patch:
            cap.patch = {k: torch.cat([v, v[:1].expand(fill_to - n_real, -1)]) for k, v in cap.patch.items()}
    B = len(ids_list)
    L = max(len(x) for x in ids_list) if pad_to is None else pad_to
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    inp = torch.full((B, L), pad, dtype=torch.long)
    attn = torch.zeros((B, L), dtype=torch.long)
    for r, ids in enumerate(ids_list):
        inp[r, L - len(ids):] = torch.tensor(ids)
        attn[r, L - len(ids):] = 1
    pos = (attn.cumsum(1) - 1).clamp(min=0)
    inp, attn, pos = inp.cuda(), attn.cuda(), pos.cuda()
    with torch.no_grad():
        out = model(input_ids=inp, attention_mask=attn, position_ids=pos, use_cache=score, logits_to_keep=1)
        states = {k: v.cpu().numpy() for k, v in cap.store.items()} if cap else {}
        logp = None
        if score:
            comps = comps or action_completions(tok)
            A, Lc = len(comps), max(len(c) for c in comps)
            cache = out.past_key_values
            cache.batch_repeat_interleave(A)
            cont = torch.full((B * A, Lc), pad, dtype=torch.long)
            cmask = torch.zeros((B * A, Lc), dtype=torch.long)
            for b in range(B):
                for a, c in enumerate(comps):
                    cont[b * A + a, :len(c)] = torch.tensor(c)
                    cmask[b * A + a, :len(c)] = 1
            cont, cmask = cont.cuda(), cmask.cuda()
            last_pos = pos[:, -1].repeat_interleave(A)
            cpos = last_pos[:, None] + 1 + torch.arange(Lc, device="cuda")[None]
            full_mask = torch.cat([attn.repeat_interleave(A, 0), cmask], 1)
            if cap is not None:
                cap.active = False
            o2 = model(input_ids=cont, attention_mask=full_mask, position_ids=cpos, past_key_values=cache,
                       use_cache=False)
            if cap is not None:
                cap.active = True
            first = torch.log_softmax(out.logits[:, -1, :].float(), -1).repeat_interleave(A, 0)  # predicts token 0
            rest = torch.log_softmax(o2.logits[:, :-1, :].float(), -1)  # position j predicts token j+1
            lp = first.gather(1, cont[:, :1]).squeeze(1)
            lp_rest = rest.gather(2, cont[:, 1:, None]).squeeze(2) * cmask[:, 1:]
            logp = (lp + lp_rest.sum(1)).view(B, A).cpu().numpy()
    last5 = [ids[-5:] for ids in ids_list][:n_real]
    states = {k: v[:n_real] for k, v in states.items()}
    return states, (logp[:n_real] if logp is not None else None), last5


def batched(model, tok, rows, layers, score, batch_size, cap=None, pad_to=None, fill_to=None):
    """All rows (dataset records with 'messages'), sorted by length for little padding; returns arrays in row order."""
    ids = [render_ids(tok, r["messages"]) for r in rows]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    own = cap is None
    cap = cap or Capture(model, layers)
    comps = action_completions(tok)
    H = None
    out_states, out_lp, out_last = {}, np.zeros((len(rows), len(ACTIONS)), np.float32), [None] * len(rows)
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        st, lp, last5 = forward_batch(model, tok, [ids[i] for i in idx], cap, score, comps, pad_to, fill_to)
        for L, arr in st.items():
            if L not in out_states:
                H = arr.shape[1]
                out_states[L] = np.zeros((len(rows), H), np.float32)
            out_states[L][idx] = arr
        if lp is not None:
            out_lp[idx] = lp
        for j, i in enumerate(idx):
            out_last[i] = last5[j]
    if own:
        cap.close()
    return out_states, (out_lp if score else None), out_last, ids


# ---------------------------------------------------------------- extraction

def _save_shard(d, rows, states, logp, last5, meta):
    os.makedirs(d, exist_ok=True)
    order = sorted(range(len(rows)), key=lambda i: rows[i]["prompt_id"])  # ascending bytewise prompt ids
    files = {}
    for L, arr in states.items():
        a = arr[order].astype(np.float16)
        if not np.isfinite(a).all():
            raise RuntimeError(f"non-finite activations at layer {L}")
        p = os.path.join(d, f"layer_{L}.npy")
        tmp = p + ".tmp.npy"
        np.save(tmp, a)
        os.replace(tmp, p)
        files[os.path.basename(p)] = sha256_file(p)
    if logp is not None:
        p = os.path.join(d, "action_logprobs.npy")
        np.save(p + ".tmp.npy", logp[order])
        os.replace(p + ".tmp.npy", p)
        files["action_logprobs.npy"] = sha256_file(p)
    atomic_write_text(os.path.join(d, "prompt_ids.txt"), "".join(rows[i]["prompt_id"] + "\n" for i in order))
    files["prompt_ids.txt"] = sha256_file(os.path.join(d, "prompt_ids.txt"))
    meta = {**meta, "n": len(rows), "layers": sorted(states), "actions": list(ACTIONS),
            "last5_token_ids_first3": [last5[i] for i in order[:3]], "files": files}
    write_json(os.path.join(d, "metadata.json"), meta)
    atomic_write_text(os.path.join(d, "sha256sums.txt"), "".join(f"{h}  {f}\n" for f, h in sorted(files.items())))


def _shard_done(d) -> bool:
    if not os.path.exists(os.path.join(d, "sha256sums.txt")):
        return False
    for line in open(os.path.join(d, "sha256sums.txt")):
        h, f = line.split()
        if not os.path.exists(os.path.join(d, f)) or sha256_file(os.path.join(d, f)) != h:
            return False
    return True


def run_extract(args):
    import torch
    from peft import PeftModel

    sel = json.load(open(args.selection))
    dsroot = args.dataset_root
    out_root = os.path.join(args.out, "activations")
    datasets = {name: read_jsonl(os.path.join(dsroot, name, "states.jsonl")) for name in sel["datasets"]}
    model, tok, revision, path = load_model()
    tmpl_sha = sha256_file(os.path.join(path, "tokenizer_config.json"))
    ckpts = sel["checkpoints"][args.shard::args.n_shards]
    pm, prev, t0, timing = None, None, time.time(), []
    for ck in ckpts:
        cid = ck["checkpoint_id"]
        jobs = [(name, spec) for name, spec in sel["datasets"].items() if cid in spec["checkpoints"] or spec["checkpoints"] == "all"]
        todo = [(n, s) for n, s in jobs if not _shard_done(os.path.join(out_root, cid, n))]
        if not todo:
            continue
        if ck["checkpoint_directory"] is None:
            net = model
            ctx = None
        else:
            if pm is None:
                pm = PeftModel.from_pretrained(model, ck["checkpoint_directory"], adapter_name=cid).eval()
            else:
                pm.load_adapter(ck["checkpoint_directory"], adapter_name=cid)
            pm.set_adapter(cid)
            if prev is not None:
                pm.delete_adapter(prev)
            prev = cid
            net = pm
        ctx = pm.disable_adapter() if (ck["checkpoint_directory"] is None and pm is not None) else None
        if ctx:
            ctx.__enter__()
        try:
            for name, spec in todo:
                rows = datasets[name]
                if spec.get("splits"):
                    rows = [r for r in rows if r["split"] in spec["splits"]]
                layers = spec["layers_all"] if cid in spec.get("all_layer_checkpoints", []) else spec["layers"]
                t = time.time()
                st, lp, last5, _ = batched(net, tok, rows, layers, spec.get("score_actions", False), args.batch_size)
                dt = time.time() - t
                timing.append({"checkpoint": cid, "dataset": name, "n": len(rows), "seconds": round(dt, 1),
                               "prompts_per_s": round(len(rows) / dt, 2)})
                _save_shard(os.path.join(out_root, cid, name), rows, st, lp, last5,
                            {"checkpoint_id": cid, "checkpoint_dir": ck["checkpoint_directory"],
                             "adapter_model_sha256": ck.get("adapter_model_sha256"), "dataset": name,
                             "dataset_sha256": sha256_file(os.path.join(dsroot, name, "states.jsonl")),
                             "model": MODEL_ID, "model_revision": revision, "tokenizer_config_sha256": tmpl_sha,
                             "layer_convention": "0 = embeddings, L = output of block L, pre final norm",
                             "token_position": "last prompt token (after the assistant header)",
                             "dtype_stored": "float16", "compute_dtype": "bfloat16",
                             "device": torch.cuda.get_device_name(0), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
                print(f"{cid} {name}: {len(rows)} prompts in {dt:.0f}s ({time.time() - t0:.0f}s total)", flush=True)
            _audit(net, tok, datasets, sel, cid, out_root)
        finally:
            if ctx:
                ctx.__exit__(None, None, None)
        torch.cuda.empty_cache()
        write_json(os.path.join(args.out, f"timing_shard{args.shard}.json"), timing)
    print("extraction done", flush=True)


def _audit(net, tok, datasets, sel, cid, out_root, n=20):
    """Re-run 20 stable-chosen prompts one at a time; compare with the stored float16 rows."""
    name = sel["audit_dataset"]
    d = os.path.join(out_root, cid, name)
    if not os.path.exists(os.path.join(d, "prompt_ids.txt")):
        return
    pids = open(os.path.join(d, "prompt_ids.txt")).read().split()
    meta = json.load(open(os.path.join(d, "metadata.json")))
    L = 24 if 24 in meta["layers"] else meta["layers"][-1]
    stored = np.load(os.path.join(d, f"layer_{L}.npy"))
    by = {r["prompt_id"]: r for r in datasets[name]}
    pick = sorted(pids, key=lambda p: stable_seed("extraction-audit", cid, p))[:n]
    res = []
    for p in pick:
        st, _, _, _ = batched(net, tok, [by[p]], [L], False, 1)
        a, b = st[L][0], stored[pids.index(p)].astype(np.float32)
        cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        res.append({"prompt_id": p, "cosine": cos, "max_abs_diff": float(np.abs(a - b).max())})
    ok = all(r["cosine"] >= 0.999 for r in res)
    write_json(os.path.join(out_root, cid, "audit.json"), {"layer": L, "rows": res, "passed": ok,
                                                           "max_abs_diff_max": max(r["max_abs_diff"] for r in res)})
    print(f"audit {cid}: passed={ok} min cos={min(r['cosine'] for r in res):.5f}", flush=True)


# ---------------------------------------------------------------- behavior

def run_behavior(args):
    from runner.config import EnvConfig, ModelConfig
    from training.config import GRPOConfig
    from training.rollouts import LoRAVLLMPolicy, evaluate

    sel = json.load(open(args.selection))
    e = sel.get("env", {"obs_format": "full_text", "history_format": "none", "history_len": None})
    env = EnvConfig(id="BabyAI-PickupDist-v0", answer_example="move_forward", obs_format=e["obs_format"], history_format=e["history_format"],
                    history_len=e.get("history_len"), max_steps=49, allowed_actions=list(ACTIONS))
    grpo = GRPOConfig(eval_seeds="1000-1249", lora_rank=64, vllm_gpu_memory_utilization=args.gpu_mem)
    model_cfg = ModelConfig(id=MODEL_ID, backend="vllm", dtype="bfloat16",
                            max_model_len=2048 if e["obs_format"] == "full_text" else 8192)
    policy = LoRAVLLMPolicy(model_cfg, grpo, seed=0)
    out = os.path.join(args.out, "behavior")
    os.makedirs(out, exist_ok=True)
    for i, ck in enumerate(sel["behavior_checkpoints"]):
        cid = ck["checkpoint_id"]
        p = os.path.join(out, f"{cid}.summary.jsonl")
        if os.path.exists(p):
            continue
        if ck["checkpoint_directory"] is None:
            policy.lora_request = None
        else:
            policy.load_adapter(ck["checkpoint_directory"], i + 1)
        t = time.time()
        trajs, metrics = evaluate(policy, env, grpo, i + 1)
        rows = []
        for tr in trajs:
            s = tr["summary"]
            steps = tr["steps"]
            pf = sum(1 for st in steps for a in st["attempts"] if not a["parse_ok"])
            rows.append({"checkpoint_id": cid, "environment_seed": tr["meta"]["env_seed"], "success": bool(s["success"]),
                         "return": float(s["total_reward"]), "steps": len(steps), "parse_failures": pf,
                         "terminated": bool(steps[-1]["terminated"]) if steps else False,
                         "truncated": bool(steps[-1]["truncated"]) if steps else False,
                         "final_reason": s.get("termination_reason"),
                         "actions": [st["action_name"] for st in steps]})
        with gzip.open(os.path.join(out, f"{cid}.trajectories.jsonl.gz"), "wt") as f:
            for tr in trajs:
                f.write(json.dumps(tr) + "\n")
        write_jsonl(p, rows)
        print(f"{cid}: success {np.mean([r['success'] for r in rows]):.3f} ({time.time() - t:.0f}s)", flush=True)
    print("behavior done", flush=True)


# ---------------------------------------------------------------- patching

def run_patching(args):
    import torch
    from peft import PeftModel

    sel = json.load(open(args.selection))
    ds = os.path.join(args.dataset_root, "patching")
    rows = {r["prompt_id"]: r for r in read_jsonl(os.path.join(ds, "states.jsonl"))}
    pairs = read_jsonl(os.path.join(ds, "pairs.jsonl"))
    model, tok, revision, _ = load_model()
    comps = action_completions(tok)
    layers = list(range(29))
    out = os.path.join(args.out, "patching")
    os.makedirs(out, exist_ok=True)
    pm, prev = None, None
    for ck in sel["patching_checkpoints"]:
        cid = ck["checkpoint_id"]
        if os.path.exists(os.path.join(out, f"{cid}.jsonl")):
            continue
        if pm is None:
            pm = PeftModel.from_pretrained(model, ck["checkpoint_directory"], adapter_name=cid).eval()
        else:
            pm.load_adapter(ck["checkpoint_directory"], adapter_name=cid)
        pm.set_adapter(cid)
        if prev is not None:
            pm.delete_adapter(prev)
        prev = cid
        # clean states at every layer + clean action scores for every prompt
        prompt_rows = [rows[p] for p in sorted(rows)]
        pad_to = max(len(render_ids(tok, r["messages"])) for r in prompt_rows)
        fixed = {"pad_to": pad_to, "fill_to": args.batch_size}
        st, lp, _, ids = batched(pm, tok, prompt_rows, layers, True, args.batch_size, **fixed)
        idx = {r["prompt_id"]: i for i, r in enumerate(prompt_rows)}
        a_idx = {a: i for i, a in enumerate(ACTIONS)}
        rng = np.random.default_rng(stable_seed("patch-random", cid) % 2**32)
        res = []
        cap = Capture(pm, layers)
        # preflight: patching a prompt with its own state must leave its action scores unchanged (< 1e-4)
        chk = list(range(min(args.batch_size, len(ids))))
        cap.patch = {24: torch.tensor(st[24][chk]).cuda()}
        _, plp0, _ = forward_batch(pm, tok, [ids[i] for i in chk], cap, True, comps, **fixed)
        cap.patch = {}
        dev = float(np.abs(plp0 - lp[chk]).max())
        print(f"{cid} preflight same-prompt max |change| = {dev:.2e}", flush=True)
        if dev >= 1e-4:
            raise RuntimeError(f"same-prompt patch changed scores by {dev}: batch-independence does not hold")
        for L in layers:
            mu, sd = st[L].mean(0), st[L].std(0)
            jobs = []  # (pair, direction, control, target_idx, source_vector)
            for pr in pairs:
                ia, ib = idx[pr["prompt_a_id"]], idx[pr["prompt_b_id"]]
                for direction, (t, s) in (("b_into_a", (ia, ib)), ("a_into_b", (ib, ia))):
                    jobs.append((pr, direction, "source", t, st[L][s]))
                    if direction == "b_into_a":
                        jobs.append((pr, direction, "same_prompt", t, st[L][t]))
                        v = rng.standard_normal(st[L].shape[1]).astype(np.float32) * sd + mu
                        v = v / (np.linalg.norm(v - mu) + 1e-8) * np.linalg.norm(st[L][s] - mu) + mu
                        jobs.append((pr, direction, "random_vector", t, v))
                        # unrelated source: another pair's B prompt whose clean correct action equals this B's
                        others = [q for q in pairs if q["pair_id"] != pr["pair_id"] and q["split"] == pr["split"]
                                  and q["correct_action_b"] == pr["correct_action_b"]]
                        if others:
                            q = others[stable_seed("patch-unrelated", pr["pair_id"]) % len(others)]
                            jobs.append((pr, direction, "unrelated_source", t, st[L][idx[q["prompt_b_id"]]]))
            for b in range(0, len(jobs), args.batch_size):
                chunk = jobs[b:b + args.batch_size]
                cap.patch = {L: torch.tensor(np.stack([j[4] for j in chunk])).cuda()}
                _, plp, _ = forward_batch(pm, tok, [ids[j[3]] for j in chunk], cap, True, comps, **fixed)
                cap.patch = {}
                for j, (pr, direction, control, t, _) in enumerate(chunk):
                    ca, cb = a_idx[pr["correct_action_a"]], a_idx[pr["correct_action_b"]]
                    if direction == "b_into_a":   # positive = toward B's answer
                        clean = lp[t, cb] - lp[t, ca]
                        patched = plp[j, cb] - plp[j, ca]
                    else:                         # positive = toward A's answer
                        clean = lp[t, ca] - lp[t, cb]
                        patched = plp[j, ca] - plp[j, cb]
                    res.append({"checkpoint_id": cid, "pair_id": pr["pair_id"], "pair_type": pr["pair_type"],
                                "split": pr["split"], "layer": L, "direction": direction, "control": control,
                                "clean_log_odds": float(clean), "patched_log_odds": float(patched),
                                "effect": float(patched - clean)})
            print(f"{cid} layer {L}: {len(jobs)} patched passes", flush=True)
        cap.close()
        clean_rows = [{"checkpoint_id": cid, "prompt_id": r["prompt_id"], "correct": r["labels"]["unique_optimal_action"],
                       **{a: float(lp[i, k]) for k, a in enumerate(ACTIONS)}} for i, r in enumerate(prompt_rows)]
        write_jsonl(os.path.join(out, f"{cid}.clean.jsonl"), clean_rows)
        write_jsonl(os.path.join(out, f"{cid}.jsonl"), res)
        torch.cuda.empty_cache()
    print("patching done", flush=True)


# ---------------------------------------------------------------- smoke test

def run_smoke(args):
    """NON_SCIENTIFIC_SMOKE_TEST: one checkpoint, 16 prompts, layers 0/24/28, timing, same-prompt patch, tokenization."""
    import torch
    from peft import PeftModel

    sel = json.load(open(args.selection))
    ck = next(c for c in sel["checkpoints"] if c["checkpoint_directory"])
    rows = read_jsonl(os.path.join(args.dataset_root, "balanced", "states.jsonl"))[:128]
    model, tok, revision, _ = load_model()
    pm = PeftModel.from_pretrained(model, ck["checkpoint_directory"], adapter_name="smoke").eval()
    rep = {"label": "NON_SCIENTIFIC_SMOKE_TEST", "checkpoint": ck["checkpoint_id"],
           "completion_tokens": {a: c for a, c in zip(ACTIONS, action_completions(tok))}}
    st, lp, last5, ids = batched(pm, tok, rows[:16], [0, 24, 28], True, 16)
    rep["shapes"] = {L: list(v.shape) for L, v in st.items()}
    rep["finite"] = bool(all(np.isfinite(v).all() for v in st.values()))
    rep["last5_decoded"] = tok.decode(last5[0])
    rep["argmax_action_vs_label"] = [(ACTIONS[int(np.argmax(lp[i]))], r["labels"]["unique_optimal_action"])
                                     for i, r in enumerate(rows[:16])]
    # batched vs single consistency
    st1, lp1, _, _ = batched(pm, tok, rows[:1], [24], True, 1)
    rep["batch_vs_single_cos"] = float(st1[24][0] @ st[24][0] / np.linalg.norm(st1[24][0]) / np.linalg.norm(st[24][0]))
    rep["batch_vs_single_logp_maxdiff"] = float(np.abs(lp1[0] - lp[0]).max())
    # same-prompt patch at layer 24
    cap = Capture(pm, [24])
    _, base_lp, _ = forward_batch(pm, tok, ids[:8], cap, True)
    cap.patch = {24: cap.store[24].clone()}  # the prompt's own layer-24 state, patched into itself
    _, p_lp, _ = forward_batch(pm, tok, ids[:8], cap, True)
    cap.close()
    rep["same_prompt_patch_max_logp_change"] = float(np.abs(p_lp - base_lp).max())
    for bs in (16, 32, 64):
        torch.cuda.synchronize()
        t = time.time()
        batched(pm, tok, rows[:128], [13, 19, 24, 28], True, bs)
        torch.cuda.synchronize()
        rep[f"prompts_per_s_bs{bs}"] = round(128 / (time.time() - t), 2)
        rep[f"peak_mem_gb_bs{bs}"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    write_json(os.path.join(args.out, "smoke_test.json"), rep)
    print(json.dumps(rep, indent=1, default=str), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m analysis.full.gpu")
    p.add_argument("--stage", required=True, choices=["extract", "behavior", "patching", "smoke"])
    p.add_argument("--selection", required=True)
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--out", required=True, help="the job's run directory")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--gpu-mem", type=float, default=0.85)
    a = p.parse_args(argv)
    a.shard, a.n_shards, a.batch_size, a.gpu_mem = int(a.shard), int(a.n_shards), int(a.batch_size), float(a.gpu_mem)
    {"extract": run_extract, "behavior": run_behavior, "patching": run_patching, "smoke": run_smoke}[a.stage](a)


if __name__ == "__main__":
    main()
