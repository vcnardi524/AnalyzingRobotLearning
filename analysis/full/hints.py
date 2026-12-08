"""Whole games with spatial hints removed from the full-view prompt (which hint does the policy rely on?).

The full_text observation spells out two things a policy could otherwise compute from coordinates:
  offsets  "(2 steps ahead, 1 step to your right)" after every object
  front    "Directly in front of you (column 4, row 4): empty floor"
Variants: normal | no_offsets | no_front | coords_only (both removed; same text as the wording dataset's
coordinates_only prompts). Only the text the model reads changes; environment, actions and step limit do not.
Greedy, 250 held-out rooms (seeds 1000-1249), untrained model + the 10 independent full-view runs at iteration 32.

GPU:  python -m analysis.full.hints --root <runbook run dir> --out <dir>
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import time

import numpy as np

from analysis.full.ids import write_jsonl

VARIANTS = ("normal", "no_offsets", "no_front", "coords_only")
MODELS = ["base"] + [f"{r}{x}__iter_0032" for r in ("distance", "semantic") for x in ("", "_seed1", "_seed2", "_seed3", "_seed4")]
_OFFSET = re.compile(r"^(- .+ at column \d+, row \d+) \(.*\)$")


def strip_hints(user: str, variant: str) -> str:
    if variant not in VARIANTS:
        raise ValueError(variant)
    out = []
    for line in user.split("\n"):
        if variant in ("no_front", "coords_only") and line.startswith("Directly in front of you"):
            continue
        if variant in ("no_offsets", "coords_only"):
            line = _OFFSET.sub(r"\1", line)
        out.append(line)
    return "\n".join(out)


def rewrite(messages, variant):
    return [m if m["role"] != "user" else {**m, "content": strip_hints(m["content"], variant)} for m in messages]


def run(args):
    from runner.config import EnvConfig, ModelConfig
    from training.config import GRPOConfig
    from training.rollouts import LoRAVLLMPolicy, evaluate

    class HintPolicy(LoRAVLLMPolicy):
        variant = "normal"

        def render(self, messages):
            return super().render(rewrite(messages, self.variant))

    sel = json.load(open(os.path.join(args.root, "frozen_inputs", "selection.json")))
    ck = {c["checkpoint_id"]: c for c in sel["checkpoints"]}
    env = EnvConfig(id="BabyAI-PickupDist-v0", answer_example="move_forward", obs_format="full_text", history_format="none", max_steps=49,
                    allowed_actions=["TURN_LEFT", "TURN_RIGHT", "MOVE_FORWARD", "PICKUP", "DROP"])
    grpo = GRPOConfig(eval_seeds="1000-1249", lora_rank=64, vllm_gpu_memory_utilization=0.85)
    policy = HintPolicy(ModelConfig(id="Qwen/Qwen2.5-7B-Instruct", backend="vllm", dtype="bfloat16", max_model_len=2048), grpo, seed=0)
    os.makedirs(os.path.join(args.out, "games"), exist_ok=True)
    rows = []
    for i, m in enumerate(MODELS):
        if ck[m]["checkpoint_directory"] is None:
            policy.lora_request = None
        else:
            policy.load_adapter(ck[m]["checkpoint_directory"], i)
        for v in VARIANTS:
            policy.variant = v
            t = time.time()
            trajs, _ = evaluate(policy, env, grpo, i)
            with gzip.open(os.path.join(args.out, "games", f"{m}__{v}.jsonl.gz"), "wt") as f:
                for tr in trajs:
                    f.write(json.dumps(tr) + "\n")
            rows += [{"model": m, "variant": v, "room": tr["meta"]["env_seed"], "success": bool(tr["summary"]["success"]),
                      "length": tr["summary"]["length"], "invalid": tr["summary"]["invalid_count"]} for tr in trajs]
            print(f"{m} {v}: success {np.mean([bool(tr['summary']['success']) for tr in trajs]):.3f} ({time.time() - t:.0f}s)", flush=True)
    write_jsonl(os.path.join(args.out, "episodes.jsonl"), rows)
    print("hints done", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m analysis.full.hints")
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
