"""Check that GRPO's LoRA weight sync works on this GPU (written for pod's V100s, sm_70, float16).

Uses the real training classes, sharing one GPU exactly as in training: training/rollouts.LoRAVLLMPolicy
(vLLM with enable_lora) and training/learner.Learner (HF + peft). Prompts are real PickupDist full_text
training prompts. Checks:

  1. no-op adapter   generating with the untrained adapter (LoRA B = 0) gives the base model's tokens/logprobs
  2. applied         after perturbing the learner's LoRA B weights (like an update), vLLM's logprobs change
  3. weight sync     vLLM's logprobs under the perturbed adapter match the learner's recomputed logprobs
                     (rollout_vs_learner_logprob_gap, the check training logs), and are far from the base model's
  4. update          one real learner.update (fp16 autocast + GradScaler) gives a finite loss and grad norm,
                     and vLLM generates with the updated adapter afterwards

Submit (writes under results/_checks/, exit code 0 = every check passed):

    sbatch -p gpu --gres=gpu:1 --mem=48G -c 6 -t 0:30:00 -o results/_checks/lora_check_1p5b-%j.out \\
        slurms/lora_check.slurm Qwen/Qwen2.5-1.5B-Instruct
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root

ACTIONS = ("TURN_LEFT", "TURN_RIGHT", "MOVE_FORWARD", "PICKUP", "DROP")


def prompts(n: int):
    from environments.minigrid_wrapper import MiniGridEnv
    from environments.observation_encoder import encode
    from policy.prompt import build_messages

    out = []
    for seed in range(n):
        obs = MiniGridEnv("BabyAI-PickupDist-v0", full_obs=True).reset(seed)
        out.append(build_messages(obs.mission, encode(obs, "full_text"), [], 0, ACTIONS, False,
                                  obs_format="full_text", history_format="none"))
    return out


def gap(a, b):
    pairs = [abs(x - y) for la, lb in zip(a, b) for x, y in zip(la, lb)]
    return sum(pairs) / len(pairs), max(pairs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", nargs="?", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--n-prompts", type=int, default=16)
    p.add_argument("--perturb-std", type=float, default=2e-3)
    a = p.parse_args()

    import torch

    from policy.llm import GenConfig, PolicyRequest
    from runner.config import ModelConfig
    from training.config import GRPOConfig
    from training.learner import Learner
    from training.rollouts import LoRAVLLMPolicy
    from training.samples import StepSample

    t0 = time.time()
    print(f"GPU: {torch.cuda.get_device_name(0)}, capability {torch.cuda.get_device_capability(0)}", flush=True)
    model_cfg = ModelConfig(id=a.model, dtype="float16", max_model_len=4096)
    grpo = GRPOConfig()  # the training defaults: LoRA r64 on all 7 projections, vLLM at 35% of the GPU
    policy = LoRAVLLMPolicy(model_cfg, grpo, seed=0)  # vLLM first, as in training (it sizes its pool from free memory)
    learner = Learner(model_cfg, grpo, seed=0)
    print(f"vLLM + learner loaded ({time.time() - t0:.0f}s), GPU memory used "
          f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB by the learner", flush=True)
    policy.gen = GenConfig(temperature=0.0)
    reqs = [PolicyRequest(m, i) for i, m in enumerate(prompts(a.n_prompts))]
    tmp = tempfile.mkdtemp(prefix="lora_check_")
    results, ok = {}, True

    def check(name, passed, detail):
        nonlocal ok
        ok &= bool(passed)
        results[name] = {"passed": bool(passed), **detail}
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {json.dumps(detail)}", flush=True)

    def gen():
        outs = policy.act_batch(reqs)
        return [o.token_ids for o in outs], [o.logprobs for o in outs], outs

    # 1. untrained adapter (B = 0) == base model
    base_tok, base_lp, _ = gen()  # lora_request None
    policy.load_adapter(learner.save_checkpoint(os.path.join(tmp, "iter_0000")), iteration=0)
    zero_tok, zero_lp, _ = gen()
    same = sum(x == y for x, y in zip(base_tok, zero_tok))
    m, mx = gap(base_lp, zero_lp)
    check("1_noop_adapter", same >= len(reqs) - 1 and m < 0.02,
          {"identical_completions": f"{same}/{len(reqs)}", "logprob_gap_mean": round(m, 5), "max": round(mx, 5)})

    # 2 + 3. perturb the learner's LoRA B (what an update does), sync to vLLM, compare
    with torch.no_grad():
        for n_, prm in learner.model.named_parameters():
            if "lora_B" in n_:
                prm.normal_(0.0, a.perturb_std)
    policy.load_adapter(learner.save_checkpoint(os.path.join(tmp, "iter_0001")), iteration=1)
    pert_tok, pert_lp, pert_out = gen()
    samples = [StepSample(prompt_token_ids=list(o.prompt_token_ids), completion_token_ids=list(o.token_ids),
                          advantage=(1.0 if i % 2 else -1.0), rollout_logprobs=o.logprobs, old_logprobs=o.logprobs,
                          group_id="check", rollout_idx=i, t=0, attempt=0, parse_ok=True)
               for i, o in enumerate(pert_out) if o.token_ids]
    sync = learner.fill_old_logprobs(samples)  # learner (HF + adapter) vs vLLM on vLLM's own tokens
    with learner._reference():  # the same tokens under the BASE model, for scale
        base_view = [StepSample(**{**s.__dict__, "old_logprobs": None}) for s in samples]
        ref = learner.fill_old_logprobs(base_view)
    changed = sum(x != y for x, y in zip(base_tok, pert_tok))
    sync_gap, ref_gap = sync["rollout_vs_learner_logprob_gap_mean"], ref["rollout_vs_learner_logprob_gap_mean"]
    # relative, not a guessed absolute size: the adapter must move vLLM's logprobs well beyond fp16 noise
    check("2_adapter_applied", ref_gap > max(0.01, 5 * m),
          {"completions_changed_vs_base": f"{changed}/{len(reqs)}",
           "vllm_lora_vs_hf_base_gap_mean": round(ref_gap, 4)})
    check("3_weight_sync", sync_gap < 0.05 and sync_gap < ref_gap / 3,
          {"vllm_lora_vs_hf_lora_gap_mean": round(sync_gap, 5),
           "max": round(sync["rollout_vs_learner_logprob_gap_max"], 5)})

    # 4. one real fp16 update, then generate with the updated adapter
    upd = learner.update(samples, iteration=1)
    finite = all(v == v and abs(v) != float("inf") for v in (upd["loss"], upd["grad_norm"]))
    policy.load_adapter(learner.save_checkpoint(os.path.join(tmp, "iter_0002")), iteration=2)
    after_tok, _, _ = gen()
    check("4_update_and_reload", finite and all(after_tok),
          {"loss": upd["loss"], "grad_norm": upd["grad_norm"], "scaler_scale": learner.scaler.get_scale(),
           "generations_after_update": f"{sum(bool(t) for t in after_tok)}/{len(reqs)}"})

    print(f"\n{'ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED'} ({a.model}, {time.time() - t0:.0f}s)", flush=True)
    out = Path("results/_checks") / f"lora_check_{a.model.split('/')[-1]}_{os.environ.get('SLURM_JOB_ID', 'local')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": a.model, "gpu": torch.cuda.get_device_name(0), "passed": ok,
                               "checks": results, "seconds": time.time() - t0}, indent=2))
    print("wrote", out)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
