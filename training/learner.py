"""The trainable model: HF transformers + LoRA.

Precision follows model.dtype. The frozen base weights are kept in that dtype and the LoRA weights
in fp32 (peft upcasts adapters by default). Forward/backward run under autocast. On H200 (styx) use
bfloat16, which needs no loss scaling. On V100 (float16 only) a GradScaler guards against fp16
gradient underflow.

The reference model for the KL term is the same network with the adapter switched off
(``model.disable_adapter()``), so it costs no extra memory. With ``adapter="full"`` we would need
a second frozen copy (~3 GB for 1.5B): not implemented.

Needs ``peft`` (pinned in requirements.txt).
"""

from __future__ import annotations

import os
import random
from statistics import mean

from runner.config import ModelConfig
from training.config import GRPOConfig
from training.loss import collate, grpo_loss, token_logprobs
from training.samples import StepSample, minibatches


class Learner:
    def __init__(self, model_cfg: ModelConfig, grpo: GRPOConfig, seed: int = 0, device: str = "cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from policy.llm import resolve_model_revision

        self.torch, self.grpo, self.device, self.seed = torch, grpo, device, seed
        self.dtype = getattr(torch, model_cfg.dtype)
        self.path, self.revision = resolve_model_revision(model_cfg.id, model_cfg.revision)
        self.tokenizer = AutoTokenizer.from_pretrained(self.path)
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        base = AutoModelForCausalLM.from_pretrained(self.path, dtype=getattr(torch, model_cfg.dtype)).to(device)

        if grpo.adapter != "lora":
            raise NotImplementedError("full fine-tuning: needs a frozen reference copy and fp32 master "
                                      "weights; probably does not fit a 16 GB V100 at 1.5B")
        from peft import LoraConfig, get_peft_model

        torch.manual_seed(seed)  # LoRA A-matrix init (B starts at 0). Runs before 2026-11-19 did not seed this.
        self.model = get_peft_model(base, LoraConfig(
            r=grpo.lora_rank, lora_alpha=grpo.lora_alpha, lora_dropout=0.0,
            target_modules=list(grpo.lora_target_modules), task_type="CAUSAL_LM"))
        if grpo.gradient_checkpointing:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(trainable, lr=grpo.learning_rate, weight_decay=0.0)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.dtype == torch.float16)
        self.n_updates = 0

    # ---------------------------------------------------------------- helpers
    def _autocast(self):
        return self.torch.autocast("cuda", dtype=self.dtype)

    def _to_device(self, batch: dict) -> dict:
        return {k: v.to(self.device) for k, v in batch.items()}

    def _reference(self):
        """Context in which self.model computes reference-policy (pretrained) logprobs."""
        return self.model.disable_adapter()

    # ---------------------------------------------------------------- old logprobs
    def fill_old_logprobs(self, samples: list[StepSample]) -> dict:
        """Recompute old logprobs with the training model (current weights, before the update).

        vLLM and HF run different fp16 kernels, so vLLM's logprobs are close but not equal. Using
        them in the ratio would put a small bias into every update. The gap is logged as a sanity
        check of the weight sync: a large gap means vLLM is not running the weights we think it is.
        """
        torch = self.torch
        self.model.eval()
        gaps = []
        with torch.no_grad(), self._autocast():
            for mb in minibatches(samples, self.grpo.micro_batch_size):
                batch = self._to_device(collate(mb, self.pad_id))
                lp = token_logprobs(self.model, batch).float().cpu()
                C = lp.shape[1]
                for i, s in enumerate(mb):
                    new = lp[i, C - s.n_completion:].tolist()
                    if s.rollout_logprobs is not None:
                        gaps.extend(abs(a - b) for a, b in zip(new, s.rollout_logprobs))
                    s.old_logprobs = new
        return {"rollout_vs_learner_logprob_gap_mean": mean(gaps) if gaps else None,
                "rollout_vs_learner_logprob_gap_max": max(gaps) if gaps else None}

    # ---------------------------------------------------------------- update
    def update(self, samples: list[StepSample], iteration: int) -> dict:
        """ppo_epochs passes over the samples, one optimizer step per minibatch."""
        torch, g = self.torch, self.grpo
        self.model.train()
        rng = random.Random(self.seed * 1_000_003 + iteration)
        stats: dict[str, list[float]] = {}
        for _epoch in range(g.ppo_epochs):
            order = samples[:]
            rng.shuffle(order)
            for mb in minibatches(order, g.minibatch_size):
                # weighted (cap_samples): the minibatch's loss is then a weighted mean, an unbiased
                # estimate of the mean over every sample the cap left out
                normalizer = (sum(s.weight * s.n_completion for s in mb) if g.loss_aggregation == "token_mean"
                              else sum(s.weight for s in mb))
                self.optimizer.zero_grad(set_to_none=True)
                for micro in minibatches(mb, g.micro_batch_size):
                    batch = self._to_device(collate(micro, self.pad_id))
                    with self._autocast():
                        lp = token_logprobs(self.model, batch)
                        ref = None
                        if g.kl_coef > 0:
                            with torch.no_grad(), self._reference():
                                ref = token_logprobs(self.model, batch)
                    loss, st = grpo_loss(lp, batch["old_logprobs"], batch["advantages"],
                                         batch["completion_mask"], g.clip_eps, ref_logprobs=ref,
                                         kl_coef=g.kl_coef, aggregation=g.loss_aggregation,
                                         normalizer=normalizer, weights=batch["weights"])
                    self.scaler.scale(loss).backward()
                    st["loss"] = loss.item()
                    for k, v in st.items():
                        stats.setdefault(k, []).append(v)
                self.scaler.unscale_(self.optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.requires_grad], g.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.n_updates += 1
                stats.setdefault("grad_norm", []).append(float(grad_norm))
        out = {k: mean(v) for k, v in stats.items()}
        out.update(n_samples=len(samples), n_completion_tokens=sum(s.n_completion for s in samples),
                   n_optimizer_steps=self.n_updates)
        return out

    # ---------------------------------------------------------------- checkpoints
    def save_checkpoint(self, path: str, with_state: bool = False) -> str:
        """Save the LoRA adapter (adapter_config.json + adapter_model.safetensors).

        This directory is what (a) the vLLM rollout engine loads as a LoRARequest and (b) the
        representation analysis loads on top of the base model. with_state=True also saves the
        optimizer/scaler state (training_state.pt) so a stopped job can resume exactly.
        The state is written to a temp file and then renamed, so a kill mid-write can't leave a
        half-written state behind.
        """
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        if with_state:
            tmp = os.path.join(path, "training_state.pt.tmp")
            self.torch.save({"optimizer": self.optimizer.state_dict(), "scaler": self.scaler.state_dict(),
                             "n_updates": self.n_updates}, tmp)
            os.replace(tmp, os.path.join(path, "training_state.pt"))
        return path

    def load_checkpoint(self, path: str) -> None:
        """Resume: load adapter weights and (if present) optimizer/scaler state from save_checkpoint."""
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        set_peft_model_state_dict(self.model, load_file(os.path.join(path, "adapter_model.safetensors"),
                                                        device=self.device))
        state_path = os.path.join(path, "training_state.pt")
        if os.path.exists(state_path):
            state = self.torch.load(state_path, map_location=self.device)
            self.optimizer.load_state_dict(state["optimizer"])
            self.scaler.load_state_dict(state["scaler"])
            self.n_updates = state["n_updates"]
