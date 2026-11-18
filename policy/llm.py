"""LLM policies: render the prompt, call the model, return output + token metadata.

All policies share one batched interface::

    policy.act_batch(requests: list[PolicyRequest]) -> list[PolicyOutput]

so the episode loop can step K rollouts in lockstep and send all their prompts
to the model at once (that is what makes vLLM fast for K rollouts).

Logprobs: ``PolicyOutput.logprobs[i]`` is the log-probability of generated
token ``token_ids[i]`` under the model's *raw* next-token distribution
(log_softmax of the logits, no temperature / top-p). Both backends use this same
definition (vLLM ``logprobs_mode="raw_logprobs"``). With temperature 1 and
top_p 1 it equals the sampling distribution.
"""

from __future__ import annotations

import os
import random
import time
from dataclasses import asdict, dataclass
from typing import Callable, Protocol

from runner.config import ModelConfig, RunConfig

GREEDY_MAX_NEW_TOKENS = 16
REASONING_MAX_NEW_TOKENS = 256


@dataclass
class GenConfig:
    """Generation settings; defaults and docs come from runner/config.py RunConfig."""
    temperature: float = RunConfig.temperature
    top_p: float = RunConfig.top_p
    max_new_tokens: int | None = RunConfig.max_new_tokens  # None => picked from `reasoning`
    reasoning: bool = RunConfig.reasoning

    def resolved_max_new_tokens(self) -> int:
        if self.max_new_tokens is not None:
            return self.max_new_tokens
        return REASONING_MAX_NEW_TOKENS if self.reasoning else GREEDY_MAX_NEW_TOKENS


@dataclass
class PolicyRequest:
    messages: list[dict[str, str]]
    seed: int


@dataclass
class PolicyOutput:
    text: str
    prompt_text: str | None = None
    prompt_token_ids: list[int] | None = None
    token_ids: list[int] | None = None
    logprobs: list[float] | None = None
    finish_reason: str | None = None
    n_prompt_tokens: int | None = None
    n_completion_tokens: int | None = None
    latency_s: float = 0.0  # wall time of the batch call that produced this output
    batch_size: int = 1


class Policy(Protocol):
    def act_batch(self, requests: list[PolicyRequest]) -> list[PolicyOutput]: ...

    def describe(self) -> dict: ...


def resolve_model_revision(model_id: str, revision: str | None = None) -> tuple[str, str]:
    """Return (local snapshot path, commit hash), downloading if needed."""
    from huggingface_hub import snapshot_download

    if os.path.isdir(model_id):
        return model_id, "local"
    try:
        path = snapshot_download(model_id, revision=revision, local_files_only=True)
    except Exception:
        path = snapshot_download(model_id, revision=revision)
    return path, os.path.basename(os.path.normpath(path))


# --------------------------------------------------------------------------
# Test / debugging policies (no model)
# --------------------------------------------------------------------------
class ScriptedPolicy:
    """Returns texts from ``fn(request)``; useful for tests."""

    def __init__(self, fn: Callable[[PolicyRequest], str], name: str = "scripted"):
        self.fn, self.name = fn, name

    def act_batch(self, requests):
        return [PolicyOutput(text=self.fn(r)) for r in requests]

    def describe(self):
        return {"backend": self.name}


class RandomPolicy:
    def __init__(self, actions: tuple[str, ...]):
        self.actions = actions

    def act_batch(self, requests):
        return [
            PolicyOutput(text='{"action": "%s"}' % random.Random(r.seed).choice(self.actions))
            for r in requests
        ]

    def describe(self):
        return {"backend": "random", "actions": list(self.actions)}


# --------------------------------------------------------------------------
# Hugging Face transformers backend (fallback / reference; works on CPU)
# --------------------------------------------------------------------------
class HFPolicy:
    def __init__(self, model_id: str, gen: GenConfig, device: str = ModelConfig.device,
                 dtype: str = ModelConfig.dtype, revision: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model_id, self.gen, self.device, self.dtype = model_id, gen, device, dtype
        self.path, self.revision = resolve_model_revision(model_id, revision)
        if device == "cpu" and dtype == "float16":
            self.dtype = "float32"  # fp16 matmuls are slow/unsupported on CPU
        self.tokenizer = AutoTokenizer.from_pretrained(self.path)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.path, dtype=getattr(torch, self.dtype)).to(device).eval()
        self.eos_ids = self.model.generation_config.eos_token_id

    def render(self, messages) -> tuple[str, list[int]]:
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return text, self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def act_batch(self, requests):
        # One request at a time: gives exact per-request seeding and avoids
        # padding effects. HF is the reference backend; vLLM is the fast one.
        return [self._act_one(r) for r in requests]

    def _act_one(self, req: PolicyRequest) -> PolicyOutput:
        from transformers import GenerationConfig

        torch = self.torch
        prompt_text, prompt_ids = self.render(req.messages)
        input_ids = torch.tensor([prompt_ids], device=self.device)
        sample = self.gen.temperature > 0
        cfg = GenerationConfig(
            do_sample=sample,
            temperature=self.gen.temperature if sample else None,
            top_p=self.gen.top_p if sample else None,
            top_k=0 if sample else None,  # override Qwen's generation_config defaults
            repetition_penalty=1.0,
            max_new_tokens=self.gen.resolved_max_new_tokens(),
            eos_token_id=self.eos_ids,
            pad_token_id=self.tokenizer.pad_token_id,
            return_dict_in_generate=True,
            output_logits=True,
        )
        torch.manual_seed(req.seed)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                                      generation_config=cfg)
        latency = time.perf_counter() - t0
        gen_ids = out.sequences[0, len(prompt_ids):].tolist()
        logits = torch.stack(out.logits, dim=0)[:, 0, :].float()  # (n_gen, vocab), raw
        logprobs = torch.log_softmax(logits, dim=-1)
        lp = logprobs[torch.arange(len(gen_ids)), torch.tensor(gen_ids)].tolist()
        eos = set(self.eos_ids if isinstance(self.eos_ids, list) else [self.eos_ids])
        finish = "stop" if gen_ids and gen_ids[-1] in eos else "length"
        return PolicyOutput(
            text=self.tokenizer.decode(gen_ids, skip_special_tokens=True),
            prompt_text=prompt_text, prompt_token_ids=prompt_ids,
            token_ids=gen_ids, logprobs=lp, finish_reason=finish,
            n_prompt_tokens=len(prompt_ids), n_completion_tokens=len(gen_ids),
            latency_s=latency, batch_size=1,
        )

    def describe(self):
        return {"backend": "hf", "model_id": self.model_id, "model_revision": self.revision,
                "dtype": self.dtype, "device": self.device, "gen": asdict(self.gen),
                "logprobs_mode": "raw_logprobs"}


# --------------------------------------------------------------------------
# vLLM backend (primary; batched K-rollout generation on GPU)
# --------------------------------------------------------------------------
class VLLMPolicy:
    def __init__(self, model_id: str, gen: GenConfig, dtype: str = ModelConfig.dtype,
                 revision: str | None = None,
                 gpu_memory_utilization: float = ModelConfig.gpu_memory_utilization,
                 max_model_len: int = ModelConfig.max_model_len, seed: int = RunConfig.seed,
                 extra_engine_kwargs: dict | None = None):
        from vllm import LLM

        self.model_id, self.gen, self.dtype = model_id, gen, dtype
        self.path, self.revision = resolve_model_revision(model_id, revision)
        extra = dict(extra_engine_kwargs or {})  # e.g. enable_lora / max_lora_rank for GRPO training
        self.llm = LLM(model=self.path, dtype=dtype, seed=seed,
                       gpu_memory_utilization=gpu_memory_utilization,
                       max_model_len=max_model_len, logprobs_mode="raw_logprobs", **extra)
        self.tokenizer = self.llm.get_tokenizer()
        self.lora_request = None  # None = base weights (the baseline); training sets a LoRARequest
        self.engine_kwargs = {"gpu_memory_utilization": gpu_memory_utilization,
                              "max_model_len": max_model_len, "seed": seed, **extra}

    def render(self, messages) -> tuple[str, list[int]]:
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return text, self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def act_batch(self, requests):
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        rendered = [self.render(r.messages) for r in requests]
        sample = self.gen.temperature > 0
        params = [
            SamplingParams(
                n=1,
                temperature=self.gen.temperature if sample else 0.0,
                top_p=self.gen.top_p if sample else 1.0,
                top_k=0, repetition_penalty=1.0,
                max_tokens=self.gen.resolved_max_new_tokens(),
                seed=r.seed, logprobs=0,
            )
            for r in requests
        ]
        t0 = time.perf_counter()
        results = self.llm.generate([TokensPrompt(prompt_token_ids=ids) for _, ids in rendered],
                                    params, use_tqdm=False, lora_request=self.lora_request)
        latency = time.perf_counter() - t0
        outs = []
        for (text, ids), res in zip(rendered, results):
            c = res.outputs[0]
            token_ids = list(c.token_ids)
            lp = [step[tok].logprob for step, tok in zip(c.logprobs, token_ids)] if c.logprobs else None
            outs.append(PolicyOutput(
                text=c.text, prompt_text=text, prompt_token_ids=ids,
                token_ids=token_ids, logprobs=lp, finish_reason=c.finish_reason,
                n_prompt_tokens=len(ids), n_completion_tokens=len(token_ids),
                latency_s=latency, batch_size=len(requests),
            ))
        return outs

    def describe(self):
        import vllm

        return {"backend": "vllm", "vllm_version": vllm.__version__, "model_id": self.model_id,
                "model_revision": self.revision, "dtype": self.dtype, "gen": asdict(self.gen),
                "logprobs_mode": "raw_logprobs", **self.engine_kwargs,
                "lora": None if self.lora_request is None else self.lora_request.lora_path}
