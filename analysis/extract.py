"""Hidden states at the LAST prompt token (where the model decides its action) for every layer.

One base model is loaded once. Each GRPO checkpoint is a LoRA adapter loaded on top with peft, and the
base model's states come from the same object with the adapter disabled. Prompts are rendered with the
tokenizer's chat template exactly as in training (policy/llm.py render), left-padded, with explicit
position ids.
"""

from __future__ import annotations

import numpy as np


def load_base(model_id: str, dtype: str = "bfloat16", device: str = "cuda"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from policy.llm import resolve_model_revision

    path, revision = resolve_model_revision(model_id)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=getattr(torch, dtype)).to(device).eval()
    return model, tok, revision


def render(tok, messages) -> list[int]:
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tok(text, add_special_tokens=False)["input_ids"]


def last_token_states(model, tok, states: list[dict], batch_size: int = 16, device: str = "cuda") -> np.ndarray:
    """(N, n_layers + 1, hidden) float16: embeddings + every transformer layer, at the last prompt token."""
    import torch

    ids = [render(tok, s["messages"]) for s in states]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))  # length-sorted batches: little padding
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    out = None
    with torch.no_grad():
        for b in range(0, len(order), batch_size):
            idx = order[b:b + batch_size]
            L = max(len(ids[i]) for i in idx)
            input_ids = torch.full((len(idx), L), pad, dtype=torch.long)
            attn = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx):
                input_ids[r, L - len(ids[i]):] = torch.tensor(ids[i])
                attn[r, L - len(ids[i]):] = 1
            pos = (attn.cumsum(1) - 1).clamp(min=0)
            res = model(input_ids=input_ids.to(device), attention_mask=attn.to(device), position_ids=pos.to(device),
                        output_hidden_states=True, use_cache=False, logits_to_keep=1)
            h = torch.stack([hs[:, -1, :] for hs in res.hidden_states], dim=1).to(torch.float16).cpu().numpy()
            if out is None:
                out = np.zeros((len(ids), h.shape[1], h.shape[2]), dtype=np.float16)
            out[idx] = h
    return out


def with_adapters(model, adapters: dict[str, str]):
    """Wrap the base model with peft and load every adapter (name -> checkpoint dir)."""
    from peft import PeftModel

    names = list(adapters)
    pm = PeftModel.from_pretrained(model, adapters[names[0]], adapter_name=names[0])
    for n in names[1:]:
        pm.load_adapter(adapters[n], adapter_name=n)
    return pm.eval()
