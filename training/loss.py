"""Batching, per-token logprobs and the GRPO loss (torch).

Shapes: B = micro-batch size, C = longest completion in the batch, V = vocab size.

Sequences are LEFT-padded so every completion ends at the last position. The model then only needs
logits for the last C+1 positions (``logits_to_keep``) instead of all ~4k prompt positions. That
matters: full logits for a 4k-token prompt are 4k x 152k floats (~2.4 GB) per sample.
"""

from __future__ import annotations

from training.samples import StepSample


def collate(samples: list[StepSample], pad_id: int):
    """Left-pad prompt+completion. Returns a dict of CPU tensors.

    input_ids, attention_mask, position_ids: (B, L)
    completion_mask, old_logprobs: (B, C), aligned with the LAST C tokens of each row.
    advantages, weights: (B,)  (weights: loss weight per sample, 1 unless cap_samples subsampled)
    """
    import torch

    seqs = [s.prompt_token_ids + s.completion_token_ids for s in samples]
    B, L = len(samples), max(len(x) for x in seqs)
    C = max(s.n_completion for s in samples)
    input_ids = torch.full((B, L), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((B, L), dtype=torch.long)
    completion_mask = torch.zeros((B, C), dtype=torch.float32)
    old_logprobs = torch.zeros((B, C), dtype=torch.float32)
    for i, (seq, s) in enumerate(zip(seqs, samples)):
        n, c = len(seq), s.n_completion
        input_ids[i, L - n:] = torch.tensor(seq, dtype=torch.long)
        attention_mask[i, L - n:] = 1
        completion_mask[i, C - c:] = 1.0
        if s.old_logprobs is not None:
            old_logprobs[i, C - c:] = torch.tensor(s.old_logprobs, dtype=torch.float32)
    # HF does not derive positions from the attention mask outside generate(), so left padding
    # needs explicit position ids, or every real token would be shifted by the pad length.
    position_ids = (attention_mask.cumsum(1) - 1).clamp(min=0)
    return {
        "input_ids": input_ids, "attention_mask": attention_mask, "position_ids": position_ids,
        "completion_mask": completion_mask, "old_logprobs": old_logprobs,
        "advantages": torch.tensor([s.advantage for s in samples], dtype=torch.float32),
        "weights": torch.tensor([s.weight for s in samples], dtype=torch.float32),
    }


def token_logprobs(model, batch):
    """(B, C) log-probability of each of the last C tokens under ``model`` (raw, no temperature).

    Matches the definition of PolicyOutput.logprobs in policy/llm.py. Positions where
    completion_mask == 0 hold prompt/pad tokens and are ignored by the loss.
    """
    import torch

    C = batch["completion_mask"].shape[1]
    out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                position_ids=batch["position_ids"], logits_to_keep=C + 1, use_cache=False)
    logits = out.logits[:, :-1, :].float()        # position j predicts token j+1 -> the last C tokens
    targets = batch["input_ids"][:, -C:]
    picked = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return picked - torch.logsumexp(logits, dim=-1)


def grpo_loss(logprobs, old_logprobs, advantages, mask, clip_eps: float, ref_logprobs=None,
              kl_coef: float = 0.0, aggregation: str = "token_mean", normalizer: float | None = None,
              weights=None):
    """Clipped GRPO objective (to minimise) plus stats.

    per token:  -min(ratio * A, clip(ratio, 1-eps, 1+eps) * A) + kl_coef * KL_k3(pi || ref)
    with ratio = exp(logprob - old_logprob) and KL_k3 = exp(ref - pi) - (ref - pi) - 1 (>= 0),
    the estimator used in the GRPO paper.

    weights: (B,) per-sample loss weights (cap_samples); a sample of weight w counts like w copies of
    it. None = all 1.

    normalizer: when a minibatch is split into micro-batches with gradient accumulation, pass the
    minibatch-wide total so the summed gradients equal one big batch:
      token_mean     -> total (weighted) number of completion tokens in the minibatch
      sequence_mean  -> total (weighted) number of sequences in the minibatch
    None means "this micro-batch only".
    """
    import torch

    adv = advantages.unsqueeze(1)
    ratio = torch.exp(logprobs - old_logprobs)
    surrogate = torch.minimum(ratio * adv, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv)
    per_token = -surrogate
    kl = torch.zeros_like(logprobs)
    if ref_logprobs is not None and kl_coef > 0:
        d = ref_logprobs - logprobs
        kl = torch.exp(d) - d - 1
        per_token = per_token + kl_coef * kl
    w = torch.ones(mask.shape[0], dtype=mask.dtype, device=mask.device) if weights is None else weights.to(mask.dtype)

    if aggregation == "token_mean":
        total = (per_token * mask * w.unsqueeze(1)).sum()
        loss = total / (normalizer if normalizer is not None else (mask * w.unsqueeze(1)).sum().clamp(min=1e-8))
    elif aggregation == "sequence_mean":
        per_seq = (per_token * mask).sum(1) / mask.sum(1).clamp(min=1)
        loss = (per_seq * w).sum() / (normalizer if normalizer is not None else w.sum().clamp(min=1e-8))
    else:
        raise ValueError(f"unknown aggregation {aggregation!r}")

    with torch.no_grad():
        n = mask.sum().clamp(min=1)
        clipped = ((ratio - 1).abs() > clip_eps).float()
        stats = {
            "ratio_mean": ((ratio * mask).sum() / n).item(),
            "clip_frac": ((clipped * mask).sum() / n).item(),
            "kl_mean": ((kl * mask).sum() / n).item(),
        }
    return loss, stats
