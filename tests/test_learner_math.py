"""CPU check of the training forward pass on a tiny random Qwen2: left padding + explicit position ids
+ logits_to_keep must give exactly the logprobs of an unpadded, full forward pass. If this is wrong,
every GRPO update is silently wrong."""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from training.loss import collate, grpo_loss, token_logprobs  # noqa: E402
from training.samples import StepSample  # noqa: E402


def tiny_qwen():
    cfg = transformers.Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    torch.manual_seed(0)
    return transformers.Qwen2ForCausalLM(cfg).eval()


def reference_logprobs(model, prompt, completion):
    ids = torch.tensor([prompt + completion])
    with torch.no_grad():
        logits = model(input_ids=ids).logits[0].float()
    lp = torch.log_softmax(logits, -1)
    return [lp[len(prompt) - 1 + j, tok].item() for j, tok in enumerate(completion)]


def test_padded_window_logprobs_match_unpadded_forward():
    model = tiny_qwen()
    samples = [StepSample([5, 6, 7, 8, 9, 10], [11, 12], 1.0, None, None, "g", 0, 0, 0, True),
               StepSample([20, 21], [22, 23, 24, 25], -1.0, None, None, "g", 1, 0, 0, True),
               StepSample([30, 31, 32, 33], [34], 0.5, None, None, "g", 2, 0, 0, True)]
    batch = collate(samples, pad_id=0)
    with torch.no_grad():
        lp = token_logprobs(model, batch)
    C = lp.shape[1]
    for i, s in enumerate(samples):
        ours = lp[i, C - s.n_completion:].tolist()
        assert ours == pytest.approx(reference_logprobs(model, s.prompt_token_ids, s.completion_token_ids), abs=1e-5)


def test_gradient_flows_only_through_completion_tokens():
    model = tiny_qwen().train()
    s = StepSample([5, 6, 7], [8, 9], 1.0, None, None, "g", 0, 0, 0, True)
    batch = collate([s], pad_id=0)
    with torch.no_grad():
        batch["old_logprobs"] = token_logprobs(model, batch).detach()
    lp = token_logprobs(model, batch)
    loss, _ = grpo_loss(lp, batch["old_logprobs"], batch["advantages"], batch["completion_mask"], 0.2)
    loss.backward()
    # positive advantage at ratio 1: loss = -mean(ratio) -> one gradient step must raise the logprob
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                p -= 0.5 * p.grad
        after = token_logprobs(model, batch)
    m = batch["completion_mask"].bool()
    assert after[m].sum() > batch["old_logprobs"][m].sum()
