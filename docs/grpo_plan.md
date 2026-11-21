# Plan: GRPO on top of the MiniGrid baseline

> **Superseded:** this was the original skeleton plan. The implemented system, every code change, and the results of the first experiment are documented in `docs/pickupdist_grpo.md`.

Status: **skeleton, nothing has been run.** Code lives in `training/`. The data-path pieces (advantages, samples, batching, loss) are written out fully and have CPU tests in `tests/test_grpo.py`. The learner and training loop are written but untested. The vLLM weight-sync path is a stub (`NotImplementedError`) until two small changes land in `policy/llm.py`.

## What one iteration does

```
collect      16 train seeds x K=8 rollouts with the current policy (evaluation/run_episode.run_group, unchanged)
advantages   per group (same seed, same iteration): A_i = (R_i - mean R) / std R; all-equal groups -> 0
samples      every model call in an episode becomes one sample: (prompt ids, completion ids, A_episode)
old logprobs recompute with the learner (vLLM's fp16 logprobs differ slightly); log the gap
update       clipped GRPO loss on completion tokens only, + KL to the frozen pretrained model
sync         save LoRA adapter -> vLLM generates with it next iteration (new LoRARequest id)
eval         every 10 iterations: greedy on seeds 0-19 (the baseline_v1 protocol)
```

| File | Role |
|---|---|
| `training/config.py` | `GRPOConfig`: every training setting + default, same `_opt` pattern as `runner/config.py` |
| `training/advantages.py` | episode reward, group-relative advantages |
| `training/samples.py` | trajectories (episodes.jsonl format) -> `StepSample`s |
| `training/loss.py` | left-padded collate, per-token logprobs (only last C+1 logits), GRPO loss |
| `training/learner.py` | HF model + LoRA, fp16 autocast + GradScaler, old-logprob recompute, update, checkpoints |
| `training/rollouts.py` | `collect` / `evaluate` reuse `run_group`; `LoRAVLLMPolicy` (stub) |
| `training/__main__.py` | the loop + output layout (was `training/train.py`) |
| `experiments/pickupdist_7b_grpo.json` | the training experiment (was `configs/grpo/`) |

## Design decisions (and why)

1. **Each model call is its own sequence.** The baseline is stateless: every step is a fresh prompt containing the history. Observations sit in the prompt and are never trained on, so the loss mask is just "completion tokens". There's no interleaved multi-turn masking.
2. **One advantage per episode, shared by all its steps.** The reward is sparse (BabyAI gives `1 - 0.9*steps/max_steps` on success, otherwise 0), so per-step credit assignment has nothing to work with. This is the standard choice for multi-turn GRPO.
3. **Groups = same env seed, same iteration.** `group_id = "it<N>_seed<S>"`, so groups never merge across iterations.
4. **Train seeds and eval seeds are disjoint.** Training draws fresh seeds from `[100000, 200000)` each iteration. Eval uses 0–19, the same seeds as `baseline_v1`, so the curve starts at the baseline number. The config rejects any overlap.
5. **Temperature 1, top-p 1 during training rollouts (enforced).** `policy/llm.py` stores raw logprobs, which equal the sampling distribution only at T=1, top-p=1.
6. **Recompute old logprobs with the learner.** vLLM and HF use different fp16 kernels. Using vLLM's numbers in the ratio adds a bias, and the logged gap doubles as a check that weight sync works.
7. **LoRA by default.** Reasons:
   - A 1.5B model plus vLLM fits on one V100.
   - The reference model for KL is the same network with the adapter off, so it costs no extra memory.
   - A checkpoint is tens of MB, so we can keep one every iteration for the representation analysis.
   - vLLM can load each new adapter without a restart.
8. **Weight sync through adapters on disk.** After each update the learner saves its adapter, and vLLM generates with a new `LoRARequest`. Pushing raw tensors into vLLM's worker processes is version-specific and fragile.
9. **Only the last C+1 logits are computed.** Sequences are left-padded so completions end together, and the forward pass uses `logits_to_keep`. Full logits for a 4k-token prompt would be about 2.4 GB per sample.
10. **Invalid outputs are dropped by default** (`invalid_attempts: "drop"`, since 2026-11-20): only outputs that parsed are trained on, including the valid retry after a malformed one. The old default, `"episode_advantage"`, trained malformed outputs with the episode's advantage. That pushes them down in failed episodes but **up** in successful ones, because a retry doesn't step the env, so the mistake costs no return. The four seed-0/seed-1 models were trained with `"episode_advantage"` (their `config.json` records it).

## Open questions for the team

- **LoRA vs full fine-tuning for the research question.** LoRA confines the weight update to a low-rank subspace. That may change *how* representations shift, which is exactly what we want to measure. Options: accept it and say so, compare against a full fine-tune of a smaller model, or rent a GPU with bf16 for full fine-tuning.
- **KL coefficient:** 0.04 (GRPO paper) or 0 (DAPO / Dr. GRPO, and much of recent practice). KL keeps the model near the pretrained one, which also limits representation change.
- **Advantage scaling:** dividing by the group std (GRPO) or not (Dr. GRPO). Dividing makes groups with low variance count more.
- **Loss aggregation:** `token_mean` vs `sequence_mean`. With action-only outputs (about 10 tokens each) the difference is small. With CoT it matters.
- **Reward:** BabyAI's time-discounted reward or plain 0/1 success.
- **Task / curriculum:** GoToRedBallNoDists may saturate quickly (the pilot already reached 0.5–0.8). For the analysis, a harder level (GoToObj, GoToLocal, or one with distractors) or a curriculum may say more. See `docs/vic-learning-log.md`.
- **Action-only vs CoT training.** CoT gives the RL much more to change (and to analyse), at about 10× the tokens.

## Cost estimate (to check on hardware)

One iteration is 16 seeds × 8 rollouts × roughly 20–60 steps, so about 2.5k–8k model calls. With `history_len: 16`, prompts are around 1.4k tokens, so one update pass processes several million prompt tokens with gradients on a V100. That is likely minutes per iteration. If it's too slow, the levers are:
- fewer seeds or a smaller K,
- a shorter history,
- subsampling steps from each episode,
- `ppo_epochs: 1` (already the default).

Full history (up to ~4k tokens) would be about 3× slower.

## What's needed before the first real run (in order)

1. `pip install peft` and pin it in `requirements.txt` (it must be compatible with transformers 4.57.6).
2. `python -m pytest tests/test_grpo.py` on CPU.
3. **`policy/llm.py`:** let `VLLMPolicy` take extra engine kwargs (`enable_lora`, `max_lora_rank`) and pass `lora_request` to `generate`. The default `None` keeps the baseline identical. Then implement `LoRAVLLMPolicy.__init__`.
4. **Check that vLLM 0.18.1 LoRA works on sm_70.** If it doesn't, the fallback is to merge the adapter into a copy of the weights and restart vLLM every N iterations.
5. **Memory check on one V100:**
   - vLLM at `gpu_memory_utilization` 0.3, plus the HF model with gradient checkpointing at `micro_batch_size` 2.
   - Tune `micro_batch_size` and `history_len`.
6. **Gradient sanity checks** on a handful of samples:
   - With `ppo_epochs=1`, the ratio is exactly 1.
   - `rollout_vs_learner_logprob_gap` is small (around 1e-2), both at iteration 0 and right after a sync.
   - The loss decreases when overfitting one fixed batch.
7. **Iteration-0 eval:** rerun the baseline with `history_len: 16` and check that the numbers match.
8. **Tiny run:** 2 seeds × K=4 for 3 iterations. Then the real `grpo_v0`.

## Integration (later)

- **Teach `slurms/resolve.py` and `run.sh` about the `grpo` section,** so training runs get the same versioning as baseline runs: `results/<name>/`, `git.txt`, `runs.tsv`, and never overwriting.
- **Resume support:** save optimizer + scaler state and the iteration number. Slurm time limits will kill long runs.
- **Batch across seeds:** generalise `run_group` to step all seeds × K rollouts together, which gives bigger vLLM batches.
- **Representation analysis:** load `checkpoints/iter_NNNN/` on top of the base model. Run fixed probe prompts (e.g. the eval seeds' step-0 prompts) and save hidden states per layer. This is a separate module and isn't started.
