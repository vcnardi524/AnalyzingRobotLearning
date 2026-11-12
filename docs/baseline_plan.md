# Plan: LLM-in-MiniGrid baseline (built so GRPO can be added later)

## Context
`baseline.md` asks for a small, reliable baseline. A pretrained LLM gets a natural-language instruction and MiniGrid's partial observation, and acts as the policy one step at a time until the episode ends. Every trajectory gets recorded with enough detail (exact context, raw output, token IDs, logprobs, rewards) to feed GRPO later. No training, GRPO, or representation analysis yet.

The repo is empty apart from `README.md` and `baseline.md`, so everything below is new code.

**What I found in the environment:**
- Login node `pod.cnsi.ucsb.edu`: no GPU. SLURM `gpu` partition has V100 nodes (`gpu:v100:4`). V100s support fp16 only, no bf16.
- Base conda env: Python 3.11, torch 2.5.1+cu118, transformers 5.5.4, accelerate. **minigrid, gymnasium and vllm are not installed.** PyPI has minigrid 3.2.0.
- HF cache: Qwen2.5-7B-Instruct (complete). The Llama-3.1-8B entry is an empty stub.

**Decisions (confirmed with you):**
- Model: **Qwen/Qwen2.5-1.5B-Instruct**.
- Output: **action-only JSON by default**, plus a **`--reasoning` toggle for chain of thought**.
- Invalid output: **retry with a correction note, up to 2 retries, then `invalid_termination`**.
- Inference: **vLLM as the primary backend so K rollouts run fast**, with HF `transformers` as the fallback and the reference.

**CoT doesn't make GRPO harder.** GRPO with reasoning tokens is the standard setup (R1-style). Every generated token, thought plus action JSON, counts as a policy action, and its logprobs are recorded the same way. The costs are longer completions, more memory and slower rollouts, which is why it's a toggle. To keep contexts short and the input distribution stable, previous thoughts are **not** fed back into the history; only the previous actions are.

## Answers to baseline.md §10
1. **Environment:** `BabyAI-GoToRedBallNoDists-v0`. It is a single 8×8 room with one red ball and the mission "go to the red ball", which matches the doc's example. The env id is configurable, so `BabyAI-GoToObj-v0` (random object and color) is the next step up.
2. **Observation and actions (MiniGrid 3.x; I'll confirm with an inspection script right after install):**
   - `obs = {"image": uint8[7,7,3] (object_idx, color_idx, state), "direction": int 0–3 (0=E,1=S,2=W,3=N), "mission": str}`.
   - The image is egocentric and indexed `[x, y]`. The agent sits at `(3, 6)` facing "up". Cells the agent can't see have `object_idx == 0`.
   - Actions: `left=0, right=1, forward=2, pickup=3, drop=4, toggle=5, done=6`. Prompt names map 1:1: `TURN_LEFT, TURN_RIGHT, MOVE_FORWARD, PICKUP, DROP, TOGGLE, DONE`. All 7 are exposed by default; a config `allowed_actions` can narrow the list.
   - Success: the BabyAI verifier succeeds when the target is in the cell in front of the agent. Reward is `1 − 0.9·(steps/max_steps)`. Still to verify after install: the env's `max_steps` and whether `DONE` does anything in GoTo levels.
3. **Model and inference:** two interchangeable backends behind one batched `Policy` interface.
   - **`VLLMPolicy` (primary):**
     - `LLM(model, dtype="float16")` with `SamplingParams(n=1, seed=<per-request>, logprobs=0, temperature, top_p, max_tokens)`.
     - All active rollouts at a step are sent in a single `llm.generate([...])` call.
     - Each sampled token's logprob comes from `CompletionOutput.logprobs`. The vLLM logprob mode (raw vs processed) gets recorded in the config.
     - This also fits GRPO later: TRL's `GRPOTrainer` can use vLLM for generation.
   - **`HFPolicy` (fallback/reference):**
     - `AutoModelForCausalLM` in fp16 with batched `generate(..., output_logits=True)`.
     - Logprobs are computed as `log_softmax(logits/T)` for the sampled tokens.
     - Runs on CPU for debugging on the login node, and cross-checks vLLM's logprobs.
   - **V100 note:** Volta (SM 7.0) support in vLLM depends on the release: no FlashAttention-2, no bf16. **Pinned to `vllm==0.18.1`, which is known to work on these V100 nodes** (it's used in another project). HF batched generation stays as the fallback.
4. **Serialization** (deterministic, agent-visible information only, versioned as `ENCODER_VERSION = "v1"`):
   ```
   You are facing: east
   Cell in front of you: empty
   Visible objects:
   - red ball: 3 steps ahead, 1 step to your left
   Walls: 4 steps ahead; 2 steps to your left; 3 steps to your right
   ```
   - Objects: every visible cell that isn't empty or a wall, as `color type` (plus state for doors), with offsets `ahead = 6 − y` and `right = x − 3`. Sorted by (distance, ahead, right). If there are none, the line reads `Visible objects: none`.
   - Walls: distance to the first wall along the forward, left and right rays. If a ray hits nothing within view, it says `not visible`.
5. **Output schema:**
   - Default mode: `{"action": "<NAME>"}`, with `max_new_tokens≈16`.
   - `--reasoning` mode: the system prompt asks for brief reasoning inside `<think>…</think>`, followed by the JSON on the last line, with `max_new_tokens≈256`. Running out of tokens before the JSON counts as an invalid output.
   - Parsing (both modes): take the **last** `{...}` after any `</think>`, run `json.loads`, read the `action` key, upper-case it, and check it against `allowed_actions`. No fuzzy matching.
   - Each step records the thought text separately.
   - Each failure has a reason: `no_json | bad_json | missing_key | unknown_action | disallowed_action`.
   - On failure the env is not stepped. The model is re-prompted with a note saying its last output was invalid and why, up to 2 retries. After that the episode ends with `termination_reason="invalid_termination"`. Every attempt is logged.
6. **Loop:**
   - **Single episode:** `make env → reset(seed) → encode obs → build prompt (system rules + instruction + obs + last 10 actions) → policy.act → parse (with retries) → env.step → record → repeat`.
   - **Stopping:** the episode stops on `terminated`, `truncated`, or our own `max_steps` cap. Termination reasons: `success | env_terminated | env_truncated | step_limit | invalid_termination`.
   - **Success** means `terminated and reward > 0`, taken from the env and never from the model saying it's done.
   - **K rollouts (`run_group`):**
     - Build K separate env instances, all reset with the **same env seed**, so they start from the same task condition.
     - At each step, gather prompts from every still-active rollout (including any retries) into **one batched `policy.act_batch` call**. Finished rollouts drop out.
     - Each rollout gets its own sampling seed (`base_seed + k`), so the samples are independent but reproducible.
     - With K=1 this is the single-episode case, so there is only one code path.
   - The output is one trajectory per rollout, tagged with `group_id`. That is exactly the shape GRPO consumes later. No advantage computation yet.
7. **Trajectory fields:** everything in §7 of baseline.md is recordable. That includes **action token IDs and per-token logprobs**. These are computed from the raw logits as `log_softmax(logits / T)`, which is the logprob under the sampling distribution, and the untempered logprob is stored too. Prompt token IDs can be rebuilt exactly from the stored templated prompt text plus the tokenizer revision.

## Files to create (repo root, following baseline.md §9)
- `environments/minigrid_wrapper.py`: `MiniGridEnv(env_id, max_steps, **kwargs)`.
  - `reset(seed)` and `step(action_id)` return an `AgentObs` holding only image, direction and mission, plus reward/terminated/truncated.
  - A separate `debug_state()` (agent pos/dir, full grid encoding) is **logged only and never passed to the policy**.
- `environments/observation_encoder.py`: `encode(obs) -> str`, plus `ENCODER_VERSION` and a docstring describing the format.
- `policy/llm.py`:
  - A `Policy` protocol: `act_batch(list[messages], seeds) -> list[PolicyOutput]`. Each `PolicyOutput` holds `text, thought, prompt_text, prompt_token_ids, token_ids, logprobs, n_prompt_tokens, n_completion_tokens, latency_s`.
  - `VLLMPolicy` and `HFPolicy`, which share `GenConfig(temperature, top_p, max_new_tokens, reasoning)` and record the model's resolved snapshot hash.
  - `ScriptedPolicy` / `RandomPolicy` for tests that run without a GPU.
  - `build_messages(instruction, obs_text, history, allowed_actions, reasoning, correction=None)` and `PROMPT_VERSION`. The prompt is rendered with the tokenizer's chat template, so both backends see an identical `prompt_text`.
- `policy/action_parser.py`: `ACTION_NAMES` ↔ `minigrid.core.actions.Actions`, and `parse(text, allowed) -> ParseResult(ok, action_name, action_id, error)`.
- `evaluation/run_episode.py`: `run_group(env_factory, policy, env_seed, k, cfg) -> list[trajectory]`, `run_episode = run_group(k=1)`, and `save_episodes(path, trajs)` (appends to JSONL).
- `evaluation/metrics.py`: success rate, mean/median length, invalid-action rate (per step and per episode), counts of each termination reason, per-step and per-episode latency, and token usage.
- `experiments/baseline_go_to_object.py`: argparse CLI (`--backend vllm|hf --env-id --model-id --seeds 0-19 --k 1 --max-steps --temperature --top-p --reasoning --device --out runs/`).
  - Writes `runs/<timestamp>/config.json`, which holds model id and revision, generation config, dtype, env id, minigrid/gymnasium/torch/transformers versions, seeds, prompt and encoder versions, and git commit.
  - Also writes `episodes.jsonl` and `metrics.json`, and prints a summary.
  - Seeds `torch`, `random` and `numpy` per episode, so a given (seed, gen config) pair is reproducible. Running K episodes on one env seed with sampling on is the hook for GRPO groups later.
- `tests/test_baseline.py` (pytest, CPU, no LLM):
  - Encoder determinism: the same seed gives the same text.
  - Parser accept and reject cases.
  - The loop stops correctly on success, step limit and invalid termination, using scripted policies.
  - The trajectory file round-trips.
- `requirements.txt` (pinned after install), `.gitignore` (`runs/`, `.venv/`), and a README section covering setup, the observation format, the trajectory schema, and how to run on a GPU node.

Each episode is stored as one JSONL line: `{meta: {env_id, env_seed, group_id, rollout_idx, sample_seed, instruction, initial_debug_state}, steps: [{t, obs_text, messages, prompt_text, prompt_token_ids, attempts: [{raw_output, thought, token_ids, logprobs, parse_ok, parse_error}], action_name, action_id, reward, terminated, truncated, latency_s, prompt_tokens, completion_tokens}], summary: {success, termination_reason, length, total_reward, invalid_count, episode_latency_s}}`.

## Execution order
1. **Env setup:**
   - Create a project venv (`uv venv .venv --python 3.11`).
   - Install `vllm==0.18.1` (known to work on our V100s); it brings its own torch/CUDA build. Also install `transformers`, `accelerate`, `minigrid`, `gymnasium` and `pytest`, and pin the versions.
   - Download `Qwen/Qwen2.5-1.5B-Instruct` on the login node.
2. **Inspect the env and check vLLM on V100:**
   - CPU script: confirm the obs keys and shapes, the action enum, `max_steps`, the mission string, the success condition, and what `DONE` does.
   - `srun -p gpu --gres=gpu:1`: check the driver/CUDA version, load the 1.5B model in vLLM fp16, and generate with logprobs.
3. Implement the wrapper and encoder, then the parser, the policies (HF first, since it can be tested on CPU, then vLLM), the batched loop, metrics and the experiment script, then the tests.
4. Work on branch `baseline-victor` and commit only when you ask.

## Verification
- `pytest tests/` on the login node, all on CPU.
- CPU end-to-end smoke test on the login node: `python -m experiments.baseline_go_to_object --backend hf --device cpu --seeds 0 --max-steps 20`. Check that the trajectory JSONL contains prompts, raw outputs, token IDs and logprobs, and that the summary reports success, length, invalid count and latency.
- GPU runs (`srun -p gpu --gres=gpu:1`, `--backend vllm`):
  - 1 episode first.
  - Then the fixed eval: seeds 0–19, greedy, K=1, run both with and without `--reasoning`, saving `metrics.json`.
  - Then a group run: seed 0, K=8, temperature 1.0. Confirm the 8 rollouts start from the same initial state, differ in actions, and finish faster per rollout than K=1 run serially.
- Backend consistency: for one fixed prompt and its sampled completion, vLLM and HF logprobs agree to within fp16 tolerance.
- Reproducibility: run seed 0 twice with greedy decoding and confirm the trajectories are identical.

## Addendum: experiment versioning (added after the pilot runs)
Versioned experiments use the same layout as `RunTimeSystems/rust-ML-runtime/vllm_playground`:
- `./run.sh <name>` reads `configs/<name>.json`, and `slurms/resolve.py` validates it (unknown keys are errors).
- Each entry in `runs` becomes one Slurm job built from the template `slurms/_job.slurm`.
- Results go to `results/<name>[_<tag>]/<run>/` and are never overwritten. Each experiment keeps its config as `experiment.json`, and each run gets `git.txt` and `env.txt`. Every submission is appended to `configs/runs.tsv`.
- Configs so far: `baseline_v1` (the three baseline runs), `smoke` (quick GPU check) and `debug_random` (no-model pipeline check, `--local`).
- The pilot runs from before `run.sh` existed are kept in `results/_pilot/`.

## Addendum: observation format v2 (north-up grid)
The prose observation (§4 above, now `obs_format: "text"`) did most of the spatial reasoning for the model. The default is now `obs_format: "grid"`:
- The agent's 7×7 view, built only from `obs["image"]` and `obs["direction"]`, is drawn in MiniGrid's `pprint_grid` notation and rotated so north is up.
- The agent's cell shows its facing arrow, and `..` marks cells it can't see.
- `ENCODER_VERSION` is now v2 and `PROMPT_VERSION` v2. The prompt adds a symbol legend and clockwise/counterclockwise turn wording, and its CoT example is a neutral template instead of a sentence the model could copy.
- A test checks that every visible cell of the view matches the true map (`pprint_grid`) across 30 seeds with random movement.

## Addendum: prompt v3 (cell-code dictionary)
- The grid legend in the system prompt is now an explicit JSON dictionary of every 2-character code the map can show: 35 entries covering the arrows, empty floor, unseen cells, wall, open door, goal, lava, and balls/boxes/keys/closed doors/locked doors in each color.
- It's generated by `environments/observation_encoder.grid_legend()` from the encoder's own symbol table.
- A test checks that every code seen in GoToRedBallNoDists, GoToObj, GoToLocal and OpenDoor is in the dictionary.
- `PROMPT_VERSION` is now v3; the encoder is unchanged (v2).

## Addendum: jobs grouped by model
- Copying `vllm_playground` gave one Slurm job per run, all submitted at once, with each job loading its own vLLM engine. In one launch, two 7B jobs compiled the same Triton kernel into the shared `~/.triton` cache (BeeGFS) in the same second, and one crashed reading a half-written file.
- `run.sh` now groups runs that share a model engine into one job. The model loads once and the runs execute in order, with CoT, K, temperature, seeds and env changing per run. Different models are separate parallel jobs.
- Each job uses node-local compile caches (`TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `VLLM_CACHE_ROOT` under `/tmp`).
- A failing run writes `error.txt` and the job continues with the next run.

## Addendum: prompt v4 (view + action history)
- The history is now the previous (view, action) pairs, set with `history_format: "pairs"` (the default) and `history_len` (10). Each earlier step's full observation text is shown with the action taken from it, oldest first, before the current view.
- `history_format: "actions"` keeps the v3 action-names-only history, unchanged, for comparison.
- With a full window, prompts are ~1,140 tokens with the Qwen tokenizer, versus ~640 before.
- Update: the default is now the **full history** (`history_len: null`, meaning every previous step), not a 10-step window.
  - A window would drop information the agent needs later, such as where a door or key was seen more than N steps ago.
  - A 64-step episode reaches ~4,000 prompt tokens, so vLLM `max_model_len` is now 8,192 (a config `model` key). The models support 32,768.
  - Full history only ever grows, so vLLM's prefix cache covers almost all of each prompt.

## Addendum: code restructure (settings defined once)
- `experiments/baseline_go_to_object.py` became `runner/run.py`. Its CLI flags are now generated per section: `--model-*`, `--env-*`, and the run settings unprefixed (`--seeds --k --temperature --reasoning ...`). Older commands in this doc use the earlier flag names.
- `runner/config.py` (standard library only) defines every setting and its default once, as `ModelConfig`, `EnvConfig`, `RunConfig` and `SlurmConfig`. `slurms/resolve.py`, the runner, `EpisodeConfig`, `GenConfig` and the policies all take their defaults from it. Job specs now carry these settings as JSON instead of command-line arguments.
- A check confirmed that every run in every config resolves to the same settings as before. `tests/test_resolve.py` covers grouping, validation and the `run.sh` guards.
