# GRPO on BabyAI PickupDist: two dense rewards, Qwen2.5-7B

This document covers the GRPO work on the `salaar` branch: what was built, every change to the existing baseline code, how to run it on the styx cluster, and the results of the first experiment.

**Summary.** We fine-tuned Qwen2.5-7B-Instruct with GRPO (plus GiGPO step-level advantages) on fully observed BabyAI PickupDist, twice. The two runs are identical except for the dense reward: one rewards **spatial progress** toward the target, the other rewards **engaging the right object** by color/type. Both runs raised greedy success on 50 held-out seeds from **22% to about 85%**, and the two models ended up with visibly different behavior. Each run saved 12 LoRA checkpoints for the representation analysis, which is the next step and has not been built yet.

---

## 1. Results

### 1.1 Zero-shot baselines: which observation format?

Before training we measured the untrained 7B model. The first format, an ASCII map of the room, failed completely, so we switched to a text description.

| Observation | Greedy success (50 eval seeds) | Sampled success, T=1 (8 seeds × 8) | Groups with mixed success | Avg. episode length (greedy) |
|---|---|---|---|---|
| `full_grid` (ASCII map) | **0%** | 0% | 0/8 | 49 (always times out) |
| `full_text` (text description) | **20%** | **67%** on these 8 rooms (**46%** averaged over the first rollouts of all 18 later runs; range 23–83%) | 3/8 | 40 |

- **With the map, 94% of steps were `MOVE_FORWARD` into a wall or object.** The agent didn't move, so without history the prompt stayed identical and the model repeated the same move until the episode timed out. The model could not read its own position or what was in front of it from the 2-character grid.
- **We tested four formats on a small sample** (30 greedy seeds plus 4 sampled groups of 8):

  | Format | Sampled success |
  |---|---|
  | grid only | 0% |
  | text only | **75%** |
  | grid + text | 38% |
  | grid + text + a rule about bumping | 63% |

  Text alone was best; adding the grid made things worse. All training runs use `full_text`.
- **Trade-off:** the text format gives each object's offset relative to the agent, so it does part of the spatial reasoning for the model.

### 1.2 Pilots

| Pilot | Observation | Outcome |
|---|---|---|
| v1, 2 iterations | `full_grid` | **Collapse.** After one update the policy chose `MOVE_FORWARD` 100% of the time. All 8 groups had zero signal and success stayed at 0%. The few random turns tended to increase distance to the target, so the distance reward penalized turning. |
| v2, 6 iterations | `full_text` | **Learned.** Greedy eval went 10% → 30% → 45% (20 seeds) and sampled success 30% → 78%, in 20 minutes. No collapse. |

The pilots also confirmed that the machinery works on the GPU:
- vLLM with LoRA runs on a MIG slice.
- vLLM and the learner fit together in a 71 GB slice (about 48 GB used).
- Weight sync is accurate: the vLLM-vs-learner logprob gap averaged about 0.003.

### 1.3 Main runs

Greedy success on eval seeds 0–49 (training never uses these seeds):

| Iteration | 0 | 1 | 2 | 4 | 8 | 12 | 16 | 24 | 32 | 48 | 64 | 80 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **distance** | 22% | 26 | 24 | 16 | 52 | 76 | 76 | 84 | 82 | 86 | **88** | 86 |
| **semantic** | 22% | 26 | 24 | 40 | 48 | 60 | 72 | 76 | **86** | 84 | 86 | 82 |

| | distance | semantic |
|---|---|---|
| Wall time (80 iterations) | 1.96 h (88 s/iteration) | 1.08 h (49 s/iteration) |
| First iteration with ≥ 90% *training* success | 12 | 12 |
| Iterations with nothing to train on | 6 | 15 |
| Final greedy episode length | 11.5 steps | **8.3 steps** |
| Final greedy actions (50 episodes) | 408 turns, 123 forward, 43 pickups | 211 turns, 165 forward, 41 pickups |
| Max rollout-vs-learner logprob gap (per-iteration mean) | 0.010 | 0.007 |

**What the main runs show:**
- **Both models learned the task:** 22% → about 85% greedy success. They plateaued around iteration 24–32.
- **The two rewards produced different behavior.** The distance model turns about twice as much, and its episodes are 40% longer. That's a first sign the two models differ in more than their reward totals.
- **Learning signal ran out after the plateau.** Most groups became all-success, and many iterations had little or nothing to train on (but never 3 in a row, so the automatic stop never triggered). The late checkpoints (48, 64, 80) mostly show **drift after convergence**, not learning. Keep that in mind when interpreting them.
- **Caveat:** each number comes from one run with one seed. The eval uses 50 seeds, so success rates carry roughly ±6 points of noise.

### 1.4 Where the results are
Results are **not in git**: `results/` is gitignored and each run is about 9.6 GB. On styx:

| Path | Contents |
|---|---|
| `results/pickupdist_7b_baseline/`, `results/pickupdist_7b_text_baseline/` | the zero-shot baselines |
| `results/grpo/pickupdist_7b_pilot/`, `results/grpo/pickupdist_7b_pilot_text/` | the two pilots |
| `results/grpo/pickupdist_7b_distance/`, `results/grpo/pickupdist_7b_semantic/` | the main runs |

Each GRPO run folder contains:
- `config.json`, `config_file.json`, `git.txt` and `env_<job>.txt`;
- `metrics.jsonl`: one line per iteration;
- `rollouts/iter_NNNN.jsonl`: every training trajectory, with prompts, outputs, token IDs, logprobs and per-step reward terms;
- `eval/iter_NNNN.jsonl`: the greedy eval trajectories;
- `checkpoints/iter_NNNN/`: LoRA adapters for the analysis;
- `checkpoints/latest/`: the adapter plus optimizer state, for resuming;
- `DONE`, written when the run finished.

---

## 2. The experiment setup

| | |
|---|---|
| Task | `BabyAI-PickupDist-v0`: a 7×7 room (walls included) with 5 objects (balls, boxes, keys). The mission names one by type, color or both, e.g. "pick up a key" or "pick up the green object". A wrong pickup does not end the episode. The env limit is 49 steps. Success reward: `1 − 0.9 · steps/49`. |
| Observation | `full_text`: the agent's column, row and facing direction; the cell directly in front; what the agent carries; every object with its absolute position and its offset relative to the agent. **No history** (`history_format: none`); the state is fully visible. Prompts are about 560 tokens. |
| Actions | `TURN_LEFT, TURN_RIGHT, MOVE_FORWARD, PICKUP, DROP`, as action-only JSON (no chain of thought) |
| Model | Qwen2.5-7B-Instruct, bf16. LoRA rank 64, alpha 128, on `q,k,v,o,gate,up,down` projections. |
| Algorithm | GRPO + GiGPO. 8 env seeds × K=8 rollouts per iteration, T=1, lr 2e-5, 1 epoch per iteration, ratio clip 0.2, **no KL penalty**, token-mean loss |
| Eval | greedy, seeds 0–49, at every checkpoint iteration (training seeds are 100000+) |
| Checkpoints | iterations 0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 80. Iteration 0 is the untrained adapter, i.e. the pretrained model. |
| Hardware | one `h200-3g.71gb` MIG slice per run, shared by vLLM (35%) and the HF learner. The runs ran one after the other. |

### 2.1 The two dense rewards (`training/rewards.py`)
Both keep the env's sparse success reward, so both models learn the same task. Only the dense part differs.

**`distance`: spatial, potential-based shaping.**
- Let d(s) be the exact number of actions (turns and moves, found by BFS over position and direction) until the agent faces the nearest object that matches the mission.
- Φ(s) = −d(s)/d(s₀), and Φ = 0 at success.
- Each step earns `0.5 · (Φ(s′) − Φ(s))`.

Every step closer is rewarded and every step away is penalized, whatever the object is. Potential-based shaping leaves the optimal policy unchanged (Ng et al., 1999). A successful episode earns +0.5 in total from shaping.

**`semantic`: object identity.** Event rewards; distance plays no part.

| Event | Reward |
|---|---|
| First time facing an object that matches the mission | +0.3 |
| First time facing an object that matches one of two named attributes | +0.1 |
| First time facing any other object | 0 |
| Picking up a wrong object | −0.15 if it matches one attribute, −0.3 otherwise |
| Dropping a wrong object | +0.15 |

"Facing" bonuses are paid once per object per episode, and the drop reward is smaller than the pickup penalty, so no reward loop can be exploited.

**Hypothesis for the analysis:** the distance model should encode geometry more strongly (distance and direction to the target). The semantic model should encode attribute matching more strongly (whether an object fits the mission).

### 2.2 Why GiGPO
Plain GRPO gives every step of an episode the same advantage, so a dense reward only changes the episode total. GiGPO (Feng et al., 2025) adds a step-level term:

```
A(i,t) = A_episode(i) + 1.0 · A_step(i,t)
A_episode : (R_i − mean R) / std R over the K rollouts of the group   (R = env + shaping reward, undiscounted)
A_step    : same normalisation of the discounted return-to-go (γ = 0.95), but only among steps taken
            from the IDENTICAL state within the group ("anchor state", keyed by the observation text)
```

With full observation, no history and one env seed per group, identical states recur exactly. All rollouts start in the same state, and paths cross. So the dense reward gives credit to individual decisions. A state seen only once gets `A_step = 0`.

---

## 3. What was implemented

### 3.1 One training iteration
```
collect      8 train seeds x K=8 rollouts, all stepped together; one batched vLLM call per step
             (evaluation/run_episode.run_groups; env = training/rewards.ShapedEnv, logs per-step shaping)
advantages   GiGPO (training/advantages.gigpo_advantages)
samples      one sample per model call: (prompt token ids, completion token ids, advantage)
             (training/samples.build_samples; zero-advantage samples dropped)
old logprobs recomputed with the learner, because vLLM's numerics differ slightly; the gap is logged as a weight-sync check
update       clipped GRPO loss on completion tokens only (training/loss.grpo_loss), LoRA, bf16 autocast
sync         save adapter -> vLLM generates with it next iteration (new LoRARequest id)
checkpoint   at schedule iterations: keep adapter + greedy eval on seeds 0-49
```

### 3.2 New package `training/`
| File | What it does |
|---|---|
| `config.py` | `GRPOConfig`: every training setting with its default and help text, validated like `runner/config.py` (unknown keys and wrong types are errors). `check_run` / `check_slurm` hold the cross-section rules (e.g. GiGPO requires full observation with no history; one GPU), which `slurms/resolve.py` applies to every run of a training experiment. |
| `rewards.py` | `ShapedEnv`: a `MiniGridEnv` subclass that computes the `distance` or `semantic` shaping from the true env state and returns it in `StepResult.info`. Rewards are never shown to the policy. |
| `advantages.py` | `group_advantages`; `assign_advantages` (episode-level GRPO); `gigpo_advantages` (episode + step level); `returns_to_go`; `step_rewards` (env + shaping) |
| `samples.py` | `StepSample` and `build_samples`. Each model call is its own sequence: the prompt holds observation and history, the completion is the action. Retries of a step share that step's advantage. Invalid outputs are dropped by default (`invalid_attempts`; until 2026-11-20 they were trained on with the step's advantage). |
| `loss.py` | `collate` left-pads so completions end together; `token_logprobs` asks the model for only the last C+1 logits (`logits_to_keep`), with explicit position IDs for left padding; `grpo_loss` is the clipped objective with optional k3 KL, token- or sequence-mean, and a minibatch-wide normalizer for gradient accumulation. |
| `learner.py` | `Learner`: HF model + peft LoRA (adapters in fp32), autocast in the model dtype (a GradScaler only for fp16), AdamW, gradient checkpointing. `fill_old_logprobs`, `update`, `save_checkpoint` (adapter + atomic optimizer state), `load_checkpoint` (resume). |
| `rollouts.py` | `LoRAVLLMPolicy`: vLLM with `enable_lora`; `load_adapter` switches generation to a new adapter. `collect` (training rollouts) and `evaluate` (greedy eval). |
| `__main__.py` | The task entry point (was `train.py`): the loop, output layout, resume, a time budget that stops cleanly and resumably (exit 3), and a no-signal stop (exit 4 after 3 iterations in a row with nothing to train on). vLLM starts before the learner so it sizes its memory pool correctly. |

### 3.3 Launching on styx: `run.sh` + `slurms/`
Training originally had its own launcher (`train.sh`, `slurms/resolve_train.py`, `slurms/_train.slurm`). On 2026-11-20 it was folded into the one launcher every task uses (see docs/running_experiments.md):

| File | What it does |
|---|---|
| `run.sh` | `./run.sh pickupdist_7b_grpo [--only RUN] [--tag T] [--after JOB \| --after-any JOB] [--dry-run] [--resume]`. One job (one typed GPU) per training run. Records `git.txt` and appends to `experiments/runs.tsv`. `--after-any` starts a job when another ends regardless of outcome, so runs can go back to back. |
| `slurms/resolve.py` | Validates the experiment on the login node (standard library only): the cluster rules in `runner/config.py` (on styx a typed GPU, no `--mem`) plus `training/config.py`'s checks (exactly one GPU, a time limit longer than the 30-minute stop margin). Writes each run's time budget (limit minus 30 minutes) into the job spec, and the minimum GPU memory to expect. |
| `slurms/_job.slurm` | The one job template: offline HF, per-job compile caches under `/tmp` removed on exit, thread pools capped to the requested CPUs, GPU preflight, then `python -m runner.run --spec ...`, which records `run_info.json` and runs `training/__main__.py`. |
| `slurms/gpu_preflight.py` | Stops the job unless exactly the requested number of CUDA devices is visible, each has at least 90% of the nominal memory (GRES sizes are in GB, torch reports GiB), and at least 90% of each is free. |

**Safety rules for the shared node,** all enforced in code:
- typed GPU, never `--mem`, finite `--time`;
- `sbatch --test-only` must accept the exact request before anything is written or queued;
- weights must already be cached;
- results are never overwritten;
- thread caps, because styx doesn't constrain CPU cores;
- clean stop before the time limit;
- automatic stop when there's no learning signal.

Slurm isolates GPUs per job (`ConstrainDevices=yes`).

### 3.4 Changes to existing baseline code
All of these are backward compatible: existing configs, prompts and results reproduce unchanged, and tests check this.

| File | Change |
|---|---|
| `environments/minigrid_wrapper.py` | `MiniGridEnv(full_obs=True)` returns the whole grid, with the agent encoded as in MiniGrid's FullyObsWrapper, plus `AgentObs.carrying`. `StepResult.info` carries per-step extras such as shaping terms. The default (partial view) is unchanged. |
| `environments/observation_encoder.py` | New formats `full_grid` (whole room as a map) and `full_text` (whole room as a list). `ENCODER_VERSION` v2 → v4; `grid` and `text` are unchanged. |
| `policy/prompt.py` | Full-observation wording, `history_format: "none"`, prompts for `full_text` and `full_grid`. `PROMPT_VERSION` v4 → v6. The v4 grid/pairs prompt is byte-identical (tested). |
| `policy/llm.py` | `VLLMPolicy(extra_engine_kwargs=...)`, e.g. `enable_lora`. `self.lora_request` is passed to `generate`; `None` means the base model, as before. |
| `evaluation/run_episode.py` | `run_groups`: several env seeds × K rollouts in one lockstep loop, so all prompts go in one vLLM batch. `run_group` is now a wrapper around it, with the same results (tested). Steps record `info` when present. |
| `runner/config.py` | `OBS_FORMATS` adds `full_grid` and `full_text`; `HISTORY_FORMATS` adds `none`; new `FULL_OBS_FORMATS`. `SlurmConfig` gets `gpu_type` (typed GRES), and `mem` may be `null` (omit `--mem`). |
| `runner/run.py` | Creates full-observation envs for full formats. (This code now lives in `evaluation/__main__.py`; `runner/run.py` became the one run file for every task.) |
| `run.sh`, `slurms/resolve.py` | Typed GPU requests (`--gres=gpu:<type>:N`), `--mem` only when set, `sbatch --test-only` before anything is written. |
| `slurms/_job.slurm` | `nvidia-smi` is informational only (a MIG UUID could otherwise abort the job under `set -e`); thread caps. |
| `requirements.txt` | adds `peft==0.21.3` |

### 3.5 Experiments
| Experiment | Purpose |
|---|---|
| `experiments/pickupdist_7b_baseline.json` | zero-shot 7B with `full_grid` (task `evaluation`) |
| `experiments/pickupdist_7b_text_baseline.json` | zero-shot 7B with `full_text` (task `evaluation`) |
| `experiments/tests/pickupdist_7b_grpo_pilot.json` | 6-iteration pilot (run v1 used `full_grid` and 2 iterations; see the git history) |
| `experiments/pickupdist_7b_grpo.json` | the main runs: `distance` (coef 0.5), `semantic` (coef 1.0), and their seed-1 replicates |

These were `configs/grpo/pickupdist_7b_{pilot,distance,semantic}[_seed1].json` until 2026-11-20. The four main runs differ only in `shaping`, `shaping_coef` and `seed`; a test enforces this.

### 3.6 Tests (all CPU, `python -m pytest`, 92 tests)
| File | Covers |
|---|---|
| `tests/test_grpo.py` | advantages, samples, config validation, collate alignment, loss values (clipping, KL) |
| `tests/test_pickupdist.py` | `full_grid` equals MiniGrid's true map; `full_text` lists exactly the true objects, front cell and position; prompts (v4 unchanged); distance shaping sums to exactly +1 on a BFS-optimal path; semantic events and the paid-once rule; GiGPO credit and group separation; `run_groups` equals `run_group`; launcher safety refusals and time budget |
| `tests/test_learner_math.py` | on a tiny random Qwen2: the left-padded `logits_to_keep` forward pass gives exactly the logprobs of an unpadded full pass, and a gradient step with positive advantage raises them |

---

## 4. How to run

```bash
# one-time setup (styx login node has internet; jobs run offline)
uv venv .venv --python 3.11 && source .venv/bin/activate && uv pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-7B-Instruct')"
python -m pytest                                        # CPU tests

./run.sh pickupdist_7b_text_baseline                    # zero-shot baseline (1g.35gb slice, minutes)
./run.sh pickupdist_7b_grpo_pilot --dry-run             # validate + show the sbatch command, submit nothing
./run.sh pickupdist_7b_grpo --only distance             # ~2 h -> results/pickupdist_7b_grpo/distance/
./run.sh pickupdist_7b_grpo --only semantic --after-any <job id>   # starts when the first job ends
./run.sh pickupdist_7b_grpo --only distance --resume    # if a run stopped on its time budget
grep '^iter' results/pickupdist_7b_grpo/_jobs/job0_distance_*/slurm-*.out | tail   # progress: success, return, zero-signal groups, loss, EVAL
```

The four models in the results above were trained with the old `train.sh` and live in `results/grpo/pickupdist_7b_<run>/`.

**styx notes** (encoded in `CLUSTERS` in `runner/config.py`; experiments for styx set `"cluster": "styx"`):
- The only partition is `styx`.
- GPUs are typed: `h200` (full card), `h200-3g.71gb` and `h200-1g.35gb` (MIG slices).
- Never pass `--mem`; the node advertises 1 MB, so Slurm rejects it.
- Always set a time limit.

---

## 5. Lessons and decisions
- **The observation format matters more than anything else zero-shot.** An LLM that can't parse the state never explores, and GRPO has nothing to learn from. Check zero-shot behavior *and* within-group variance before training.
- **Dense shaping can push a near-deterministic policy toward collapse.** Pilot v1 is the example. The no-signal stop exists so a collapsed run gives back its GPU.
- **LoRA instead of full fine-tuning,** because full fine-tuning of 7B doesn't fit the free hardware. LoRA limits the weight update to a low-rank subspace, which may constrain how much representations can move. We used rank 64 and no KL penalty to leave as much room as possible.
- **Text observation trade-off:** it gives relative offsets, which may weaken how much the distance reward forces the model to compute geometry internally. Absolute coordinates only is an untested alternative.
- **Unit bug found by the safety check:** a "35gb" MIG slice reports 32.5 GiB. The preflight threshold is now 90% of the nominal size.

## 6. Next steps
> **Update 2026-11-24:** the representation analysis is complete; see **`docs/probing.md`** and the auto-generated `results/report/REPORT.md`.
> - We ran 28 runs: 5 seeds per reward, a 4× contrast, and a branching design with a sparse condition. **Neither distance vs semantic nor dense vs sparse leaves a consistent mark** on the representation; a training-stage positive control is detected.
> - Large run-to-run differences come from **early training instability.** After the first update some runs nearly or completely stop using PICKUP; one identical-config rerun never recovered. Warm-started branches are stable and much more alike.
> - GRPO's shared effect: the update lies in a common subspace, mostly the base model's dominant directions, and every model becomes invariant to irrelevant edits.
> - New training options: `init_from` / `init_iteration` (branch from a checkpoint) and `sampling_seed_offset`. Their experiments: `experiments/pickupdist_7b_{grpo_seeds,grpo_strong,noise_floor,branching_warmup,branching}.json` (launched with the pre-run.sh `train.sh` chain of commit fea98e0; results in `results/grpo/`).

1. **Representation analysis** (done for seed 0; see `docs/probing.md`):
   - Load each checkpoint on top of base Qwen-7B.
   - Run a fixed set of prompts (e.g. states from the eval-seed episodes) through it and save hidden states per layer.
   - Fit linear probes for "distance to target" and "front object matches mission" across checkpoints and layers.
   - Compare the two models directly, e.g. with CKA per layer.
2. **Robustness:** repeat each run with a second seed, and consider a harder task where performance doesn't saturate by iteration 30, so later checkpoints still reflect learning.
3. **Optional:** a chain-of-thought variant, and absolute-coordinates-only observations.

## Commit history (branch `salaar`)
| Commit | What |
|---|---|
| `fee6ef5` | untested GRPO skeleton (`training/`, plan doc) |
| `9b14d58` | PickupDist 7B experiment: full observation, two dense rewards, GiGPO, LoRA weight sync, resumable training, `train.sh` + styx safety checks |
| `279b417` | `full_text` observation, no-signal stop, GPU-size fix, text baseline and pilot v2 configs |
| `d9a133e` | this document, plus the 8-hour time limit the main runs used |
| `147f286`, `87b3e19`, `21b15b9` | probing pipeline, harder probes + bootstrap, README figures |
| (next commits) | seeds 2–4, strong contrast, noise floor, branching design, analyses (update subspace, perturbation, reward classifier, factorial comparison, report) |
