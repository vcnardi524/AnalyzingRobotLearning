# Experiment: GRPO on PickupDist with two dense rewards (Qwen2.5-7B, styx)

**Goal:** fine-tune the same model twice with GRPO. The two runs are identical except for the dense reward. Each reward is designed to make the model encode something different, so we can test whether the two models' latent spaces separate.

## Setup (shared by both runs)
| | |
|---|---|
| Task | `BabyAI-PickupDist-v0`: a 7×7 room (walls included) with 5 objects (balls, boxes, keys). The mission names one by type, color, or both, e.g. "pick up a key" or "pick up the green object". A wrong pickup doesn't end the episode; the agent can `DROP` it. Env limit: 49 steps. |
| Observation | **Full grid**: the whole room, north up, in the same 2-character codes as the baseline, plus facing direction and what the agent carries (`obs_format: full_grid`). **No history** (`history_format: none`): the state is fully visible, so every prompt is ~560 tokens. |
| Actions | `TURN_LEFT, TURN_RIGHT, MOVE_FORWARD, PICKUP, DROP`, action-only JSON (no CoT, for speed) |
| Model | Qwen2.5-7B-Instruct, bf16, LoRA rank 64 / alpha 128 on all attention + MLP projections |
| Algorithm | GRPO with **GiGPO** step-level advantages, 8 seeds × K=8 rollouts per iteration, lr 2e-5, no KL penalty, 1 epoch per iteration (on-policy) |
| Eval | greedy, seeds 0–49 (training seeds are 100000+), at every checkpoint |
| Checkpoints | iterations 0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 80: 12 adapters, denser early, where representations move most. Iteration 0 = the pretrained model. |
| Hardware | one `h200-3g.71gb` MIG slice per run. vLLM (rollouts) and the HF learner share the slice. The runs execute one after the other. |

## The two rewards (`training/rewards.py`)
Both keep BabyAI's sparse success reward (`1 − 0.9·steps/49`) so both models learn the same task.

- **`distance` (spatial):** potential-based shaping. Φ(s) = −(fewest actions to face a matching object)/(that number at the start), and each step earns 0.5·(Φ(s′) − Φ(s)). Every step closer is rewarded and every step away is penalized, regardless of which object it is. Because it is potential-based, the optimal policy is unchanged.
- **`semantic` (object identity):** event rewards for engaging the *right* object:

  | Event | Reward |
  |---|---|
  | First time facing an object that matches the mission | +0.3 |
  | First time facing an object with one matching attribute | +0.1 |
  | Picking up a wrong object | −0.3, or −0.15 if one attribute matches |
  | Dropping a wrong object | +0.15 |

  Distance never enters it.

**The hypothesis:** the distance model should encode geometry, i.e. distance and direction to the target, more strongly. The semantic model should encode attribute matching, i.e. which object fits the mission, more strongly. Linear probes for "distance to target" and "front object matches mission" across checkpoints and layers should show the difference.

## Why GiGPO
Plain GRPO gives every step of an episode the same advantage, so a dense reward only changes the episode total. GiGPO (Feng et al. 2025) adds a step-level advantage. It compares the return-to-go of steps taken from the **same state** across the K rollouts of a group. With full observation, no history and a shared seed, identical states recur exactly (every rollout starts in the same state), so per-step credit comes from the dense reward. That makes the two rewards shape *individual decisions* differently, not just episode totals. `frac_steps_with_anchor_group` in `metrics.jsonl` shows how often this applies.

## How to run (order)
```bash
./run.sh pickupdist_7b_baseline                 # ~15-30 min on a 1g.35gb slice: zero-shot 7B + K=8 group variance
./train.sh pickupdist_7b_pilot                  # 2 full-size iterations: memory + time per iteration
#   -> set iterations / slurm.time of the real runs from the pilot's numbers, commit
./train.sh pickupdist_7b_distance
./train.sh pickupdist_7b_semantic --after <distance job id>   # starts when the first one ends
./train.sh --resume results/grpo/<name>         # if a run stopped on its time budget
```
Watch a run with `tail -f results/grpo/<name>/slurm-*.out`. Each iteration prints success, return, zero-signal groups, loss and clip fraction.

## Safety checks for the shared node
`train.sh` refuses to submit unless:
- the config validates;
- it requests exactly one *typed* GPU, no `--mem`, and a finite `--time`;
- `sbatch --test-only` accepts the request;
- the model is already cached;
- the results directory is new.

Inside the job:
- `gpu_preflight.py` stops the job unless exactly one empty GPU of the requested size is visible.
- Thread pools are capped to the requested CPUs, because styx doesn't constrain cores.
- Compile caches are node-local and removed at exit.
- Jobs run offline.
- Training stops **cleanly** 30 min before the Slurm limit, with resumable state in `checkpoints/latest/`, instead of being killed.
- GPUs are isolated by Slurm (`ConstrainDevices=yes`), so a job cannot touch other users' devices.

## Not yet verified on a GPU (the pilot checks these)
- vLLM 0.18.1 LoRA on a MIG slice.
- Memory: vLLM at 35 % of 71 GB plus the learner at micro-batch 8.
- `rollout_vs_learner_logprob_gap` stays small, i.e. weight sync works.
- Time per iteration.
