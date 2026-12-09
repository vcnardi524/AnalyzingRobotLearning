# Representation analysis of the 1.5B GRPO runs (full and partial view)

**Results (Dec 9): [results_1p5b.md](results_1p5b.md).** This page describes the setup.

Salaar's 7B probing and reward-vs-seed analyses ([probing.md](probing.md)), applied to the Qwen2.5-1.5B runs of
`experiments/pickupdist_1p5b_grpo.json`. Every run learned the task (greedy success on 50 unseen rooms):

| runs | view | reward | iteration 0 → 32 → 80 |
|---|---|---|---|
| `full_distance_s{0,1,2}` | full (`full_text`, no history) | distance | 10% → 68–80% → 84–88% |
| `full_semantic_s{0,1,2}` | full | semantic | 10% → 64–76% → 86–92% |
| `partial_distance_s{0,1,2}` | partial (7x7 `text` view + last 16 steps) | distance | 22% → 50–58% → 74–84% |

## What is compared

- **Full view:** distance vs semantic, 3 seeds, the same design as the 7B main runs. So the 7B analyses apply
  unchanged: probes, CKA, harder concepts with bootstrap tests, seed-vs-reward CKA, the shared update, the
  held-out-seed reward classifier with its stage control, the factorial comparison, and the perturbations. The
  7B's strong, noise-floor and branching designs have no 1.5B runs.
- **Partial view:** only the distance reward was trained, so the comparison is **trained vs the base model**
  (and across seeds): probes vs base, CKA vs base, overlap of the update between seeds, the stage classifier
  (iteration 4 vs 80, held-out seed) and the perturbations.
- **Comparison point:** iteration 80 for every run. The 7B used 32, where it had plateaued; the 1.5B is still
  improving at 32.

## Probe states

- **Full view:** the same as the 7B (`analysis/probe_data.py`: random placements on env seeds 0–249), except the
  prompt is v7 `neutral`, the prompt the 1.5B was trained on. Probing with the 7B's v6 prompt would have put
  every input off-distribution.
- **Partial view** (`analysis/probe_data_partial.py`): a partial-view prompt depends on the path that led to
  it, so random placement (with an empty history) does not work. Instead, each env seed is played by a fixed
  scripted policy:
  - a BFS expert with 30% random moves;
  - after facing a target, it wanders for 3–8 random steps instead of picking it up;
  - 12 states per episode, half with no target in view, spread over steps 0–39.

  This gives 2,964 states, identical for every model, rendered with the training renderer.
- Both views were checked against saved training rollouts: the rebuilt prompts are byte-identical to the
  training prompts (782/782 full-view steps, 11/11 sampled partial-view steps).

Partial-view concepts are the full-view ones plus three that need memory:

| concept | meaning | n |
|---|---|---|
| `target_visible` | a target is in the current view | 2,964 |
| `target_memory` | no target in view: was one in a view shown in the history? (`seen` / `not_seen`) | 1,348 |
| `target_side` | no target in view: is the nearest target left or right of the heading? Only answerable from the history | 766 |

Partial-view perturbations apply each edit to the room at the **start** of the episode and replay the same
actions, so every view in the history is consistent with the edit. Pairs whose replayed path changes are dropped.
An extra `drop_history` variant keeps the current view and removes the history. Its action-change rate is
split by `target_memory`.

## Running

```bash
./run.sh probing_1p5b_full            # GPU, one job per seed: states + hidden states + probes + CKA
./run.sh probing_1p5b_partial
./run.sh representation_controls_1p5b --after <probing job ids> --only ...   # CPU analyses (batch partition)
./run.sh representation_controls_1p5b --only full_perturb --only partial_perturb   # GPU, needs only checkpoints
```

Results: `results/probing_1p5b_{full,partial}/s{0,1,2}/` and `results/representation_controls_1p5b/<run>/`.

## Code changes made for this (7B defaults unchanged)

- **`analysis` config:**
  - new fields `view`, `answer_example` (default `move_forward`, the 7B prompt) and `history_len`;
  - `train_runs` may hold any rewards, including just one.
- **Analysis modules:**
  - `update_subspace`, `reward_signature` and `compare` take `--root`, `--tags` and `--rewards`;
  - `reward_signature` also takes `--early`;
  - `perturb` takes `--view`, `--answer-example`, `--dtype` and `--history-len`.
- **Perturbation fixes:**
  - `perturb` used to build edited prompts with the current default answer example, which is now v7. It now
    uses the one given.
  - Its per-edit seeds came from `hash()` of a string, which is salted per process, so pairs differed between
    runs. They are deterministic now.
- **Not ported yet:** Shriaan's runbook (`analysis/full`). It is built around the 7B branching runs
  (warm-ups + branches).
