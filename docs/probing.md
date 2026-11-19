# Probing the latent representations of the two GRPO models

**Question.** We trained two models with GRPO on PickupDist that are identical except for the dense reward (`docs/pickupdist_grpo.md`). One rewards spatial progress (`distance`), the other rewards engaging the right object (`semantic`). Did they learn *different internal representations*? In particular:
- does the distance model encode spatial concepts more strongly;
- does the semantic model encode object/mission matching more strongly?

**Status (2026-11-19):** seed-0 models probed; harder semantic probes and significance tests done; seed-1 replicates of both training runs in progress.

**Headline so far (seed 0):**
- The **distance** reward made the target's egocentric direction (+6.7 points, 95% CI [+4.2, +9.0]) and the optimal action (+5.4 [+3.1, +7.7]) more linearly decodable than the **semantic** reward did, in layers 19–28. The gap grows over training.
- Both models equally learned to bind the mission to the right object (`target_color`: +13–15 points over base).
- No semantic-specific signature has been found yet.
- GRPO changed only layers 14–28; layers 0–13 are untouched.

---

## 1. Method

### 1.1 Probe inputs (`analysis/probe_data.py`)
- **Fixed, policy-independent inputs.** Every model is probed on the same 2,445 game states, not on its own trajectories, so differences reflect the representations rather than which states each policy visits.
- **Construction.** For 250 rooms from held-out seeds 0–249 (training used 100000+), the room and mission come from `reset(seed)`. The agent is then **placed** at random empty cells and facing directions.
- **Balancing.** States where the agent faces an object are oversampled: per room, up to 2 facing a target, 2 facing a wrong object, and 6 others. Uniform placement faces a target only 4% of the time.
- **Rendering.** Each state is turned into the **exact training prompt**: the `full_text` observation, no history, and the same system prompt.

### 1.2 Representations (`analysis/extract.py`)
- **Which hidden state:** the one at the **last prompt token** (the end of `<|im_start|>assistant\n`). That's where the model has read the whole state and is about to choose its action.
- **Layers:** all 29 (layer 0 = embeddings, then 28 transformer layers), each 3,584-dimensional.
- **Models:** base Qwen2.5-7B-Instruct (the iteration-0 checkpoint is identical to it), plus `distance` and `semantic` at GRPO iterations 4, 12, 32 and 80. Each is a LoRA adapter on the same base.

### 1.3 Concepts
| Concept | Group | Label | Classes / type |
|---|---|---|---|
| `dist` | spatial | BFS actions (turns + moves) until facing a target | regression (R²) |
| `target_dir` | spatial | the nearest target is ahead / behind / left / right of the agent | 4 |
| `front_match` | semantic | the cell in front holds a target / a wrong object / nothing | 3 |
| `n_targets` | semantic | how many objects match the mission | 1 / 2 / 3+ |
| `target_closer` *(v2)* | semantic | a target is reachable in fewer actions than any wrong object | 2 |
| `target_type` *(v2)* | semantic | type of the nearest target, **only for missions that name a color only** ("pick up a red object") | 3 |
| `target_color` *(v2)* | semantic | color of the nearest target, **only for missions that name a type only** ("pick up a key") | 6 |
| `opt_action` | decision | BFS-optimal next action (states with one unique optimum) | 4 |
| `facing` | control | facing direction, stated literally in the prompt | 4 |

The v2 concepts were added because `front_match` turned out to be trivially decodable (§2). They require **binding** the mission to the object list, which the text never states directly.

### 1.4 Probes and statistics (`analysis/probes.py`)
- **Linear ridge probes,** one per (model, concept, layer). They use the kernel form (exact for n < d) with standardized features, and classification uses one-hot targets with an argmax.
- **Split by room (env seed):** test = seed % 5 == 0 (491 states), val = seed % 5 == 1 (to pick the ridge strength from 1–1e5), train = the rest. The final probe is refit on train + val. No room appears in both train and test.
- **Metrics:** accuracy, or R² for `dist`. Each comes with a trivial baseline: the majority class, or R² = 0.
- **Representation similarity:** linear CKA (Kornblith et al., 2019) between two models on the same inputs, per layer.
- **Significance (v2):** a paired **cluster bootstrap over rooms** (2,000 resamples) of the difference in probe score averaged over layers 19–28. Both models are scored on the same test states; rooms, not states, are resampled, because states from the same room are correlated.

### 1.5 Running it
```bash
./probe.sh <tag>                                   # extract + probe + CKA -> results/probing/<tag>/ (~15 min, 3g.71gb)
./probe.sh --reprobe results/probing/<tag>         # re-probe saved hidden states: v2 concepts + bootstrap (1g.35gb)
```
- Outputs go to `results/probing/<tag>/` and are not in git:
  - `states.jsonl`;
  - `hidden/<model>.npy`: (2445, 29, 3584) float16, about 0.5 GB each;
  - `results.json` and `results_v2.json`;
  - figures.
- The saved hidden states let new probes run without loading any model.
- `probe.sh` has the same safety checks as `train.sh`.
- Tests: `tests/test_probing.py` checks that:
  - labels match the true env state;
  - probes recover a planted signal and score near 0 on noise;
  - CKA is invariant to rotation and scale;
  - adapter extraction matches a manual forward pass;
  - the bootstrap gives correct differences and intervals.

---

## 2. Results: first run (`results/probing/initial`, seed-0 models)

### 2.1 Where the models changed (CKA)
| Layers | base vs distance@80 | base vs semantic@80 | distance@80 vs semantic@80 |
|---|---|---|---|
| 0–13 | 0.99 | 0.99 | 0.98 |
| 18–28 | **0.63** | **0.66** | **0.80** |

- **GRPO left layers 0–13 essentially untouched.** All of the change is in layers 14–28, with a sharp transition around layers 15–17.
- **In the late layers the two models differ from each other** (CKA 0.80), but less than each differs from base (about 0.65). Most of the change is shared, i.e. learning the task, with a reward-specific part on top.
- **That reward-specific part grew with training.** Late-layer CKA between distance and semantic was about 0.90 at iteration 12 and about 0.80 at iteration 80.

### 2.2 Probe scores, averaged over layers 19–28 (491 test states)
| Concept | base | distance 4 → 12 → 32 → 80 | semantic 4 → 12 → 32 → 80 |
|---|---|---|---|
| **target_dir** (spatial) | 0.788 | 0.816 → 0.819 → 0.824 → **0.861** | 0.808 → 0.796 → 0.767 → 0.795 |
| **opt_action** (decision) | 0.841 | 0.867 → 0.871 → 0.871 → **0.904** | 0.873 → 0.876 → 0.848 → 0.851 |
| dist (spatial, R²) | 0.706 | 0.704 → 0.706 → 0.705 → 0.734 | 0.701 → 0.725 → 0.708 → 0.731 |
| n_targets (semantic) | 0.839 | 0.843 → 0.849 → 0.877 → 0.868 | 0.850 → 0.869 → 0.870 → 0.857 |
| front_match (semantic) | 1.00 | 1.00 | 1.00 |
| facing (control) | 1.00 | 1.00 | 1.00 |

**Findings:**
- **The spatial concept moved as predicted.** The direction to the target becomes more linearly decodable in the distance model, rising steadily over training (+7 points over base by iteration 80). It does not rise in the semantic model. The gap holds across about 10 consecutive late layers, not just one.
- **The distance model also represents the optimal action more cleanly** (0.90 vs 0.85).
- **The BFS distance itself improved equally in both models** (+3 points), so that part looks like general task learning, not reward-specific.
- **The first-run semantic probes could not separate the models.**
  - `front_match` is at the ceiling (1.0) from about layer 10 in *every* model. The prompt states the front object, and matching it against the mission is trivially decodable.
  - `n_targets` differences are within noise.

  This is why the v2 concepts and the bootstrap were added (§3).
- **The control behaves as expected:** `facing` is 1.0 at every layer of every model.

Figures: `probes_by_layer_iter80.png`, `probes_by_layer_iter12.png`, `probes_over_training.png`, `cka.png` in `results/probing/initial/`.

---

## 3. Results: v2 (harder semantic probes + significance)

`results/probing/initial/results_v2.json`, from `./probe.sh --reprobe results/probing/initial` (3.5 minutes on a 1g.35gb slice).

### 3.1 The harder semantic concepts, averaged over layers 19–28
| Concept (n_test, trivial baseline) | base | distance 4 → 12 → 32 → 80 | semantic 4 → 12 → 32 → 80 |
|---|---|---|---|
| target_closer (460, 0.62) | 0.914 | 0.907 → 0.927 → 0.918 → 0.923 | 0.907 → 0.927 → 0.932 → 0.928 |
| target_type (207, 0.38) | 0.700 | 0.756 → 0.751 → 0.736 → 0.725 | 0.679 → 0.730 → 0.680 → 0.714 |
| target_color (168, 0.20) | **0.227** | 0.255 → 0.303 → 0.323 → **0.380** | 0.260 → 0.291 → 0.275 → **0.357** |

- **`target_color` is the most interesting semantic result.** For a mission like "pick up a key", the base model barely encodes *which color* the target key is: 0.23, against a chance-level baseline of 0.20. Both GRPO models learned it (+15 and +13 points). Finding the target in the object list is exactly what solving the task needs, and it's not stated anywhere in the prompt.
- **But both models learned it about equally.** The semantic reward did not make this binding *stronger* than the distance reward did.
- `target_closer` is already high in base (0.91), and `target_type` is noisy (207 test states); neither moves much.

### 3.2 Significance: differences at iteration 80 (band 19–28, 95% cluster-bootstrap CI over 98–100 test rooms)
| Concept | distance − base | semantic − base | **distance − semantic** |
|---|---|---|---|
| **target_dir** (spatial) | **+0.074 [+0.050, +0.097]** | +0.007 [−0.020, +0.034] | **+0.067 [+0.042, +0.090]** |
| **opt_action** (decision) | **+0.063 [+0.040, +0.086]** | +0.009 [−0.015, +0.035] | **+0.054 [+0.031, +0.077]** |
| dist (spatial, R²) | +0.029 [+0.004, +0.058] | +0.026 [−0.005, +0.057] | +0.003 [−0.026, +0.036] |
| n_targets | +0.029 [+0.002, +0.062] | +0.020 [−0.000, +0.045] | +0.009 [−0.016, +0.035] |
| target_closer | +0.009 [−0.006, +0.024] | +0.015 [−0.001, +0.028] | −0.005 [−0.019, +0.008] |
| target_type | +0.025 [−0.022, +0.077] | +0.014 [−0.045, +0.065] | +0.011 [−0.045, +0.073] |
| **target_color** | **+0.153 [+0.094, +0.207]** | **+0.129 [+0.067, +0.193]** | +0.024 [−0.042, +0.086] |
| front_match | +0.001 (ceiling) | +0.001 (ceiling) | 0.000 |
| facing (control) | −0.005 [−0.011, −0.001] | −0.003 [−0.008, +0.001] | −0.002 [−0.008, +0.004] |

**How the distance − semantic gap developed over training:**

| | iteration 4 | 12 | 32 | 80 |
|---|---|---|---|---|
| target_dir | +0.009 (n.s.) | +0.023 | +0.057 | +0.067 |
| opt_action | −0.007 (n.s.) | −0.005 (n.s.) | +0.023 (n.s.) | +0.054 |

### 3.3 What this says so far (seed 0 only)
1. **Reward-specific (distance):** the distance reward produced a significant, reward-specific increase in how linearly the model encodes the target's egocentric direction and the optimal action. It grows steadily over training and is absent in the semantic model. This is the predicted direction for the spatial hypothesis.
2. **Shared (task learning):** both models gained similarly on `dist`, `n_targets` and especially `target_color` (binding the mission to the right object). Solving PickupDist needs these, whichever dense reward is used.
3. **No semantic-specific signature yet.** None of the semantic concepts is significantly stronger in the semantic model than in the distance model. So the effect is **asymmetric**: the spatial reward left a mark the semantic reward didn't. Possible reasons:
   - the semantic reward's events (facing or picking up objects) are rarer and weaker than the per-step distance signal;
   - the task already forces mission-object binding under either reward, so the semantic shaping adds little;
   - our semantic probes don't yet capture what the semantic reward changed.

   The seed-1 replicate will tell whether (1) is robust.

Figures: `probes_v2_by_layer.png` (curves for all 9 concepts), `probes_v2_differences.png` (the CIs above).

---

## 4. Caveats
- **One training run per reward so far.** Seed-1 replicates (`configs/grpo/pickupdist_7b_{distance,semantic}_seed1.json`) are running; a difference counts as a finding only if it holds in both seeds.
- **Linear decodability isn't usage.** A probe shows that information is linearly present, not that the policy relies on it. Causal tests (ablating or steering along probe directions) are a later step.
- **Late checkpoints are post-convergence.** Training success plateaued around iteration 24–32, so iteration 80 reflects drift after convergence as well as learning.
- **The text observation gives relative offsets** ("2 steps ahead, 1 step to your left"). So `target_dir` is partly computable from surface text: the model has to find the nearest target and read its offset. The finding is that this became *more linearly accessible* in the distance model, not that the model invented geometry.

## 5. Next steps
1. Re-run extraction and probes on the seed-1 models once they finish, and check whether the §2 and §3 differences replicate:
   `./probe.sh seed1 --run-suffix _seed1`, then `./probe.sh --reprobe results/probing/seed1`.
2. Causal checks along the `target_dir` and semantic probe directions.
3. Probe the *representation change* directly (model − base) to see what the LoRA update encodes.
