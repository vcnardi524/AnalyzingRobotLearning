# Probing the latent representations of the two GRPO models

**Question.** We trained two models with GRPO on PickupDist that are identical except for the dense reward (`docs/pickupdist_grpo.md`). One rewards spatial progress (`distance`), the other rewards engaging the right object (`semantic`). Did they learn *different internal representations*? In particular:
- does the distance model encode spatial concepts more strongly;
- does the semantic model encode object/mission matching more strongly?

**Status (2026-11-24): final for this experiment set.** We probed 28 GRPO runs: 5 seeds per reward, a 4× stronger contrast, a branching design with shared warm-ups (distance / semantic / sparse × 2 sampling seeds × 2 families), and identical-config reruns. All runs were probed on the same 2,445 states.

**Conclusions:**
1. **The reward leaves no detectable, consistent mark on the representation.** This holds for distance vs semantic, for 4× stronger shaping, and for dense vs sparse. It holds across every measure: probes, CKA, RSA, update-subspace overlap, signature reliability, a held-out-seed classifier and perturbation sensitivity. A positive control (training stage) *is* detected by the same tests, so they have power (§7–8).
2. **Run-to-run variation is large, and mostly comes from early training instability.** Identical configs give identical first rollouts, but after the first update some runs nearly or completely **forget the PICKUP action**, then recover (or not) along different paths. Runs that branch from a shared warm-up never collapse and are much more alike (late-layer CKA about 0.90 vs about 0.75) (§9).
3. **GRPO produces a large, shared, reward-independent change:**
   - every run's update lies in a common subspace, mostly the base model's own dominant directions (§5);
   - early and middle layers get a constant offset, and layers 18+ are restructured;
   - every model becomes invariant to task-irrelevant edits, with more selective decisions (§6).

Sections 2–4 are the original seed-0/seed-1 analysis. Its seed-0 "spatial signature" did not replicate (§4); later sections supersede it.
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
./run.sh probing --only initial        # mode probe: extract + probe + CKA -> results/probing/initial/ (~15 min, 3g.71gb)
./run.sh probing_v2 --only initial     # mode reprobe: v2 concepts + bootstrap on saved hidden states (1g.35gb)
./run.sh probing_v2 --only seed_compare  # mode seed_compare: CKA across training seeds (CPU)
./run.sh representation_controls --only update_subspace_main       # shared RL update (CPU; section 5)
./run.sh representation_controls --only reward_signature_main      # held-out-seed classifier (CPU; section 7)
./run.sh representation_controls --only stage_control_main         # its positive control
./run.sh representation_controls --only perturb_main_strong        # edit sensitivity (GPU; section 6)
./run.sh representation_controls --only compare_branching          # factorial comparison (CPU; also compare_main/strong/noise)
./run.sh representation_controls --only report                     # -> REPORT.md from the compare runs
```
- These are analysis experiments (`experiments/probing.json`, `experiments/probing_v2.json`; settings in `analysis/config.py`). Until 2026-11-20 they ran through `./probe.sh`, which wrote the reprobe and seed-compare results into the probe directories (`results/probing/<tag>/results_v2.json`, `results/probing/seed_compare.json`); each now gets its own run directory under `results/probing_v2/`.
- Probe outputs go to `results/probing/<run>/` and are not in git:
  - `states.jsonl`;
  - `hidden/<model>.npy`: (2445, 29, 3584) float16, about 0.5 GB each;
  - `results.json` and `results_v2.json`;
  - figures.
- The saved hidden states let new probes run without loading any model.
- Analysis jobs go through `run.sh` with the same safety checks as every other job.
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

- **GRPO left layers 0–13 essentially untouched** *(as seen by CKA; §5 shows these layers do get a constant, state-independent offset, which CKA ignores)*. All of the change is in layers 14–28, with a sharp transition around layers 15–17.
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

`results/probing/initial/results_v2.json`, from the old `./probe.sh --reprobe results/probing/initial`, now `./run.sh probing_v2 --only initial` (3.5 minutes on a 1g.35gb slice).

### 3.1 The harder semantic concepts, averaged over layers 19–28
| Concept (n_test, trivial baseline) | base | distance 4 → 12 → 32 → 80 | semantic 4 → 12 → 32 → 80 |
|---|---|---|---|
| target_closer (460, 0.62) | 0.914 | 0.907 → 0.927 → 0.918 → 0.923 | 0.907 → 0.927 → 0.932 → 0.928 |
| target_type (207, 0.38) | 0.700 | 0.756 → 0.751 → 0.736 → 0.725 | 0.679 → 0.730 → 0.680 → 0.714 |
| target_color (168, 0.20) | **0.227** | 0.255 → 0.303 → 0.323 → **0.380** | 0.260 → 0.291 → 0.275 → **0.357** |

- **`target_color` is the most interesting semantic result.** For a mission like "pick up a key", the base model barely encodes *which color* the target key is: 0.23, against a chance-level baseline of 0.20. Both GRPO models learned it (+15 and +13 points). Finding the target in the object list is exactly what solving the task needs, and it's not stated anywhere in the prompt.
- **But both models learned it about equally.** The semantic reward did not make this binding *stronger* than the distance reward did.
- `target_closer` is already high in base (0.91), and `target_type` is noisy (207 test states); neither moves much.

### 3.2 Significance: differences at iteration 80 (band 19–28, 95% cluster-bootstrap CI over the 50 test rooms; 21 for `target_type`, 17 for `target_color`)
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

## 4. Replication with a second training seed (`results/probing/seed1`)

**Setup.**
- Seed-1 replicates of both runs (`distance_seed1` and `semantic_seed1` in `experiments/pickupdist_7b_grpo.json`) are identical to seed 0 except the seed, which changes the training rooms, the sampling, and the LoRA initialization.
- **Training:**
  - distance_seed1 finished 80 iterations, plateauing at **72%** greedy success (seed 0: 86%).
  - semantic_seed1 reached **88%** at iteration 64, then stopped itself at iteration 67: it was saturated, and every group had identical returns for 3 iterations in a row.
- Seed 1 is therefore probed at iterations **4, 12, 32 and 64**. The final comparison is at iteration 64; for seed 0 it's 80.
- The probe inputs are identical to seed 0 (`states.jsonl` is byte-identical), so the two seeds can be compared directly.

### 4.1 Distance − semantic, last common checkpoint (layers 19–28, 95% cluster-bootstrap CI)
| Concept | seed 0 (iter 80) | seed 1 (iter 64) | Replicates? |
|---|---|---|---|
| target_dir | **+6.7 [+4.2, +9.0]** | **−3.4 [−5.8, −0.9]** | **no: reverses** |
| opt_action | **+5.4 [+3.1, +7.7]** | −1.8 [−4.6, +1.2] | no |
| dist (R²) | +0.3 [−2.6, +3.6] | +2.1 [−1.7, +5.6] | – (both n.s.) |
| n_targets | +0.9 [−1.6, +3.5] | **+4.9 [+2.3, +8.0]** | no |
| target_type | +1.1 [−4.5, +7.3] | **+9.1 [+2.9, +15.5]** | no |
| target_color | +2.4 [−4.2, +8.6] | −1.7 [−7.4, +3.9] | – (both n.s.) |
| target_closer | −0.5 [−1.9, +0.8] | −0.2 [−1.5, +1.3] | – (both n.s.) |

- In seed 1, *distance* is the model whose `target_dir` decodability drops below base (0.755 vs base 0.788).
- The `target_color` gain over base seen in both seed-0 models (+13–15 points) is much smaller in seed 1 (+1.5 / +3.2, n.s.). So "both models learn mission-object binding" doesn't replicate cleanly either.

### 4.2 Reward effect vs seed effect (`analysis/seed_compare.py`, `results/probing/seed_compare.json`)
Linear CKA between the final checkpoints, mean over layers 18–28:

| Pair | Kind | CKA |
|---|---|---|
| distance s0 vs distance s1 | same reward, different seed | **0.567** |
| semantic s0 vs semantic s1 | same reward, different seed | 0.809 |
| distance s0 vs semantic s0 | different reward, same seed | 0.797 |
| distance s1 vs semantic s1 | different reward, same seed | 0.580 |
| distance s0 vs semantic s1 | different reward and seed | **0.872** |
| semantic s0 vs distance s1 | different reward and seed | 0.755 |

- Same-reward pairs are **not** more similar than different-reward pairs. The most similar pair overall is distance s0 vs semantic s1.
- `distance_s1` is the odd one out: it's dissimilar to every other model, and it's also the weakest policy (72%).
- **So run-to-run variation is at least as large as anything the reward did.** The seed-0 "spatial signature" is best explained as that variation, not as an effect of the reward.

### 4.3 What did hold up
1. The **location** of the change: layers 0–13 are untouched and layers about 15–28 are rewritten, in all 4 models.
2. Its **size**: late-layer CKA with base is about 0.62–0.68 for every model.
3. `facing` (control) stays at about 1.0, and `front_match` stays at ceiling everywhere. The probes behave sensibly; it's the between-model differences that don't replicate.

## 5. Experiment 1: what the RL update looks like (`analysis/update_subspace.py`)
For each run, the **update** is D = H_run − H_base on the 2,445 probe states (10 main runs, iteration 32).

| Layer | Constant shift ÷ ‖mean base‖ | Overlap of runs' top-16 update directions (chance 0.0045) | Update variance in base's top 64 of 3,584 directions (chance 0.018) | Overlap(update top-16, base top-16) |
|---|---|---|---|---|
| 13 | 0.13 | 0.45 | 0.50 | 0.27 |
| 19 | 0.20 | 0.51 | 0.62 | 0.47 |
| 24 | 0.42 | 0.60 | 0.66 | 0.64 |
| 28 | 0.50 | 0.64 | 0.72 | 0.68 |

- **Every run's update falls in a common subspace,** whatever the reward and seed: about 130× chance overlap. A subspace learned from the *other* runs explains 55–61% of a held-out run's update, against 72–78% for the run's own top-16.
- **The update re-weights directions the base model already uses most.** About 2/3 of the update variance lies in the base's 64 highest-variance directions out of 3,584. GRPO with LoRA reshapes existing axes; it doesn't create new ones.
- **Correction to §2.1:** early and middle layers are *not* untouched. Every run adds a **state-independent offset** there, growing with depth. CKA can't see it because CKA removes the mean. The state-dependent restructuring starts around layer 18, which is where the state information arrives at the decision token: base spread per state jumps from about 2.6 at layer 16 to about 47 at layer 24.
- **Content:** the shared 16-dimensional update subspace decodes decision variables (front object is the target 0.97, target closer 0.83, best action 0.76). That's about the same as the base model's own top-16 directions, consistent with "amplify existing directions".

## 6. Experiment 5: what each model reacts to (`analysis/perturb.py`)
400 held-out states, each with 4 controlled edits re-simulated in the environment: move the target, move a distractor, recolor a distractor (still non-matching), and rewrite the mission to name another object. We measure the representation change (layers 19–28, relative to unrelated-state distance) and the greedy action change, for base plus all runs at iteration 32.

| Edit | Representation change: base → trained mean | Action change: base → trained mean |
|---|---|---|
| move the target (relevant) | 0.76 → 0.70 | 0.47 → 0.54 |
| rewrite the mission (relevant) | 0.93 → 0.88 | 0.56 → 0.64 |
| move a distractor | 0.42 → 0.32 | 0.16 → 0.10 |
| recolor a distractor (irrelevant) | 0.17 → 0.10 | 0.07 → 0.02 |

| Edit | P(action changes \| optimal action changed), base → trained | P(action changes \| optimal action same), base → trained |
|---|---|---|
| move the target | 0.66 → 0.84 | 0.30 → 0.25 |
| rewrite the mission | 0.72 → 0.88 | 0.43 → 0.32 |
| move a distractor | 0.20 → 0.45 | 0.16 → 0.05 |

- **Every trained model becomes invariant to irrelevant edits** (16/16 below base on both recolor and distractor moves) and reacts *selectively* to relevant ones.
- The representation is slightly *less* sensitive overall, while the action is *more* responsive. RL compresses the representation and sharpens what drives the decision.
- **No reward effect:** distance vs semantic permutation p = 0.52–0.98 for every edit and measure. The strong and branching runs show the same pattern.

## 7. Held-out-seed reward classifier (`analysis/reward_signature.py`)
A linear classifier predicts the reward from each state's update D, trained on 4 seeds and tested on the held-out seed (10 main runs, iteration 32).

| Label | Layer 13 | Layer 19 | Layer 24 | Layer 28 | Runs right (layer 24) | p (min 1/31) |
|---|---|---|---|---|---|---|
| reward (distance vs semantic) | 0.39 | 0.32 | 0.39 | 0.38 | 4/10 | 0.68–0.87 |
| **training stage** (iteration 4 vs 32): positive control | 0.82 | 0.86 | 0.86 | 0.86 | **18/20** | **0.032** |

The test detects the cross-seed stage signature in almost every held-out run, and finds nothing for the reward. On the strong-contrast runs, reward accuracy is 0.28–0.50 at layers 19–28. Layer 13 got 5/6 right, but p = 0.14, the minimum possible with 3 seeds.

## 8. Controlled designs and the factorial comparison (`analysis/compare.py`, report: `results/report/REPORT.md`)
For each design: pairwise similarity from three angles (CKA; RSA = which states a model treats as similar; update-subspace overlap), grouped by which factors differ, plus **signature reliability**. A signature is the run-averaged difference between two levels of a factor, and reliability is whether independent halves of the units agree. Permutation tests are within families; the positive control is the training-stage signature.

| Design | Factor | Reliability (layer 24) | p | Same-level vs different-level CKA | Stage control |
|---|---|---|---|---|---|
| Main: 5 seeds × 2 rewards | reward | −0.18 | 0.68 | 0.752 vs 0.773 (p 0.88) | reliability 0.32 (classifier: 0.86, p 0.032) |
| Strong: 3 seeds × 2 rewards, 4× shaping | reward | −0.04 | 0.43 | 0.819 vs 0.852 (p 0.75) | 0.89 (p 0.14 = min) |
| **Branching:** 2 warm-ups × {distance, semantic, sparse} × 2 sampling seeds | reward | −0.28 | 0.87 | 0.894 vs 0.895 (p 0.67) | 0.66 (p 0.067) |
| | **dense vs sparse** | −0.08 | 0.47 | 0.899 vs 0.899 (p 0.38) | |

**The branching design is the cleanest test.** Within a family, branches share the warm-up weights, the optimizer state and the training rooms:
- pairs differing **only in sampling seed**: CKA 0.905, RSA 0.855;
- pairs differing **only in reward**: CKA 0.890, RSA 0.845.

The reward changes the representation no more than re-rolling the sampling does. Probe-score effects: 0 of 18 tests significant. **Behavior:** sparse branches reach 76–92% eval and dense ones 76–88%. Dense shaping isn't needed for this task.

**Noise floor (identical-config reruns of seed 2):** the first rollouts are identical to the originals, but the runs diverge after one update (§9). The semantic rerun collapsed and never recovered (0% eval), so the noise-floor similarity numbers in REPORT.md include a broken policy and **should not be used as a noise floor**. The distance pair (CKA 0.91 at layer 24, iteration 32, just after it recovered) is the usable one. *(Corrected 2026-12-07: this said 0.84, which is the average with the broken semantic pair.)*

## 9. Why runs differ so much: early training instability
Identical configs produce identical iteration-1 rollouts: success 0.406 in the original and the rerun, near-identical loss. The **first update** then sometimes destroys the PICKUP action:

| Run | Success: iteration 1 → worst early | PICKUP actions at the worst point | Outcome |
|---|---|---|---|
| distance_seed2_rep | 0.41 → **0.00** (iterations 2–24) | 0 | recovered at about iteration 32 (final 86%) |
| semantic_seed2_rep | 0.41 → **0.00** | 0 | **never recovered** (0% eval at all 80 iterations): its shaping gives no reward for the correct pickup |
| semantic_strong_seed2 | 0.41 → **0.00** (iteration 3) | 0 | recovered (final 88%) |
| semantic_seed2 (original) | 0.41 → 0.06 (iteration 4) | 4 | recovered by iteration 8 |
| most other main runs | dip at iterations 2–4 | 17–49 | recovered |
| **all 12 branch runs** (warm-started) | worst iteration of each run: 0.34–0.63 | ≥ 22 | dips, but none collapses |

- Most of the run-to-run variance in §4 comes from **different paths through this fragile early phase**: how close each run comes to forgetting PICKUP, and how it relearns it.
- **Warm-starting removes it.** Branch runs are far more alike than main runs (CKA about 0.90 vs about 0.75), and even then the reward adds nothing beyond sampling noise.
- **Likely cause:** too large a first update (lr 2e-5, rank-64 LoRA on all layers, no KL penalty), with sparse early signal for the rare PICKUP action.

## 10. Caveats
- **Scope:** one task (PickupDist), one model (Qwen2.5-7B with LoRA), the decision-token representation, and these reward families. "No consistent reward effect" means no effect larger than run-to-run variation was detected. Small effects (a few probe points) can't be excluded.
- **Within-pair CIs vs run variation:** the cluster-bootstrap CIs in §3–4 cover probe-test noise within one pair of models, not run-to-run variation. The run-level tests in §7–8 are the ones that address the reward question.
- **Invalid outputs were trained on.** All 28 runs here used `invalid_attempts: episode_advantage`, the default at the time: unparseable outputs got the step's advantage, which can reinforce them in successful episodes. The default is now `drop` (see Victor's 2026-11-20 change). Averaged over training, invalid outputs were 0.2–42% of attempts per run (main runs: 7 of 10 below 10%; `semantic_seed4` 42%, `distance_seed3` 15%, `semantic` 12%). *(Corrected 2026-12-07: this said "about 1%".)* So malformed outputs are a real source of differences between runs, although they do not track the reward consistently. The experiment files pin the old value so they reproduce these runs exactly.
- **Linear decodability isn't usage.** A probe shows that information is linearly present, not that the policy relies on it. Causal tests (ablating or steering along probe directions) are a later step.
- **Late checkpoints are post-convergence.** Training success plateaued around iteration 24–32, so the final checkpoints (80 / 64) reflect drift after convergence as well as learning. Final policies also differ in quality (72–88%).
- **The text observation gives relative offsets** ("2 steps ahead, 1 step to your left"). So `target_dir` is partly computable from surface text: the model has to find the nearest target and read its offset.

## 11. Next steps
1. **Stabilize early training** (lower learning rate, a small KL penalty, or always warm-start), then re-run the reward comparison. With stable training, seed variance should drop, and a small reward effect, if one exists, becomes detectable.
2. **Rewards that force different *behavior*** (e.g. a turn penalty vs a step penalty, or inspect-all-objects vs go-direct). Our rewards all converge to the same strategy.
3. **Other angles:**
   - model stitching (are runs functionally equivalent up to a linear map?);
   - causal erasure/steering along the shared update directions;
   - other token positions.
4. **Full fine-tuning instead of LoRA,** to test whether "re-weight existing directions" is a LoRA property.
