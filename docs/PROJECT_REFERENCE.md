# Project reference: how reward changes an LLM agent

The complete record of the CS291K project: what we did, every result we got (including the null, weak and failed ones), and how far each can be trusted. State of the project: 2026-12-07.

> **Update (2026-12-09):** the 1.5B analyses finished after this document was written; they show a late-layer reward effect in the full view that the 7B did not. See [results_1p5b.md](results_1p5b.md).

## How to use this document

| You want | Read |
|---|---|
| The answer in 30 seconds | [Level 1](#level-1-the-answer-in-30-seconds) |
| The story in 5 minutes | [Level 2](#level-2-the-story-in-5-minutes) |
| Which results to trust, and the evidence that nothing was cheated | [Level 3](#level-3-which-results-to-trust) |
| The exact setup, prompts, rewards and methods | [Part A](#part-a-setup), [Part B](#part-b-measurements-and-statistics) |
| Every experiment in detail | [Part C](#part-c-results) |
| What failed, and mistakes we corrected | [Part D](#part-d-what-failed-and-what-we-corrected) |
| What can and can't be claimed | [Part E](#part-e-limits-and-safe-claims) |
| Code, files, commands, people, timeline | [Part F](#part-f-code-files-and-history) |
| Any single number, per run, layer or checkpoint | [Data appendix](PROJECT_REFERENCE_DATA.md) (sections D1–D21) |

Words like *CKA*, *probe* and *permutation test* are explained in [Part B](#part-b-measurements-and-statistics).

---

# Level 1: the answer in 30 seconds

**Question.** If you train the same language model on the same task with two different rewards, does the reward change what the model represents inside?

**Answer.**
- **When the agent sees the whole room, we could not find the reward inside the model.** We looked with many methods and 5 training runs per reward. Two models trained with different rewards are about as alike as two models trained with the same reward.
- **When the agent sees only part of the room, the runs do separate by reward late in training,** mostly along one direction: "is the target in view?". We found this by exploring, so it needs confirmation on new runs.
- **Training itself changes every model in similar ways.** It mostly re-weights directions the untrained model already uses.
- **Good scores hide shallow skill.** The models lean on two hints in the prompt, and they can represent an obstacle without walking around it.

---

# Level 2: the story in 5 minutes

**Setup.** We fine-tuned Qwen2.5-7B-Instruct with reinforcement learning (GRPO, with LoRA adapters) on BabyAI PickupDist: a small room with 5 objects and a mission such as "pick up the green key". The model reads the room as text and writes one action at a time. We compared two rewards. **Distance** pays for getting closer to the target. **Semantic** pays for facing and picking objects that match the mission. Both also include the game's own success reward.

1. **The observation format decides whether the model can play at all.** With an ASCII map the untrained model solves 0% of rooms. With a text list of objects it solves 20%.
2. **Both rewards teach the task equally well.** Success on 250 unseen rooms goes from 15% to 80% (distance) and 82% (semantic) in the full view, and from 77% to 90% and 89% in the partial view.
3. **One training run per reward would have fooled us.** With seed 0, the distance model encoded the target's direction better (+6.7 points, with a tight interval). With seed 1 the sign flipped (−3.4).
4. **With 5 runs per reward, the full-view reward effect is undetectable.** A classifier can't name the reward of a held-out run (51%, chance 50%), but it easily tells early from late training (86%). Four-times-stronger rewards and a no-shaping reward gave the same answer.
5. **Runs differ mainly by luck early in training.** After the first updates some runs stop using the pickup action and fall to 0%. Most recover. One never did.
6. **RL re-weights what is already there.** Weight updates from different seeds point in unrelated directions (cosine 0.00), yet the changes they cause inside the model are similar (cosine 0.41), and so are the decisions (same top action in 87% of states).
7. **The information stays, but the directions that read it move.** Probes refitted after training work as well as before. The untrained model's own probe for "which way am I facing?" drops from 99.7% to 73%.
8. **The skill rests on two hints.** Delete each object's relative position from the prompt and success falls from 81% to 29%. Delete the "directly in front of you" line and it falls to 0.4%. When a hint contradicts the coordinates, the models follow the hint.
9. **Known but not used.** "An object blocks the direct route" is readable inside the model, yet trained full-view models solve 5% of blocked rooms against 72% of open ones.
10. **The partial view is the exception.** Late in training the distance runs give much more weight to "is the target in view?" (55% of the variance at layer 24, against 31% for semantic and 24% untrained).
11. **Why the reward matters so little.** We scored all 156,928 training games with both rewards. Whenever at least one attempt in a room succeeds, both rewards push the model almost the same way. They disagree when every attempt fails.
12. **A separate study without neural networks** (tabular Q-learning, by Sandra) shows the two rewards differ in theory too. Distance shaping keeps the optimal solution and speeds up learning. Semantic shaping can make a longer route optimal.

![learning curves](../results/figures/paper_learning_curves.png)

---

# Level 3: which results to trust

## 3.1 Every result at a glance

Trust labels:
- **Solid**: measured directly, or replicated across runs with a suitable control.
- **Null**: we looked and found nothing. This limits how big an effect can be; it does not prove there is none.
- **Exploratory**: real numbers, but we chose the question after looking at these same models. Needs new runs to confirm.
- **Failed**: the method did not pass its own check. Don't draw conclusions from it.
- **Reported**: done by a teammate elsewhere. The raw logs are not on styx, so this document did not recheck them.

| # | Result | Key numbers | Trust | Details |
|---|---|---|---|---|
| 1 | Text observations work, ASCII map doesn't | 20% vs 0% greedy success | Solid | [C1](#c1-before-training-what-can-the-untrained-model-do) |
| 2 | Every reward teaches the task | full view 15% → 80–82%; partial 77% → 89–90% | Solid | [C2](#c2-training-results) |
| 3 | No difference in skill between rewards | −1.8 points [−6.2, +2.5] full; +1.1 [−3.8, +6.1] partial | Null | [C2](#c2-training-results) |
| 4 | Training is fragile early, and warm starts help | 4 runs at 0% early; none of 12 warm-started runs | Solid (cause is a guess) | [C3](#c3-training-is-fragile) |
| 5 | Seed 0's "spatial signature" of the distance reward | +6.7 points, then −3.4 with seed 1 | Did not replicate | [C4](#c4-full-view-the-search-for-a-reward-effect) |
| 6 | No reward effect inside full-view models | classifier 0.51 (p = 0.35); CKA 0.823 cross vs 0.802 same | Null | [C4](#c4-full-view-the-search-for-a-reward-effect) |
| 7 | 4× stronger shaping: still nothing | reliability −0.04, p = 0.43 | Null (weak test, 3 vs 3) | [C4](#c4-full-view-the-search-for-a-reward-effect) |
| 8 | Dense vs sparse reward: nothing | reliability −0.08, p = 0.47 | Null | [C4](#c4-full-view-the-search-for-a-reward-effect) |
| 9 | Changing the reward = re-rolling the dice | CKA 0.890 vs 0.905 | Null, cleanest design | [C4](#c4-full-view-the-search-for-a-reward-effect) |
| 10 | RL mostly changes layers 14–28 | CKA to untrained ≈ 0.99 before, 0.55–0.77 after | Solid | [C5](#c5-what-rl-does-to-every-full-view-model) |
| 11 | All runs' updates share directions | overlap 0.60 at layer 24, chance 0.0045 | Solid | [C5](#c5-what-rl-does-to-every-full-view-model) |
| 12 | Trained models ignore irrelevant edits more | recoloring: action changes 7% → 2% | Solid | [C5](#c5-what-rl-does-to-every-full-view-model) |
| 13 | The decision-point state is causal | mission-swap patching, 4/4 models q < 0.05 | Solid but small effect | [C6](#c6-the-runbook-stricter-tests-in-the-full-view) |
| 14 | Sparse autoencoder | 76–78% dead features, limit 20% | Failed | [D](#part-d-what-failed-and-what-we-corrected) |
| 15 | Skill depends on two prompt hints | 81% → 29% / 0.4% / 0.1% | Solid for "relies on" | [C7](#c7-the-skill-rests-on-two-hints) |
| 34 | When a hint contradicts the coordinates, models follow the hint | turns to the false side 81%; false coordinates ignored (84% vs 84%) | Solid | [C7](#c7-the-skill-rests-on-two-hints) |
| 35 | Reward agreement follows success within runs, but doesn't grow over full-view training | rho 0.51 / 0.56, p = 0.002; cosine 0.69 → 0.58 | Solid | [C15](#c15-why-does-the-reward-matter-so-little) |
| 16 | Obstacles known but not used | AUC 0.89; 5% vs 72% success | Exploratory, 16 blocked rooms | [C8](#c8-obstacles-known-but-not-used) |
| 17 | Models fail in the same rooms | same result in 93% of rooms, 69% expected | Solid | [C9](#c9-different-weights-similar-models) |
| 18 | Partial view: runs separate by reward late | CKA gap +0.075, p = 0.016 (uncorrected) | Exploratory | [C10](#c10-partial-view-a-possible-reward-effect) |
| 19 | That gap is one axis, "target in view?" | 55% vs 31% of variance; removing it leaves +0.002 | Exploratory | [C10](#c10-partial-view-a-possible-reward-effect) |
| 20 | Partial-view reward classifier | 0.58, p = 0.24 | Null | [C10](#c10-partial-view-a-possible-reward-effect) |
| 21 | Steering along that axis changes decisions | 2.5–8.7× a random push | Exploratory | [C10](#c10-partial-view-a-possible-reward-effect) |
| 22 | Why: only distance pays while the target is unseen | 8.2% vs 1.0% of reward, p = 0.008 | Solid number, cause untested | [C10](#c10-partial-view-a-possible-reward-effect) |
| 23 | Swapping states between models (stitching) | flips at most 0.2% of decisions, even with a model's own state | Failed (no power) | [D](#part-d-what-failed-and-what-we-corrected) |
| 24 | Probe directions move, information stays | cosine to original 0.35–0.62 after noise correction | Exploratory | [C11](#c11-probe-geometry-the-information-stays-its-directions-move) |
| 25 | Reward effect on probe directions | full: smallest corrected p 0.60; partial: 0.18 | Null | [C11](#c11-probe-geometry-the-information-stays-its-directions-move) |
| 26 | CKA of 89 models by success | layer 21: 0.87 / 0.85 / 0.79 | Solid, but skill and training time are mixed | [C12](#c12-all-pairs-similarity-of-89-models) |
| 27 | 1.5B model learns both views | 10% → 84–92% full; 22% → 74–84% partial | Reported | [C13](#c13-smaller-models-15b-and-3b) |
| 28 | Distance shaping keeps the optimum, semantic doesn't | semantic changes it in 7–8 of 10 rooms | Reported (exact computation) | [C14](#c14-the-tabular-study-exact-optima-and-q-learning) |
| 29 | Distance shaping speeds up Q-learning | 83.8% vs 72.1% success at 50k steps | Reported | [C14](#c14-the-tabular-study-exact-optima-and-q-learning) |
| 30 | On the same games, the two rewards send similar training signals when any attempt succeeds | cosine 0.91–0.98 full, 0.90–0.97 partial; 0.03 / 0.24 when all 8 fail | Solid | [C15](#c15-why-does-the-reward-matter-so-little) |
| 36 | On the same games, the two rewards' weight gradients agree when any attempt succeeds | cosine 0.97 full, 0.95 partial; all rooms 0.83 / 0.94 | Solid for rooms with a success (0.92–1.00 at every checkpoint, mean over runs); over all rooms it is mixed at iteration 32 in the full view | [C15](#c15-why-does-the-reward-matter-so-little) |
| 31 | Models don't follow their own reward where the rewards disagree | 144 conflict rooms; semantic regret p = 0.29 / 0.66 / 0.48 | Null | [C15](#c15-why-does-the-reward-matter-so-little) |
| 32 | The partial-view gap is a stretched "target in view?" split | gap +0.075 → +0.004 once removed, fitted on other rooms | Exploratory | [C15](#c15-why-does-the-reward-matter-so-little) |
| 33 | Ten models solve little more than one | 81% → 88% of rooms full view; independent failures would give 100% | Solid | [C15](#c15-why-does-the-reward-matter-so-little) |

## 3.2 Evidence that the results are real

We rechecked these for this document ([D1](PROJECT_REFERENCE_DATA.md#d1)):

| Check | Result |
|---|---|
| Recomputed success from 20,496 saved evaluation games (47 training runs, pilots included) | all 419 logged success rates match |
| Success is decided by the game, not by the model saying it finished | every success flag matches the game's final reward |
| Rooms used for training (numbers 100,052–199,974 in the 156,928 training games we replayed) vs test rooms (0–49 and 1000–1249) | no overlap |
| Room overlap between the runbook's seven datasets, or with training | none |
| All full-view probing runs read the same 2,445 states | identical files (same hash) |

Safeguards built into the work:
- **The model never sees the reward or hidden state.** Shaping is computed from the true game state but only used in the update.
- **Probes are tested on rooms they were not fitted on.** All states of one room stay on the same side of the split.
- **The training run is the unit of statistics** for reward claims, not the prompt. With 2,445 prompts from one pair of models, almost anything looks significant.
- **Positive controls.** The classifiers that can't find the reward do find the training stage.
- **Nothing is overwritten.** The launcher refuses to reuse a results folder. Failed attempts are kept and listed in [Part D](#part-d-what-failed-and-what-we-corrected).

**What these checks don't cover.** Two of the runbook's own checks failed and are reported as failed: a dataset balance target, and an exact-match audit of extracted activations ([C6](#c6-the-runbook-stricter-tests-in-the-full-view)). We did not recheck the 1.5B/3B or tabular results from raw logs.

**Is the prompt a cheat?** The full-view prompt tells the model each object's relative position and what is in front of it. Both follow from the coordinates it also gets, so no hidden information leaks. But the hints do part of the thinking for the model, which is why we tested removing them ([C7](#c7-the-skill-rests-on-two-hints)).

## 3.3 Numbers not to use

| Don't use | Why | Use instead |
|---|---|---|
| "Noise floor" similarities in the auto-generated `results/report/REPORT.md` | they include `semantic_seed2_rep`, a run stuck at 0% success | the branching design ([C4](#c4-full-view-the-search-for-a-reward-effect)) |
| Partial-view classifier p = 0.47 | permutation bug | p = 0.24 |
| The 3-vs-3 partial-view analysis | too few runs; replaced | the 5-vs-5 analysis ([D10](PROJECT_REFERENCE_DATA.md#d10)) |
| `patching_run` and `analysis_patching` in the main runbook folder | failed the same-prompt control | the retries named in `accepted_attempts.json` |
| Figures in `results/cka_matrix_7b/` | drawn before a bug fix | `results/cka_matrix_7b_v2/` |
| Seed-0-only claims (sections 2–3 of [probing.md](probing.md)) | did not replicate | the 5-seed results |
| Conclusions read off the PCA pictures | the top 3 components hold under 5% of each probe direction on average | the full-space cosines ([D17](PROJECT_REFERENCE_DATA.md#d17)) |
| `distance_strong_seed1` at iteration 64 | the run had collapsed at that checkpoint (0%) | iteration 32 |
| Action numbers of `branch_f0_semantic_r1` in the edit-sensitivity table (0.00) | this run's first answer is usually malformed | its whole-game success (82%) |

---

# Part A: setup

## A1. The task

- **Environment:** `BabyAI-PickupDist-v0` (MiniGrid 3.2.0). A 7×7 grid including walls, so 5×5 usable cells, with 5 objects (balls, boxes, keys).
- **Mission:** names one object by color, type or both: "pick up the green key", "pick up a key", "pick up a red object". Several objects can match.
- **Actions:** `TURN_LEFT`, `TURN_RIGHT`, `MOVE_FORWARD`, `PICKUP`, `DROP`. Picking up a wrong object does not end the game.
- **End:** picking up a matching object, or 49 steps.
- **Game reward:** 1 − 0.9 × steps/49 on success, else 0.
- **Output format:** one JSON object, `{"action": "TURN_LEFT"}`, with no reasoning text. A malformed answer gets up to 2 retries with a correction note. After that the game ends as `invalid_termination`.

## A2. What the model sees

**Full view** (`full_text`): the whole room, no history. A real prompt (room 0, step 2), without the system text that lists the actions:

```
Mission: pick up the green key

Current state (north is up):
You are at column 3, row 4, facing west. (Columns grow to the east, rows grow to the south. Walls are columns 0 and 6 and rows 0 and 6.)
Directly in front of you (column 2, row 4): red ball
You are carrying: nothing
Objects in the room:
- yellow key at column 1, row 4 (2 steps ahead)
- green key at column 1, row 5 (2 steps ahead, 1 step to your left)
- red ball at column 2, row 4 (1 step ahead)
- yellow ball at column 3, row 1 (3 steps to your right)
- purple box at column 5, row 5 (2 steps behind you, 1 step to your left)
```

**Partial view** (`text`): only a 7×7 area, up to 6 cells ahead and 3 to each side, plus the last 4 (view, action) pairs. The current step looks like this:

```
Current step 2 observation:
You are facing: west
You are carrying: nothing
Cell in front of you: red ball
Visible objects:
- red ball: 1 step ahead
- yellow key: 2 steps ahead
- yellow ball: 3 steps to your right
- green key: 2 steps ahead, 1 step to your left
Nearest wall: ahead 3 steps, left 2 steps, right not visible
```

The partial view is the *easier* start for the untrained model (77% vs 15% on the same 250 rooms). It gives relative positions only, has a history, and differs in wording.

## A3. The rewards

Both add a dense term to the game reward ([training/rewards.py](../training/rewards.py)).

**Distance** (coefficient 0.5). Let d(s) be the fewest actions until the agent faces a matching object, found by exact search. Each step pays 0.5 × (progress in d, divided by the starting distance). Steps toward the target pay and steps away cost. A successful game earns +0.5 in total from shaping.

**Semantic** (coefficient 1.0). Pays for events; distance plays no role.

| Event | Reward |
|---|---|
| First time facing an object that matches the mission | +0.3 |
| First time facing an object that shares one of two named attributes | +0.1 |
| Picking up a wrong object | −0.15 if it shares one attribute, else −0.3 |
| Dropping a wrong object | +0.15 |

**Sparse:** the game reward only. **Strong:** the same shaping with 4× coefficients (2.0 and 4.0).

Our expectation at the start was that distance models would encode geometry more strongly, and semantic models would encode object matching more strongly.

## A4. Model and training

| Setting | Value |
|---|---|
| Model | Qwen2.5-7B-Instruct (28 layers, 3,584-dimensional states), bf16 |
| What is trained | LoRA adapters, rank 64, alpha 128, on all attention and MLP projections |
| Algorithm | GRPO: play K = 8 games in each of 8 rooms, then favor games that beat their own room's average |
| Full view only | GiGPO adds a step-level term, which compares steps taken from exactly the same state (discount 0.95) |
| Sampling | temperature 1 in training, greedy in evaluation |
| Optimizer | AdamW, learning rate 2e-5, 1 pass, minibatch 128, ratio clip 0.2, gradient norm 1.0, no KL penalty |
| Length | up to 80 iterations (64 games each), 40 for branches. Main, strong and partial-view runs stop after 3 iterations in a row with nothing to learn from |
| Checkpoints | iterations 0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 80 |
| Hardware | one 71 GB slice of an H200 GPU per run, at most 3.2 hours per real run |
| Software | Python 3.11, vLLM 0.18.1, transformers 4.57.6, torch 2.10.0, peft 0.21.3 |

### The two views are not a matched pair

| | Full view | Partial view |
|---|---|---|
| Credit assignment | episode + step level (GiGPO) | episode level only |
| Malformed outputs in training | trained on, with the step's advantage | dropped |
| History in prompt | none | last 4 steps |
| Iteration analyzed | 32 (the last one every run reached) | 80 |

So compare rewards *within* a view. Differences *between* views can't be pinned on observability.

## A5. All training runs

47 runs on styx: 42 real ones and 5 pilots or smoke tests. Per-run settings and success are in [D2](PROJECT_REFERENCE_DATA.md#d2).

| Group | Runs | Purpose |
|---|---|---|
| Main, full view | 5 distance + 5 semantic (seeds 0–4) | the basic comparison |
| Strong | 3 + 3 with 4× shaping | is the contrast just too weak? |
| Identical reruns | distance and semantic seed 2, again | how much does pure chance matter? |
| Warm-ups | 2 sparse runs of 8 iterations (families f0, f1) | shared starting points |
| Branches | 2 families × {distance, semantic, sparse} × 2 sampling seeds = 12, to iteration 40 | the cleanest reward test |
| Partial view | 5 distance + 5 semantic (seeds 0–4) | the same question with limited sight |
| Pilots | map, text, partial, 2 smoke tests | checking the machinery |

"Seed" changes the training rooms, the sampling and the LoRA initialization together.

---

# Part B: measurements and statistics

**Where we look.** The hidden state at the last prompt token, right before the model writes its action, at each of 28 layers (plus the embedding layer).

**What the models read:**

| State set | Size | Used for |
|---|---|---|
| Original probe states, full view | 2,445 states from rooms 0–249, agent placed at random, states facing an object oversampled | probing, update analysis, probe geometry, CKA matrix |
| Balanced set (full or partial wording) | 2,400 states from rooms 2000–5999 (1,440 train / 480 validation / 480 test) | runbook, partial view, time course |
| Controlled edits | 500 rooms × 6 versions | sensitivity |
| Wording set | 300 states × 3 wordings | hints |
| Patching pairs | 200 | activation patching, stitching |
| SAE bank | 9,970 states | sparse autoencoder |
| Behavior rooms | 250 rooms, 1000–1249 | whole-game success |

**Methods in plain words:**

| Method | What it answers |
|---|---|
| **Linear probe** | Can a simple linear readout recover a concept (such as the target's direction) from the hidden state? Shows information is there, not that it is used |
| **CKA** | How similar is the arrangement of states in two models? 1 = the same up to rotation and scale. Ignores constant shifts |
| **RSA** | Do two models agree on which pairs of states are similar? |
| **CKNNA, mutual k-NN** | The same question for each state's nearest neighbours only |
| **Update overlap** | Do two training runs change the hidden states along the same directions? |
| **Signature reliability** | Take the average difference between two rewards in one half of the runs, and again in the other half. Do they agree? 0 = no shared signature |
| **Held-out-run classifier** | Learn "which reward?" from some runs, then test on a run it never saw |
| **Perturbation, edits** | Change one thing in the room. How much do the hidden state and the action change? |
| **Activation patching** | Put the hidden state from prompt B into prompt A. Does the answer move toward B's? |
| **Steering** | Push the hidden state along a direction. Does the action change? |
| **Reward gap** | Mean CKA of same-reward pairs minus mean CKA of different-reward pairs. Above 0 = the reward separates the runs |

**Concepts probed:**

| Name | Meaning | Type |
|---|---|---|
| `dist` | fewest actions until facing a target | number (scored by R²) |
| `target_dir` | target is ahead / behind / left / right | 4 classes |
| `front_match` | cell in front holds a target / a wrong object / nothing | 3 classes |
| `n_targets` | how many objects match the mission (1 / 2 / 3+) | 3 classes |
| `target_closer` | is a target closer than every wrong object? | 2 classes |
| `target_type`, `target_color` | the target's type or color when the mission doesn't say it | 3 / 6 classes |
| `opt_action` | the best next action | 4 classes |
| `facing` | compass direction, written in the prompt (a control) | 4 classes |
| `target_visible` | is the target in view? (partial view only) | 2 classes |
| `route_blocked` | would removing the other objects shorten the route by 2 or more actions? | 2 classes |

**Statistics:**
- **Reward tests** shuffle the reward labels of whole runs. With 5 vs 5 runs there are 252 ways to split them, so the smallest possible p is 0.004 one-sided and 0.008 two-sided. With 3 vs 3 it is 0.05 and 0.1.
- **The CKA-gap p-values are one-sided and not corrected** for testing several layers.
- **Probe-geometry p-values** are two-sided and also given corrected for multiple tests.
- **Bootstrap intervals over rooms** describe one fixed set of models. They don't say what a new training run would do.
- **Evaluation noise:** 50 rooms give about ±6–7 points (one standard error). 250 rooms give about ±2–3.

---

# Part C: results

## C1. Before training: what can the untrained model do?

| Observation | History | Greedy success (rooms 0–49) | Sampled success (8 rooms × 8 games) |
|---|---|---|---|
| ASCII map of the room | none | **0%** | 0% |
| Full text list | none | **20%** | 67% |
| Partial text view | all steps | 64% | 78% |
| Partial text view | last 4 steps | 70% | 80% |

- **With the map the model walks into walls:** over 99% of its greedy actions are `MOVE_FORWARD`.
- **Sampling beats greedy in the full view,** because a greedy model without history repeats the same mistake until time runs out.
- **The 67% is a lucky set of 8 rooms.** Over the first iteration of 18 full-view runs, sampled success averaged 47% (range 30–83%).
- **A small format test** (4 rooms × 8 sampled games) gave: grid only 0%, text only 75%, both 38%, both plus a rule about bumping 63%. The raw games of that test were not kept, so treat it as a note.
- **The same untrained model scored 20% in the baseline job and 22% at iteration 0 of training** on the same 50 rooms. That is one game, from numerical differences between jobs.

![formats](../results/figures/observation_formats.png)

Data: [D2](PROJECT_REFERENCE_DATA.md#d2).

## C2. Training results

**Main comparison** (250 rooms never used in training, greedy play, 5 runs per reward):

| | Untrained | Distance | Semantic | Distance − semantic [95% CI over runs] |
|---|---|---|---|---|
| Full view, iteration 32 | 15.2% | 80.0% | 81.8% | −1.8 [−6.2, +2.5] |
| Partial view, iteration 80 | 76.8% | 90.3% | 89.2% | +1.1 [−3.8, +6.1] |

**Branches at iteration 40** (full view, 4 runs per reward, 250 rooms): distance 82.3%, semantic 82.5%, **sparse 84.0%**. This task doesn't need dense rewards.

**Last evaluation during training** (50 rooms):
- **Main full-view runs:** 72–92%.
- **Strong runs:** 70–92%.
- **Branches:** 76–92%.
- **Partial-view runs:** 84–92%.
- **Reruns:** 86% for distance and 0% for semantic.

**How they play:**
- **Full view:** 86% of won games use the fewest possible actions (untrained: 82% of its few wins). Partial view: 81% (untrained 40%).
- **Full-view failures are loops** in 97% of cases. A model without memory that plays greedily must loop if it fails.
- **Partial-view failures are mostly invalid actions.** 70% of all failed games end because the model keeps writing actions that don't exist, such as `GO_TO blue box` (untrained: 2%). This varies a lot between runs, from 0% to 100% of a run's failures.
- **Seed 0 looked like a behavior difference:** at the end of training the distance model made 408 turns in 50 games and the semantic model 211. Single runs like this don't support a reward claim.

**Malformed outputs in training.** In the full-view runs these were trained on with the step's advantage, which can reward them inside winning games. The average rate per run ranges from 0.2% to 42% (`semantic_seed4` 42%, `distance_seed3` 15%, `semantic` 12%, the other main runs under 10%). It is a real difference between runs, unrelated to our question.

![training curves](../results/figures/training_curves.png)

Data: [D2](PROJECT_REFERENCE_DATA.md#d2) (every run and checkpoint), [D8](PROJECT_REFERENCE_DATA.md#d8)–[D10](PROJECT_REFERENCE_DATA.md#d10) (250 rooms), [D16](PROJECT_REFERENCE_DATA.md#d16) (how games end).

## C3. Training is fragile

- **Identical settings, different fates.** We reran distance and semantic seed 2 with the same configuration. The first batch of games had the same success (41%). After one update the paths split.
- **Early collapse.** Some runs stop using `PICKUP` and drop to 0%:

| Run | What happened (greedy success on 50 rooms) |
|---|---|
| `semantic_seed2` | 0% at iterations 1–4, recovered to 88% |
| `semantic_strong_seed2` | 0% until iteration 16, recovered to 88% |
| `distance_seed2_rep` | 0% until iteration 24, recovered to 86% |
| `semantic_seed2_rep` | 0% at every checkpoint, **never recovered** |

- **Late collapse.** `distance_strong_seed1` fell to 0% sampled success at iterations 59–65, writing broken JSON, and came back to 100% by iteration 68. `partial_semantic_s4` dropped to 8% and 16% at iterations 12 and 16 and recovered.
- **Warm starts help.** None of the 12 branches, which start from a shared 8-iteration warm-up, collapsed. They still dip: the worst single iteration of each run had 34–63% sampled success.
- **Warm-started runs are more alike:** CKA at layer 24 about 0.90, against about 0.76 for independent runs.
- **Likely cause, untested:** the first updates are too large (learning rate 2e-5, no KL penalty) and `PICKUP` is rare early on.

![early collapse](../results/figures/early_collapse.png)

## C4. Full view: the search for a reward effect

We tested this in many ways. They agree: no detectable effect.

### The false alarm (seeds 0 and 1)
Distance minus semantic in probe score (points, averaged over layers 19–28, 95% interval over 50 test rooms):

| Concept | Seed 0, iteration 80 | Seed 1, iteration 64 |
|---|---|---|
| target direction | **+6.7 [+4.2, +9.0]** | **−3.4 [−5.8, −0.9]** |
| best action | **+5.4 [+3.1, +7.7]** | −1.8 [−4.6, +1.2] |
| number of targets | +0.9 [−1.6, +3.5] | **+4.9 [+2.3, +8.0]** |
| target type | +1.1 [−4.5, +7.3] | **+9.1 [+2.9, +15.5]** |

Both seeds show "significant" effects, and they disagree. The same happens in seeds 2–4: for target direction at the last shared checkpoint, seed 3 says +5.7 and seed 4 says −4.7. Across all 5 seeds at iteration 32, none of the 9 probe-score differences is significant in a run-level test.

![seed vs reward](../results/figures/seed_vs_reward.png)

### Tests on the 5 + 5 independent runs (iteration 32)

| Test | Result | Reading |
|---|---|---|
| CKA, layer 24 (balanced states) | same reward 0.802, different reward 0.823 | gap in the "wrong" direction, p = 1.0 |
| CKA, layers 13 / 19 / 28 | gaps −0.001 / −0.010 / −0.023, p = 0.65 / 0.60 / 0.98 | nothing |
| CKA, layer 24 (original states) | 0.752 vs 0.773, p = 0.88 | nothing |
| RSA, layer 24 | 0.659 vs 0.693, p = 0.88 | nothing |
| Update overlap, layer 24 | 0.598 vs 0.601, p = 0.50 | nothing |
| Signature reliability, layer 24 | −0.18, p = 0.68 | no shared signature |
| Classifier, original states | 0.32–0.39 (chance 0.5), p = 0.68–0.87 | can't name the reward |
| Classifier, balanced states | 0.51, p = 0.35; adjusted for skill 0.51 | can't name the reward |
| **Control: training stage, iteration 4 vs 32** | **0.82–0.86, 16–18 of 20 right, p = 0.032** (the smallest possible) | the test can find a real signal |
| **Control: which seed is this?** | **1.00** (chance 0.2) | every run has its own fingerprint |
| Same top action | 0.870 vs 0.871, p = 0.57 | same decisions |
| Neighbourhood similarity (CKNNA), layer 24 | 0.942 vs 0.947, p = 0.87 | nothing |

One control is weaker than it looks. The *reliability* version of the training-stage control reached only 0.32 (p = 0.16) in the main design, so that particular test has limited power. The classifier control is the convincing one.

![reward vs stage](../results/figures/reward_vs_stage.png)

CKNNA in both views (the partial view is [C10](#c10-partial-view-a-possible-reward-effect); p-values not corrected):

![CKNNA](../results/figures/cknna_same_vs_cross.png)

### Stronger contrast (4× shaping, 3 + 3 runs)
Reliability −0.04 (p = 0.43), CKA 0.819 same vs 0.852 different (p = 0.75), classifier 0.28–0.50 at layers 19–28. At layer 13 the classifier got 5 of 6 runs right, with p = 0.14. With 3 seeds that is the smallest p possible in this test, so it is a weak design.

### The branching design (the cleanest test)
Branches of one family share the starting weights, optimizer state and training rooms. They differ only in the reward, or only in the sampling dice.

| Pairs that differ only in | CKA, layer 24 | RSA |
|---|---|---|
| the sampling seed | 0.905 | 0.855 |
| the reward (distance vs semantic) | 0.890 | 0.845 |

- **Reward:** reliability −0.28, p = 0.87. Same level vs different level: 0.894 vs 0.895, p = 0.67.
- **Dense vs sparse:** reliability −0.08, p = 0.47. CKA 0.899 vs 0.899, p = 0.38.
- **Probe scores:** 0 of 18 tests significant.

![branching](../results/figures/branching_similarity.png)

### Over training
At none of 11 checkpoints from iteration 1 to 80 is there a significant reward gap in the full view ([D12](PROJECT_REFERENCE_DATA.md#d12)). From iteration 48 on there are fewer semantic runs, because some stopped early.

Data: [D3](PROJECT_REFERENCE_DATA.md#d3)–[D9](PROJECT_REFERENCE_DATA.md#d9).

## C5. What RL does to every full-view model

**Where the change is.** CKA between untrained and trained models (iteration 32) is 0.99 over layers 1–13 and 0.55–0.77 over layers 18–28, depending on the run.

![CKA by layer, all seeds](../results/figures/cka_by_layer_all_seeds.png)

**Early layers do change, by a constant.** Every run adds an offset there that is the same for all states. CKA ignores it. This corrected our first reading, that early layers were "untouched".

| Layer | Constant shift relative to the state's size | Overlap of two runs' top-16 update directions (chance 0.0045) | Share of the update in the untrained model's top 64 directions (chance 0.018) |
|---|---|---|---|
| 13 | 0.13 | 0.45 | 0.50 |
| 19 | 0.20 | 0.51 | 0.62 |
| 24 | 0.42 | 0.60 | 0.66 |
| 28 | 0.50 | 0.64 | 0.72 |

The first and last columns were never saved as a result file, so we recomputed them from the stored hidden states for this document. They match.

- **The updates share directions,** whatever the reward. Directions learned from the *other* runs explain 55–61% of a held-out run's update, against 72–78% for its own top 16.
- **They are mostly directions the untrained model already uses.** About two thirds of the update at layer 24 lies in its top 64 of 3,584 directions.

**What the models react to** (400 states with controlled edits; untrained → mean of the trained models):

| Edit | Hidden-state change | Action changes |
|---|---|---|
| move the target (matters) | 0.76 → 0.70 | 0.47 → 0.54 |
| change the mission (matters) | 0.93 → 0.88 | 0.56 → 0.64 |
| move another object | 0.42 → 0.32 | 0.16 → 0.10 |
| recolor another object (irrelevant) | 0.17 → 0.10 | 0.07 → 0.02 |

When moving the target changes the best action, trained models change their action 84% of the time (untrained 66%). When it doesn't, they change it 25% of the time (untrained 30%). Distance vs semantic: p = 0.52–0.98 for every edit.

**What was readable before and after** (probes, averaged over layers 19–28, untrained model): facing 99.6%, object in front 99.9%, target closer 91%, best action 84%, number of targets 84%, target direction 79%, target type 70%, distance R² 0.71, target color 23% (guessing 20%). Target color improved by up to 17 points in some runs and not at all in others.

Data: [D3](PROJECT_REFERENCE_DATA.md#d3)–[D7](PROJECT_REFERENCE_DATA.md#d7).

## C6. The runbook: stricter tests in the full view

Shriaan wrote a detailed analysis plan with rules fixed in advance. We ran a reduced version on the existing models, with nothing retrained: 7 new datasets, 75 checkpoints played on 250 rooms, and hidden states from 37 models.

**The verdict under its fixed rule is `INCONCLUSIVE`.** One required test could not count, because the sparse autoencoder failed its quality check.

| Condition set in advance | Met? |
|---|---|
| Reward difference exceeds same-reward variation | no |
| Difference remains in pairs matched for skill (5 points) | no |
| Held-out-run classifier works | no |
| A sparse-autoencoder feature replicates | not available (SAE failed) |
| Patching passes its controls and replicates | **yes** |

**Findings:**
- **CKA, distance vs semantic branches** (layer 24, iteration 40): extra dissimilarity beyond same-reward copies −0.026, +0.017, −0.000, +0.012.
- **The starting point matters, the reward doesn't.** Update overlap within a family is 0.55 (same reward) vs 0.57 (other reward). Across families it is 0.40 vs 0.40.
- **Concept probes** (layer 24): the distance − semantic difference flips sign between the two families for 5 of 6 concepts. Target color leans semantic in both (−0.10 and −0.03).
- **Simple word patterns are strong baselines.** A text-only classifier (TF-IDF) reads target color better than the hidden state does (0.74 vs 0.53) and matches it on target type (0.79 vs 0.79).
- **Edits:** trained models separate meaningful from harmless edits more than the untrained one (0.59–0.90 vs 0.54). No edit differs by reward (all corrected p ≥ 0.13).
- **Wording:** first-action accuracy (distance branch f0 r0) is 0.83 with the normal prompt, 0.86 with shuffled object order, and 0.42 with coordinates only (untrained 0.59 / 0.61 / 0.40).
- **Patching** (layer 24, chosen in advance): inserting the state from a prompt with a different mission moves the answer toward that mission in all 4 models (+0.05 to +0.13 log-odds, q < 0.05). Inserting a "roadblock" state does not (q ≥ 0.077). The effect is small at layer 24. It is larger at layers 20–21 (+0.19 to +0.70), but there the random-vector and unrelated-prompt controls are also sizeable.

**Checks that failed and are recorded as failed:**
- **Balanced dataset:** blocked routes are only 19% of rows, and the first-action balance gap is 0.11 against a limit of 0.10.
- **SAE dataset:** 9,970 rows instead of 10,000, because the target is walled in in 15 rooms.
- **Extraction audit:** re-running prompts one at a time gives a cosine of at least 0.9967, but the plan required 0.999. Rounding depends on which prompts share a batch. Every model saw the same batches.

![runbook CKA](../results/figures/runbook_cka_by_layer.png)
![patching](../results/figures/runbook_patching_by_layer.png)

Data: [D8](PROJECT_REFERENCE_DATA.md#d8), [D9](PROJECT_REFERENCE_DATA.md#d9). More: [representation_analysis.md](representation_analysis.md), and deviations from the plan in [analysis/full/README.md](../analysis/full/README.md).

## C7. The skill rests on two hints

We removed sentences from the prompt at test time and replayed 250 rooms with the 10 main full-view models (iteration 32). The coordinates stay, so the removed facts can still be worked out.

| Prompt | First action optimal | Reaches the target | Picks up when facing it | Success | Untrained success |
|---|---|---|---|---|---|
| normal | 87% | 82% | 99% | **81%** | 15% |
| no relative positions | 48% | 29% | 100% | **29%** | 6% |
| no "directly in front of you" line | 86% | 76% | 0% | **0.4%** | 0.4% |
| neither | 40% | 7% | 0% | **0.1%** | 0% |

- **Relative positions are for steering. The "in front" line is the trigger for `PICKUP`.**
- **The direction isn't computed inside.** With coordinates only, a probe reads the target's direction at 29% (chance 25%), against 65% with the hints. Untrained: 38% and 69%.
- **What this doesn't show:** the models never trained without hints, so we know what they rely on, not what they could learn.

**When a hint contradicts the coordinates, the models follow the hint.** Deleting text makes an unusual prompt, so we also kept every sentence and made one of them false (untrained model and the same 10 models; first action only; rooms never used in training):

| Situation | Prompt | Untrained | After RL (range over runs) |
|---|---|---|---|
| Best move is to turn toward the target (796 states) | normal: turns to the real side | 85% | 81% (72–87) |
| | **target's left/right swapped, coordinates true: turns to the false side** | 83% | **81%** (72–88) |
| | another object's left/right swapped (control): turns to the real side | 82% | 81% (73–87) |
| Same, where the mirrored cell is free (98 states) | **coordinates false, hint true: turns to the side the hint says** | 87% | **84%** (78–90) |
| Target directly in front (454 states) | normal: picks up | 38% | 99% (93–100) |
| | **"in front" line says "empty floor": picks up** | 17% | **18%** (0–50) |
| Nothing in front (719 states) | normal: picks up | 0% | 0% |
| | **"in front" line names the target: picks up** | 5% | **90%** (62–100) |
| | "in front" line names a wrong object (control): picks up | 0% | 0% (0–4) |

- **Turning follows the left/right phrase and ignores the coordinates,** before RL as much as after. RL did not create this shortcut.
- **RL did create the pickup rule:** "the line in front names the target, so pick up" (5% → 90% when the line is false).
- **It is selective:** false statements about other objects change almost nothing.
- **No reward difference** (p = 0.10–1.00).

![hints](../results/figures/paper_hints.png)

Data: [D16](PROJECT_REFERENCE_DATA.md#d16).

## C8. Obstacles: known but not used

*Exploratory.* A route is "blocked" if removing the other objects would shorten it by 2 or more actions.

| Full view | Untrained | After RL (10 runs, 95% CI) |
|---|---|---|
| "Blocked" readable at layer 24 (AUC, comparing states at equal distance) | 0.89 | 0.89 [0.89, 0.90] |
| Word patterns in the prompt alone | 0.80 | – |
| Right first action, open route | 58% | 74% [71, 77] |
| Right first action, detour needed (101 states) | 27% | 29% [23, 35] |
| Walks straight at the obstacle instead | 68% | 66% [60, 72] |
| Whole games, open rooms (92 rooms, 5–11 actions) | 7% | 72% [68, 77] |
| Whole games, blocked rooms (16 rooms, 5–11 actions) | 0% | 5% [2, 8] |

- **Partial view:** 89% of open and 41% [31, 51] of blocked rooms (untrained 65% and 25%). First actions when a detour is needed are still poor: 13% → 16%.
- **Reward effect on blocked rooms:** +5 points full view (p = 0.12), −2 points partial view (p = 0.89). Nothing.
- **A possible reason is too little to learn from.** Only 7% of solvable training rooms are blocked. GRPO learns from groups with both wins and losses. Late in training that is 11% of blocked-room groups in the full view and 49% in the partial view.
- **Caveats:** there are only 16 blocked test rooms, and part of the 0.89 may be shallow, since words alone give 0.80. A probe for the correct *detour action* did worse than always guessing one action (0.46 vs 0.63), so we claim nothing about that.

![known vs used](../results/figures/paper_know_vs_do.png)
![obstacles](../results/figures/paper_obstacles.png)
![obstacles in training](../results/figures/paper_obstacles_training.png)
![example](../results/figures/paper_example_blocked_room.png)

Data: [D16](PROJECT_REFERENCE_DATA.md#d16).

## C9. Different weights, similar models

Mean similarity of what training changed, between two runs:

| Level | Full, different seeds | Full, same seed + other reward | Partial, different seeds | Partial, same seed + other reward |
|---|---|---|---|---|
| LoRA weight update (cosine) | 0.002 | 0.163 | 0.003 | 0.205 |
| Hidden-state change, layer 13 | 0.27 | 0.34 | 0.29 | 0.31 |
| Hidden-state change, layer 24 | 0.41 | 0.55 | 0.48 | 0.46 |
| Change in action preferences | 0.64 | 0.64 | 0.65 | 0.65 |
| Same top action | 0.87 | 0.88 | 0.78 | 0.81 |

- **The seed sets the weight direction.** The reward doesn't: no layer shows more similar updates within a reward than across.
- **Update size:** distance 2.58 vs semantic 2.25 in the full view (p = 0.18), and 2.97 vs 2.86 in the partial view (p = 0.39).
- **Same rooms, same failures.** Two full-view models get the same result in 93% of rooms, against 69% if they were independent. All 10 solve 68% of rooms and none solves 12%. Partial view: 92% vs 82%, 73% and 2%.
- **RL amplifies existing directions.** The untrained model's top 8 directions (of 3,584) hold this share of the state-dependent change at layer 24:

| | Distance | Semantic | Random 8 directions |
|---|---|---|---|
| Full view | 41% | 33% | 0.2% |
| Partial view | 41% | 35% | 0.2% |

- **Over half of each change is one constant shift,** the same for every state (54–63%).
- **Readouts transfer.** One model's probes and action readout, applied to another model's states after a rotation, work about equally well within and across rewards. Full view: concepts 0.933 vs 0.938, decisions 0.924 vs 0.917. Partial view: 0.959 vs 0.955 (p = 0.07) and 0.834 vs 0.832.

![same rooms](../results/figures/paper_same_rooms.png)

Data: [D13](PROJECT_REFERENCE_DATA.md#d13), [D14](PROJECT_REFERENCE_DATA.md#d14), [D9](PROJECT_REFERENCE_DATA.md#d9), [D10](PROJECT_REFERENCE_DATA.md#d10).

## C10. Partial view: a possible reward effect

*Exploratory.* We first ran 3 vs 3 runs, saw a hint (gap +0.127, classifier 0.80, p = 0.20), and added 2 more seeds per reward. With 5 vs 5 the gap shrank but stayed, and the classifier fell to 0.58.

**The runs separate by reward, late and only in late layers** (iteration 80):

| Layer | Same-reward CKA | Cross-reward CKA | Gap | p (one-sided, uncorrected) |
|---|---|---|---|---|
| 13 | 0.986 | 0.987 | −0.001 | 0.86 |
| 19 | 0.905 | 0.906 | −0.002 | 0.48 |
| 24 | 0.841 | 0.766 | **+0.075** | **0.016** |
| 28 | 0.804 | 0.750 | **+0.054** | **0.032** |

Correcting for the four layers gives 0.063 (Bonferroni) or 0.048 (max statistic, [C15](#c15-why-does-the-reward-matter-so-little)), so it is borderline. We also chose to study it after looking.

**Over training:** no gap up to iteration 32 (p ≥ 0.16), then +0.065, +0.069 and +0.075 at iterations 48, 64 and 80 (p = 0.048, 0.032, 0.016). These three are the same runs, so they are not independent confirmations.

![time course](../results/figures/timecourse_reward_gap.png)

**Most of the gap is one axis: "is the target in view?"** Share of layer-24 variance along it:

| Untrained | Iteration 8 (distance / semantic) | Iteration 80, distance | Iteration 80, semantic |
|---|---|---|---|
| 24% | 26% / 27% | **55%** (runs: 63, 35, 66, 60, 50) | **31%** (runs: 20, 32, 27, 47, 28) |

- **Difference:** p = 0.016.
- **Removing this axis** from every model shrinks the gap from +0.075 to +0.002 (p = 0.31). Controls don't: removing the largest component leaves +0.160, "target in front" leaves +0.034, and "route blocked" leaves +0.021.
- **Within one kind of state there is no gap,** neither among target-visible states nor among target-hidden ones.
- **Robust within these runs:** it holds at layers 24 and 28, on two separate sets of states, and at iterations 48, 64 and 80 (p = 0.016–0.040).
- **Leave-one-run-out:** the axis share alone names the reward of 8 of 10 runs. The misses are distance seed 1 and semantic seed 3.
- **Not just "changed more":** distance runs do drift further from the untrained model. After accounting for that, the reward still adds +0.042 (p = 0.032).

**Tests that found nothing in the partial view:**
- **Reward classifier on held-out runs:** 0.58, p = 0.24. Its training-stage control reached 0.99.
- **Same decisions:** top-action agreement 0.776 within vs 0.795 across rewards (p = 0.95).
- **Whole games:** success with the target hidden at the start is 82.9% for both. The number of steps until the target is first seen is 1.7 vs 1.6 (p = 0.77).
- **The 12-dimensional subspace that predicts the action:** no gap (p = 0.38). The difference lies outside it.
- **Concept probes:** no concept is consistently better under one reward across the 5 seeds.
- **Edit sensitivity:** the per-seed difference changes sign for every edit.
- **Patching at layer 24:** 1 of 8 tests significant (semantic seed 1, mission swap, q = 0.017).

**Does the model use this axis?** Pushing the hidden state along it at every token changes the top action 2.5–8.7× as often as a random push of the same size. At the largest push, that is 9–14% of decisions for distance models and 22–27% for semantic ones (random 3–4%). The distance-semantic difference is not significant (p = 0.19). Pushes this large may create states the model never normally has.

**Why might distance do this?** We replayed the training games.
- **First idea, not supported:** that visibility explains more of the reward under distance training (1.7% vs 3.3% of return variance, p = 0.18).
- **What does differ:** the share of reward earned while the target is *out of view* is 8.2% for distance and 1.0% for semantic (p = 0.008). That fits the story that "searching vs seeing" matters more under distance training, but we did not test the cause by changing the reward.
- **The axis was already there.** Each trained model's axis points partly along the untrained model's (cosine 0.48 distance, 0.73 semantic, random 0.017). Training stretched the separation 2.1× and 1.5×.

![reward gap](../results/figures/paper_reward_gap.png)

**Don't say partial observability causes this.** The views differ in several other settings ([A4](#the-two-views-are-not-a-matched-pair)).

Data: [D10](PROJECT_REFERENCE_DATA.md#d10)–[D15](PROJECT_REFERENCE_DATA.md#d15).

## C11. Probe geometry: the information stays, its directions move

*Exploratory.* Victor designed the analysis and we ran it on the 7B models with added significance tests. A probe gives a direction in the model that reads a concept. Does training keep that direction?

**Layer 24, mean of 10 runs, held-out rooms** (accuracy averaged over pairs of classes; R² for distance):

| Concept | Untrained | Full view: old probe / refitted | Noise-corrected cosine to the original direction | Partial view: untrained | Partial view: old / refitted |
|---|---|---|---|---|---|
| distance to target (R²) | 0.71 | 0.50 / 0.71 | 0.46 | 0.79 | 0.45 / 0.80 |
| target direction | 0.90 | 0.80 / 0.89 | 0.44 | 0.94 | 0.71 / 0.93 |
| object in front | 1.00 | 0.97 / 1.00 | 0.35 | 1.00 | 0.96 / 1.00 |
| number of targets | 0.88 | 0.80 / 0.89 | 0.62 | 0.89 | 0.74 / 0.90 |
| best action | 0.95 | 0.91 / 0.95 | 0.47 | 0.94 | 0.81 / 0.94 |
| facing | 1.00 | 0.73 / 0.99 | 0.49 | 0.99 | 0.69 / 0.97 |
| target closer | 0.92 | 0.86 / 0.92 | 0.51 | 0.98 | 0.86 / 0.97 |
| target type | 0.79 | 0.64 / 0.79 | 0.59 | 0.81 | 0.65 / 0.75 |
| target color (probe barely works in the full view) | 0.49 | 0.47 / 0.52 | – | 0.72 | 0.58 / 0.73 |
| target in view | – | – | – | 1.00 | 0.91 / 1.00 |

- **Refitted probes work as well as before.** The exception is target type in the partial view (0.81 → 0.75).
- **Old probes get worse,** so the reading directions moved. A probe also moves when refitted on other rooms, so we corrected for that. 1 would mean unchanged. In the partial view the corrected cosines are 0.22–0.56.
- **Reward effect, full view:** none of 99 comparisons per layer survives correction (smallest corrected p: 0.60 at layer 24). Same-reward runs don't move to more similar places than cross-reward runs.
- **Reward effect, 4× shaping:** none detected. With 3 vs 3 runs the smallest possible p is 0.1.
- **Reward effect, partial view:** hints only. At layer 24, 7 of 45 overlaps have p < 0.05 and none survives correction. "Distance to target" and "target closer" overlap 0.07 after distance training and 0.03 after semantic (p = 0.008, corrected 0.40). The full view shows no such difference (0.17 vs 0.16, p = 0.78).

**How this fits with "RL re-weights existing directions".** That result is about where most of the change's *variance* lies. Probe directions lie almost entirely outside those high-variance directions, so both can be true.

![probe rotation](../results/figures/paper_probe_rotation.png)

All 125 graphs: [results/figures/probe_geometry_7b/](../results/figures/probe_geometry_7b/). Method: [probe_geometry.md](probe_geometry.md). Data: [D17](PROJECT_REFERENCE_DATA.md#d17).

## C12. All-pairs similarity of 89 models

Every full-view model against every other: the untrained one plus 88 checkpoints of the 10 main runs. Mean CKA between pairs, grouped by success on 50 rooms (21 models at or above 80%, 68 below):

| Layer | Both ≥ 80% | Both < 80% | One of each |
|---|---|---|---|
| 14 | 0.948 | 0.953 | 0.949 |
| 21 | 0.872 | 0.854 | 0.788 |
| 28 | 0.759 | 0.729 | 0.666 |

- **Models are nearly identical up to about layer 13.** After that, pairs on the same side of 80% are more alike than mixed pairs.
- **Skill and training time are mixed up here.** Most models below 80% are early checkpoints, so this doesn't show that skill makes models similar.
- **Layer 0 is undefined,** because every prompt ends in the same token.
- **Not done for the partial view,** where we saved only 4 layers.

![groups](../results/figures/cka_matrix_7b/groups_thr80.png)
![matrix](../results/figures/cka_matrix_7b/cka_matrix_L21.png)

For a layer slider, download [cka_matrix.html](../results/figures/cka_matrix_7b/cka_matrix.html) and open it in a browser. Data: [D18](PROJECT_REFERENCE_DATA.md#d18).

## C13. Smaller models: 1.5B and 3B

*Reported by Victor; the runs and logs are on the pod cluster.*

**Qwen2.5-1.5B, 3 seeds per condition** (greedy success on 50 rooms, range over seeds, from [probing_1p5b.md](probing_1p5b.md)):

| Condition | Iteration 0 | Iteration 32 | Iteration 80 |
|---|---|---|---|
| Full view, distance | 10% | 68–80% | 84–88% |
| Full view, semantic | 10% | 64–76% | 86–92% |
| Partial view (last 16 steps), distance | 22% | 50–58% | 74–84% |

These runs differ from the 7B ones in three settings, each chosen after a failed pilot:
- **Learning rate 2e-6, not 2e-5.** At 2e-5 the model collapsed after one update and never recovered. At 5e-6 it learned slowly.
- **Malformed outputs are penalized, not dropped.** With dropping, they went from 5% to 53% in two updates.
- **A neutral example answer in the prompt.** With `MOVE_FORWARD` as the example, the 3B model chose it on every step and collapsed after one update.

**3B:** experiments are defined. The pilots ran out of memory with full history or collapsed, and we have no final 3B results.

**Not in this document yet:** the 1.5B representation results (probes, controls, probe geometry, CKA matrix). Those jobs were submitted on pod on Dec 7, and no results are in the repo. If they used the CKA code from before our layer-0 fix, their static matrix pictures need redrawing.

**First baseline** (1.5B, another task: "go to the red ball", prose observations, a pilot on Nov 11): 50% success with direct answers and 80% with chain of thought, where the reasoning mostly copied the prompt's example.

**Curriculum training** across BabyAI levels: the code and a zero-shot experiment file exist, but no results are in the repo.

## C14. The tabular study: exact optima and Q-learning

*By Sandra, on branch `sandra`. Reported from that branch's published tables.* It uses the same task, the same reward formulas and no neural network: 10 fixed rooms (seeds 0–9), 49 actions, discounts 1 and 0.95. The best possible solution is computed exactly, and then a table-based learner is trained: 1,000 main runs of 1 million steps, plus 470 runs with other coefficients and 9 continued to 5 million steps.

**Do the rewards change the best solution?** Rooms (of 10) where the optimal set differs from sparse reward:

| Reward | Discount 1 | Discount 0.95 |
|---|---|---|
| distance (both strengths) | **0** | **0** |
| semantic | 7 | 3 |
| strong semantic (4×) | 8 | 7 |

- **Distance shaping is safe.** At discount 1 this is proven for this setup. At 0.95 it was verified by exact computation in these 10 rooms.
- **Semantic shaping can make a detour optimal.** In room 0 the best route grows from 7 to 14 actions once the coefficient passes 9/7. In room 9 it goes from 4 to 7 to 11 actions, at coefficients 9/49 and 12/49.
- **All optimal solutions still succeed.**

**Does shaping speed up learning?**

| Discount 1 | Success at 50k steps | 200k | 1M | Plays its own reward optimally at 1M |
|---|---|---|---|---|
| sparse | 72.1% | 99.1% | 100% | 30% |
| distance | **83.8%** | 100% | 100% | 47% |
| strong distance | 84.7% | 100% | 100% | 65% |
| semantic | 80.8% | 100% | 100% | 14% |
| strong semantic | 80.7% | 100% | 100% | 13% |

- **Success and optimality are different things.** Everything reaches 100% success, but few runs play optimally for their own reward.
- **Learned behavior doesn't follow the theory sharply.** Around 10 exact switching points, average route length increased in only 3. Among 9 selected strong-semantic runs continued to 5 million steps, none became optimal.
- **Link to our LLM results:** rewards can share an optimum and still change learning speed, or change the optimum while behavior looks the same. So reward, behavior and representation have to be measured separately. The tabular objective is not the same as our GRPO objective, so don't transfer its numbers.

Read on that branch: `docs/final_findings.md`, `docs/general_theory.md`, `docs/combined_research_report.md`. Data: [D19](PROJECT_REFERENCE_DATA.md#d19).

## C15. Why does the reward matter so little?

Four analyses on saved data, run on Dec 7 after an AI-written review of this document suggested them. The main measures were fixed in the code before we saw results. No new training and no GPU. The gradient comparison below came later the same day and did use a GPU.

![reward signal](../results/figures/paper_reward_signal.png)

### The optimizer sees similar signals
GRPO doesn't use rewards directly. It uses *advantages*: how much better a game (or step) did than the others in its group. So we replayed all 156,928 training games of the 42 real runs, scored each with both rewards, and passed both through the training code. The replay reproduces the logged rewards and advantage statistics exactly (difference 0).

| Comparison, mean over runs | Full view | Partial view |
|---|---|---|
| Raw shaping reward per step, correlation | 0.38 | 0.42 |
| **Advantages, distance vs semantic, cosine** | **0.65** | **0.85** |
| Advantages, semantic vs sparse, cosine | 0.89 | 0.90 |
| Same preferred action in a state (chance 0.46–0.48) | 92% | 94% |
| Control: semantic advantages shuffled within the group, cosine | 0.05 | 0.11 |

Where they agree depends on how the 8 attempts in a room went:

| Attempts in the room | Full: cosine | Full: share of groups | Partial: cosine | Partial: share of groups |
|---|---|---|---|---|
| all won | 0.98 | 71% | 0.90 | 70% |
| some won | 0.91 | 10% | 0.97 | 23% |
| **all lost** | **0.03** | 19% | **0.24** | 7% |

- **Plain meaning:** once the model sometimes succeeds, "who won, and how fast?" dominates, and both rewards agree on that. They give unrelated advice only when nobody succeeds.
- **The disagreement isn't negligible in the full view.** All-lost groups carry 52% of distance's squared advantage and 22% of semantic's. So the full-view models *do* receive partly different signals and still end up alike.
- **It doesn't explain the partial-view effect.** There the two signals are more alike, yet the representations separate. The views use different advantage rules, so their cosines aren't directly comparable.
- **4× shaping barely changes it** (cosine 0.63 full, 0.81 partial), because advantages are rescaled within each group.
- **Limit:** this compares signals on fixed games. With another reward the model would have played other games.

### The weight gradients agree too
Similar advantages don't guarantee similar weight updates, so we measured the gradients. For 20 independent runs and checkpoints 1, 4, 8, 16 and 32, we took games that the checkpoint itself had played (up to 48 model calls per room) and computed the LoRA gradient under each reward. Cosine, mean over runs:

| Rooms | Full view | Partial view |
|---|---|---|
| **All rooms** | **0.83** (runs 0.57–0.93) | **0.94** (0.84–0.99) |
| At least one success | 0.97 | 0.95 |
| All 8 attempts fail | −0.23 (21 batches) | 0.31 (11 batches) |
| Control: semantic advantages shuffled within the room, all rooms | 0.03 | 0.17 |

- **Not uniform over training.** Full view: 0.79, 0.82, 0.93, 0.99 at checkpoints 1, 4, 8, 16, then 0.53 at 32, with runs from −1 to 1. Two of the 10 runs had no usable signal there. Partial view: 0.89–0.98 throughout.
- **The all-lost numbers are weak.** They come from few batches and vary widely between runs.
- **Which rooms are sampled matters far more than which reward.** Under one reward, the gradients of two halves of the rooms have cosine of only −0.08 to 0.20.
- **Check:** recomputed log-probabilities match the stored ones (largest mean gap 0.021, limit 0.05).
- **Limit:** these are raw gradients on sampled games, not the full training step (clipped Adam on shuffled minibatches), and nothing after iteration 32 was measured.

### Where the rewards want different routes, the models don't follow their own
Sandra's exact solver, applied to our 250 test rooms (undiscounted; it reproduces the published result for rooms 0–9):
- **Distance:** the best solutions equal the sparse-optimal ones in 250 of 250 rooms.
- **Semantic:** in **144 of 250 rooms** the best solution is a detour, 6.2 actions longer on average.

In those 144 conflict rooms:

| | Trained with distance | Trained with semantic | p |
|---|---|---|---|
| Full view: semantic return lost vs the optimum (primary) | 0.472 | 0.444 | 0.29 |
| Branches: same | 0.445 | 0.432 | 0.66 |
| Partial view: same | 0.318 | 0.340 | 0.48 |
| Full view: games that are semantic-optimal | 0% | 0.3% | 0.44 |
| Full view: games that take a shortest route | 59% | 61% | 0.53 |
| Partial view: games that are semantic-optimal | 1.0% | 0.6% | 0.56 |
| Partial view: games that take a shortest route | 75% | 67% | 0.040 (secondary, uncorrected) |

**Semantic-trained models almost never play the semantic optimum.** They take the short route, like distance-trained ones.

### The partial-view gap is a stretched "target in view?" split
We fitted the effect of known task variables on one set of rooms and removed it from the states of other rooms.

| Reward gap, partial view | Layer 24 | Layer 28 |
|---|---|---|
| Raw states | +0.075 (p = 0.016; 0.048 over 4 layers) | +0.054 (0.032; 0.087) |
| "Target in view?" removed | +0.004 (0.30) | +0.005 (0.33) |
| Shuffled "target in view?" removed (control) | +0.074 (0.016) | +0.054 (0.032) |
| All task variables removed (also distance, object in front, blocked) | −0.004 (0.44) | +0.001 (0.41) |

- **What changes** is how far apart "target visible" and "target hidden" states sit, relative to the spread inside each kind. At layer 24 that ratio is 1.03 untrained, 2.32 after distance and 1.37 after semantic training (p = 0.016).
- **The constant shift that CKA can't see** shows no reward effect in either view (p ≥ 0.21 at every layer).
- **Full view:** no gap in any version.
- **Still exploratory.** Using other rooms protects against overfitting to states, but these are the same 10 runs in which we found the effect.

### More models don't help much, and failures are tiny loops

| Rooms solved by at least one of | 1 model | 2 | 5 | 10 | 10, if failures were independent |
|---|---|---|---|---|---|
| Full view | 81% | 84% | 87% | 88% | 100% |
| Partial view | 90% | 94% | 97% | 98% | 100% |

- **Mixing rewards doesn't add variety:** a distance and a semantic model solve 84.3% together, and two with the same reward 84.2% (p = 0.25). Partial view: 93.9% vs 94.0% (p = 0.74).
- **Full-view failures are very short loops.** In 61% of the 477 failed games the model ends up repeating an action that changes nothing, and in 37% it alternates between two states. A failed 49-step game visits only 4.7 different states on average, and only 6.7% ever face a target.

### Does agreement between the rewards grow as the agent improves?
We expected a loop: more skill, more wins, more similar signals, more similar models. The data support only part of it (20 independent runs; main test fixed in advance).

- **Yes, within a run.** Iterations with more wins have more similar signals in all 20 runs (mean Spearman correlation 0.51 full view, 0.56 partial view; p = 0.002 each). Part of this is mechanical: fewer groups are complete failures.
- **No, over full-view training.** The overall cosine goes from 0.69 (iterations 1–4) to 0.75 (5–8) and down to 0.58 (49–80). Rooms where every attempt fails supply 65% of the remaining distance signal late in training, against 43% at the start. In the partial view it stays at 0.81–0.88.

**Where the agreement comes from** (cosine over all groups):

| Advantages computed with | Full view | Partial view |
|---|---|---|
| everything, as trained | 0.66 | 0.85 |
| shaping only (shared success reward removed) | 0.43 | 0.68 |
| no division by the group's standard deviation | 0.90 | 0.93 |

Both the shared success reward and the shaping itself create agreement. GRPO's normalization *lowers* it overall, because it gives groups where everyone failed as much weight as the others.

**Suggested but not run:** changing one action in a loop to see if the model recovers, and action confidence around training collapses.

Data: [D21](PROJECT_REFERENCE_DATA.md#d21).

---

# Part D: what failed, and what we corrected

## D-1. Methods that failed or had no power

| What | What happened | Status |
|---|---|---|
| ASCII-map observation | 0% success. In the pilot every greedy action was `MOVE_FORWARD`, before and after two updates, so there was nothing to learn from | replaced by text |
| Sparse autoencoder (runbook) | 76–78% of features never fire (limit 20%). It explains 98% of the variance on its own data but 74% on the held-out family. 0 of 100 reward features replicate in both copies | failed its check |
| Sparse autoencoder with AuxK, a method against dead features | 90% dead, 0 of 100 replicate in both copies | failed its check |
| Stitching (swapping one token's state between models) | flips at most 0.2% of decisions even with the model's *own* state, because later layers re-read the prompt | no power, so no evidence either way |
| Full-history partial view | 25–30 minutes per iteration, about 36–40 hours per run | history capped at 4 steps |
| Probe for the correct detour action | worse than always guessing one action (0.46 vs 0.63) | no claim made |
| Identical reruns as a noise floor | one of the two reruns collapsed for good | only the distance pair is usable (CKA 0.91 at layer 24, iteration 32); one pair is too few for a noise floor |
| CrossCoder, SAE feature patching | skipped by the plan's own gate, or not built | not done |

## D-2. Technical failures that were fixed and rerun

| Problem | Fix |
|---|---|
| First patching run failed its control: patching a prompt with itself changed scores by up to 1.6 | fixed batch shape; the control now gives exactly 0.0 |
| Probe fitting hit the 8-hour limit (too many threads per worker), twice | one thread per worker; the third attempt is the accepted one |
| First stitching run was stopped after 2 h 20 min (slow CPU fitting) | moved to the GPU |
| CKA matrix: layer 0 is 0/0, which turned every static picture one color | layer marked undefined; layers 1–28 are identical before and after the fix |
| Merging the 1.5B code would have silently changed the 7B prompt | old prompt pinned; all rebuilt prompts checked identical |

## D-3. Claims we made and later corrected

| Earlier claim | Correction |
|---|---|
| "The distance reward leaves a spatial signature" (seed 0) | reversed with seed 1; gone with 5 seeds |
| "Both models learn to bind the mission to the target's color" | varies by run, from 0 to +17 points |
| "Early layers are untouched" | they get a constant offset that CKA can't see |
| "Partial view has no reward mark", then "partial observability causes the effect" | there is a late gap, but the views differ in several settings, so no cause can be named |
| Partial-view classifier p = 0.47 | p = 0.24 after fixing the permutation count |
| "Malformed outputs were about 1%" in the full-view runs (found while writing this document) | 0.2–42% per run |
| "Warm-started runs never fall below 62%" (found while writing this document) | their worst iterations reach 34–63%; none collapses |
| "The usable identical rerun pair has CKA 0.84" (found while writing this document) | 0.91. The 0.84 was the average with the collapsed pair (0.77) |
| "Bootstrap over 98–100 test rooms" (found while writing this document) | 50 rooms; 21 for target type, 17 for target color. The intervals themselves were computed correctly |

---

# Part E: limits and safe claims

## E1. Limitations

- **One task, one main model, LoRA only,** one token position, 5 runs per reward.
- **The views are not matched,** so no claim about observability.
- **Several findings were chosen after looking** (obstacles, hints, the visibility axis, probe directions).
- **Many tests, few corrections.** Only the probe-geometry, edit-sensitivity and patching tests are corrected for multiple comparisons.
- **The full-view prompt gives hints,** so the task may not force the model to build geometry inside.
- **Full-view training reinforced some malformed outputs,** at different rates in different runs.
- **Late checkpoints reflect drift,** since most full-view runs plateau around iterations 24–32.
- **16 blocked test rooms** is few.

## E2. What you can and can't say

| Safe to say | Not safe to say |
|---|---|
| "We found no reward effect on full-view representations with 5 runs per reward." | "The reward has no effect on representations." |
| "Any success difference between rewards is likely below about 6 points." | "The rewards are equivalent." (we ran no equivalence test) |
| "In our partial-view setup, runs separate by reward late in training (exploratory)." | "Partial observability makes the reward matter." |
| "The trained models rely on two hints in the prompt." | "The models can't learn to navigate without hints." |
| "Blocked routes are readable in the hidden state but not acted on." | "The model understands obstacles." |
| "Patching the decision-point state moves the answer." | "We found the circuit." |
| "The directions that read a concept move during RL." | "RL erases the concept." |

## E3. What we would do next

1. Retrain the full view with the partial view's settings, so that only observability differs.
2. Test the "target in view?" axis on new seeds, with the test fixed in advance.
3. Train with more blocked rooms, and without the hints.
4. Stabilize early training: smaller steps, a small KL penalty, or warm starts.
5. Use rewards that force different *behavior*. Ours ended in similar play.

## E4. Questions people may ask

- **Why LoRA?** Full fine-tuning of a 7B model didn't fit the hardware we had. LoRA may limit how representations can move.
- **Why iteration 32 for the full view?** It is the last checkpoint that all 10 runs reached.
- **Why is the untrained model so much better in the partial view?** Different prompt, relative positions only, and a history. We did not separate these.
- **Could there be a small reward effect you missed?** Yes. The design only detects effects larger than the differences between runs.
- **Why trust "no effect" at all?** The same classifier detects training stage with 86% accuracy, and several unrelated measures agree.
- **Does the model see the reward?** No. It only affects the weight updates.
- **Why do same-reward runs differ so much?** Mostly chance early in training. Runs with a shared warm-up are far more alike.

---

# Part F: code, files and history

## F1. Where things are

| Path | Contents |
|---|---|
| [environments/](../environments/) | MiniGrid wrapper, text observations |
| [policy/](../policy/) | prompts, action parsing, vLLM |
| [evaluation/](../evaluation/) | playing games, metrics |
| [training/](../training/) | GRPO, GiGPO, rewards, curriculum |
| [analysis/](../analysis/) | probes, CKA, update analysis, classifiers, probe geometry, CKA matrix |
| [analysis/full/](../analysis/full/README.md) | the runbook, partial view, time course, steering, games, hints |
| [analysis/project_reference.py](../analysis/project_reference.py) | builds the data appendix |
| [experiments/](../experiments/) | one JSON file per experiment, each with notes |
| [tests/](../tests/) | 205 tests, CPU only |
| [results/figures/](../results/figures/) | all summary graphs (in git) |
| `results/` (the rest) | raw results, on styx only: training runs, hidden states, reports |
| [report/main.tex](../report/main.tex) | the report template |

## F2. Which experiment produced which result

| Result | Experiment files | Results on styx | Data |
|---|---|---|---|
| C1 baselines | `pickupdist_7b_{baseline,text_baseline,partial_baseline,partial_h4_baseline}` | `results/pickupdist_7b_*baseline/` | [D2](PROJECT_REFERENCE_DATA.md#d2) |
| C2–C3 full-view training | `pickupdist_7b_{grpo,grpo_seeds,grpo_strong,noise_floor,branching_warmup,branching}` | `results/grpo/` | [D2](PROJECT_REFERENCE_DATA.md#d2) |
| C2 partial-view training | `pickupdist_7b_partial{,_semantic,_seeds}` | `results/pickupdist_7b_partial*/` | [D2](PROJECT_REFERENCE_DATA.md#d2) |
| C4–C5 | `probing`, `probing_v2`, `representation_controls` | `results/probing/`, `results/report/` | [D3](PROJECT_REFERENCE_DATA.md#d3)–[D7](PROJECT_REFERENCE_DATA.md#d7) |
| C6 | `representation_analysis_shriaan*` | `results/representation_analysis_shriaan*/` | [D8](PROJECT_REFERENCE_DATA.md#d8), [D9](PROJECT_REFERENCE_DATA.md#d9) |
| C7 | `hint_ablation`, `hint_conflict` | `results/hint_ablation_20261206/`, `results/hint_conflict/` | [D16](PROJECT_REFERENCE_DATA.md#d16), [D21](PROJECT_REFERENCE_DATA.md#d21) |
| C8 | `analysis/full/{games,game_findings,know_vs_do}.py` | `results/{games,know_vs_do}_20261206/` | [D16](PROJECT_REFERENCE_DATA.md#d16) |
| C9 | `analysis/full/{conclusive,why,transfer}.py` | `results/representation_{conclusive,why}_20261204/` | [D13](PROJECT_REFERENCE_DATA.md#d13), [D14](PROJECT_REFERENCE_DATA.md#d14) |
| C10 | `representation_analysis_partial5`, `representation_timecourse`, `representation_analysis_{steer,stitch}` | `results/representation_*/` | [D10](PROJECT_REFERENCE_DATA.md#d10)–[D15](PROJECT_REFERENCE_DATA.md#d15) |
| C11 | `probing_fine`, `probe_geometry_7b`, `probe_geometry_7b_fine` | `results/probe_geometry_7b*/` | [D17](PROJECT_REFERENCE_DATA.md#d17) |
| C12 | `cka_matrix_7b` | `results/cka_matrix_7b_v2/` | [D18](PROJECT_REFERENCE_DATA.md#d18) |
| C15 | `analysis/full/{reward_signal,reward_signal_parts,reward_conflict,residual_geometry,shared_failures}.py` (run directly, CPU), `gradient_alignment` (GPU) | `results/{reward_signal,reward_conflict,residual_geometry,shared_failures}_20261207/`, `results/gradient_alignment_v2/` | [D21](PROJECT_REFERENCE_DATA.md#d21) |
| C13 | `pickupdist_{1p5b,3b}_grpo`, `*_1p5b*` | on pod | – |
| C14 | branch `sandra` | that branch's `artifacts/` | [D19](PROJECT_REFERENCE_DATA.md#d19) |

All jobs with commit and date: [D20](PROJECT_REFERENCE_DATA.md#d20).

## F3. Running things

```bash
python -m pytest                              # all tests, no GPU
./run.sh <experiment> --dry-run               # check an experiment without submitting it
./run.sh <experiment> --tag <name>            # submit; never overwrites earlier results
python -m analysis.readme_figures             # README figures
python -m analysis.full.paper_figures         # report figures
python -m analysis.project_reference          # rebuild the data appendix (needs results/ and origin/sandra)
```

Older 7B experiment files were later edited to pin the settings the runs were trained with, so rerunning them needs a new `--tag`. GRPO reruns are **not** bit-identical even with the same seed ([C3](#c3-training-is-fragile)).

## F4. Who did what (from the git history and documents)

| Person | Work |
|---|---|
| Victor | baseline agent, launcher, 1.5B/3B training, curriculum code, probe-geometry and CKA-matrix methods |
| Salaar | 7B training (full and partial view), probing, controlled designs, running the analyses, report template |
| Shriaan | the representation-analysis runbook (the plan and its decision rule) |
| Sandra | the tabular reward-shaping study |

AI coding assistants were used for code, analysis and documentation, including this document. Sandra's branch has its own disclosure.

## F5. Timeline (2026)

| Date | Step |
|---|---|
| Nov 11 | baseline: an untrained LLM acting in MiniGrid |
| Nov 17–18 | GRPO code; the map fails, text works; first two 7B runs |
| Nov 19 | probing; a "reward signature" appears with seed 0 and fails to replicate with seed 1 |
| Nov 19–23 | seeds 2–4, 4× shaping, identical reruns, branching design |
| Nov 24 | full-view answer: no detectable reward effect |
| Nov 27–29 | Shriaan's runbook: `INCONCLUSIVE` by rule, everything that ran agrees |
| Nov 30 – Dec 2 | partial-view runs, 3 vs 3 and then 5 vs 5 |
| Dec 3–4 | time course, steering, stitching, weight space, mechanism checks |
| Dec 6 | game replays, hint removal, known-vs-used; tabular study published |
| Dec 7 | probe geometry, CKA matrix, all branches except `sandra` merged into `salaar`; this document |

## F6. Other documents

| Document | Contents |
|---|---|
| [README.md](../README.md) | short summary and setup |
| [pickupdist_grpo.md](pickupdist_grpo.md) | training: implementation and first results |
| [probing.md](probing.md) | full-view probing and controlled designs |
| [representation_analysis.md](representation_analysis.md) | runbook, partial view, mechanism, obstacles, probe geometry |
| [probe_geometry.md](probe_geometry.md) | method behind C11 and C12 |
| [probing_1p5b.md](probing_1p5b.md) | 1.5B setup |
| [baseline.md](baseline.md), [baseline_plan.md](baseline_plan.md), [grpo_plan.md](grpo_plan.md) | early plans |
