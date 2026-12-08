# Representation-analysis runbook: results (branch `shriaan`)

This is the result of Shriaan's *Complete Representation Analysis Execution Runbook*, run in a manageable form.
Code is in [analysis/full/](../analysis/full/README.md), and every deviation from the runbook text is listed there.

The existing GRPO checkpoints were used as read-only inputs; **nothing was retrained.** The only things trained
were probes, classifiers and the sparse autoencoder.

- Run directory on styx: `results/representation_analysis_shriaan_20261127T185025Z_9736269/`
  - `accepted_attempts.json` maps each stage to its accepted re-run; failed attempts are kept.
- Report: `results/representation_analysis_shriaan_report_20261127T185025Z_9736269/report_final/REPORT.md`

## Verdict

**`INCONCLUSIVE`**, by the runbook's fixed decision rule. One required test, the Fixed-SAE replication,
could not count, because the SAE failed its quality gate (see below).

Every test that *did* run points the same way: **the kind of reward leaves no repeatable mark on Qwen's
representations.** RL itself changes them in consistent ways, and each run ends up with its own
fingerprint, but that fingerprint is not shared by runs trained with the same reward.

## What was compared

- **Models:** Qwen2.5-7B-Instruct with GRPO LoRA adapters, on BabyAI PickupDist with `full_text` prompts.
- **Controlled design:** two shared warm-ups (families f0 and f1), each branched into distance, semantic and
  sparse reward, with two sampling copies per reward.
- **Independent runs:** 5 distance and 5 semantic runs, each trained from scratch.
- **Representation:** the residual stream at the last prompt token, where the action is chosen, before the
  final norm.

## Inputs

**Checkpoints.** 297 adapters were inventoried with SHA-256 hashes. All 64 adapters of the controlled time
course exist. Activations were extracted for 37 models:
- the base model;
- both warm-ups at iteration 8;
- all 12 branches at iterations 24 and 40;
- the 10 independent runs at iteration 32.

Behavior was measured for 75 models.

**Datasets.** Seven datasets were built from MiniGrid with no model involvement. Every row was rebuilt,
relabeled and re-rendered exactly:
- **reproduction set:** 2,445 states, identical to the original probe set;
- **behavior set:** 250 rooms;
- **balanced set:** 2,400 states;
- **controlled-edit set:** 500 rooms × 6 versions;
- **wording set:** 300 states × 3 wordings;
- **SAE bank:** 9,970 states;
- **patching set:** 200 pairs.

Two datasets miss the runbook's targets, and both are recorded as `failed`:
- **balanced set:** "route blocked" makes up only 19% of rows because it is rare in a 5×5 room, and the
  first-action balance gap is 0.11 against a limit of 0.10;
- **SAE bank:** in 15 rooms the target is walled in, so they have no valid state.

## Results

| Test | Result | Plain meaning |
|---|---|---|
| Behavior (250 unseen rooms, greedy) | base 15%; every reward ends at 82–84% by iteration 40 | all rewards teach the task equally well |
| CKA, same iteration (iteration 40, layer 24) | excess cross-reward dissimilarity −0.026, +0.017, −0.000, +0.012 (f0r0, f0r1, f1r0, f1r1) | distance and semantic models differ no more than two copies with the same reward |
| CKA, independent runs @32 | cross-reward 0.823 vs same-reward 0.802 | different-reward runs are *not* less similar |
| CKA, 5-point skill-matched pairs | no excess over the same-reward baseline | still nothing once skill is equal |
| Update directions (layer 24, overlap k = 16) | same family: 0.55 (same reward) vs 0.57 (other reward); other family: 0.40 vs 0.40 | the shared warm-up shapes the update; the reward does not |
| Held-out-run reward classifier (5 + 5 runs, @32) | 0.51 (chance 0.50), exact permutation p = 0.35; skill-residualized 0.51 | it cannot tell which reward trained an unseen run |
| — positive controls | training stage 0.81; run identity 1.00 | the test is sensitive; each run has its own fingerprint |
| Concept probes (layer 24) | distance − semantic F1 flips sign between families for 5 of 6 concepts | no concept is reliably easier to read under one reward (target colour leans semantic in both families: −0.10, −0.03) |
| Controlled edits | trained models separate meaningful from harmless edits more than base (0.59–0.90 vs 0.54); distance vs semantic: no edit differs (all q ≥ 0.13) | both rewards react the same way |
| Wording control | action accuracy: normal prompt 0.83, shuffled object order 0.86, **coordinates only 0.42** (base 0.59 / 0.61 / 0.40) | RL mainly learned to use the relative directions the prompt spells out ("2 steps to your right") |
| Activation patching (layer 24, final test) | mission-swap: positive in all 4 models (q = 0.0004 / 0.048 / 0.003 / <0.0001), replicated in f1; roadblock: not significant | the decision-point state causally drives the choice, for both rewards alike |
| Fixed SAE | reconstructs 98% of the variance, but 76% of features are dead (gate ≤ 20%); with AuxK, still 90% dead | fails its quality gate, so it is exploratory only: 0/100 reward features replicate in both f1 copies |

![learning curves](../results/figures/runbook_learning_curves.png)
![CKA by layer](../results/figures/runbook_cka_by_layer.png)
![patching by layer](../results/figures/runbook_patching_by_layer.png)

## What went wrong, and how it was handled

Following runbook rule 12, every failed attempt was kept and re-run under a new name.

- **Probes timed out** (8 h). 16 workers each used every BLAS thread. The fix was one thread per worker
  (environment variables set before SciPy loads) and saving each probe as it finishes.
- **First patching run failed its same-prompt control** (a self-patch changed scores by up to 1.6). Clean and
  patched passes were computed in batches of different composition, so bf16 rounding differed between them.
  The fix was a fixed pad length and batch size, plus a preflight that aborts on any change of 1e-4 or more.
  The re-run measures exactly 0.0.
- **SAE dead features.** The runbook-exact SAE has 76% dead features. The AuxK variant (Gao et al. 2024; the
  only change, labeled `post_freeze_change`) has 90% on validation and 88% during training. The bottleneck is
  data: 8k prompts × 7 similar models don't fill 28,672 features. Fixing it needs a smaller width or many more
  activations, and both depart from the runbook.
- **Extraction audit.** Re-running 20 prompts one at a time gives cosine 0.997–0.9997 against the batched
  rows; the runbook asks for at least 0.999 and max |diff| ≤ 0.05. The cause is bf16 rounding that depends on
  the batch. Every model sees identical batches, so the noise is shared across the comparisons. It is
  recorded as a failed check.
- **One odd run.** From iteration 24 on, `branch_f0_semantic_r1` emits more than one malformed answer per step
  and still succeeds 82% of the time. This comes from the old `invalid_attempts: episode_advantage` setting.

## Limitations

- One task, one prompt format, LoRA adapters, and a single token position.
- Family-level replication rests on one held-out family (f1) with two sampling copies per reward.
- The `full_text` prompt states relative positions. The wording control shows that the trained policies lean
  on those phrases.
- Patching shows that the patched state is causally relevant to the decision. It does not identify a
  mechanism or circuit.
- Not done: the CrossCoder (optional; skipped by its gate), SAE feature-level patching, and the PDF report.

---

# Partial view: do runs separate by reward?

## Setup

- **Models:** 5 distance + 5 semantic GRPO runs (seeds 0–4) on the partial text view with a 4-step history
  (`experiments/pickupdist_7b_partial*.json`), each trained independently from the base model.
- **Skill:** both rewards end at about 90% greedy success on 250 unseen rooms (distance 0.90, semantic 0.89;
  base model 0.77).
- **Pipeline:** `experiments/representation_analysis_partial5.json`.
- **Shift-or-same tests:** `python -m analysis.full.reward_axis` (summary in `analysis_reward_axis/` of the run directory).
- **Statistics:** every p below comes from an exact run-level permutation (all 252 ways of splitting the 10 runs).

## Answer

**We found no behavioral difference, but the representations separate by reward along one axis that lies outside the linear
action readout.** This is exploratory: we found the axis by searching these runs.

The full-view column is *not* a matched control. The views also differ in credit assignment (GiGPO vs episode-level), malformed
outputs (trained on vs dropped), history (none vs 4 steps) and the iteration compared (32 vs 80). The time course below rules out the
iteration as the reason, but not the others.

| Question | Partial view | Full view |
|---|---|---|
| Same decisions? Top-action agreement, same vs cross reward | 0.78 vs 0.80, p = 0.95 | 0.87 vs 0.87, p = 0.57 |
| Different geometry? CKA gap at layer 24 / 28 | **+0.075, p = 0.016 / +0.054, p = 0.032** | −0.021 / −0.023 |
| Different geometry at layers 13 / 19? | none | none |
| Already at iteration 8? | no (gap −0.010, p = 1.0): it emerges with training | — |
| Inside the 12-dimensional action-readout subspace? | no gap (p = 0.38) | no gap |
| Outside it? | **+0.077, p = 0.016** | none |
| Held-out-run reward classifier | 0.58 (p = 0.24): not reliable per run | 0.51 |

**What differs is one axis: "is the target in view?"** At layer 24, this is the share of variance on the
target-visible vs out-of-view direction:

| Model | Share of variance |
|---|---|
| Base model | 0.24 |
| Iteration 8 | about 0.26 for both rewards |
| Iteration 80, distance | **0.55** |
| Iteration 80, semantic | **0.31** |

The difference at iteration 80 is significant (Mann-Whitney p = 0.016). In all 5 distance models this axis has
become the largest principal component (cosine 0.97–1.00).

Removing this one axis from every model removes the reward gap: from +0.075 to +0.002, p = 0.31. The controls
don't do that:

| Removed axis | Remaining gap |
|---|---|
| Target visible vs out of view | +0.002 (p = 0.31) |
| Largest principal component | +0.160 |
| "Front cell holds a target" | +0.034 |
| "Route blocked" | +0.021 |

Within visible-target states alone, and within out-of-view states alone, there is no gap. The rewards differ in
how strongly they separate the two kinds of state.

**This also explains the two outlier runs:**
- Distance seed 1 has the weakest visibility axis of the distance runs (0.35). It clusters with the semantic runs.
- Semantic seed 3 has the strongest visibility axis of the semantic runs (0.47). It clusters with the distance runs.

**Interpretation (not tested directly):** the distance reward pays for progress toward the target whether or not
the target is visible, so "can I see it?" becomes central to the internal state. The semantic reward pays only
when the agent faces matching objects.

## Caveats

- One task, LoRA adapters, 5 runs per reward, the last-prompt-token state.
- The decision subspace is a linear readout of action preferences (12 pooled ridge directions, 9% of the variance).
- Some semantic runs emit many malformed answers (seed 4 averages about one retry per step). How strongly a run
  leans toward one cluster doesn't significantly track this (ρ = −0.43, p = 0.21), but it is a possible confound.
- Earlier versions of `partial.py` shuffled the wrong number of labels in the permutation test at 5 vs 5
  (now fixed). The corrected classifier p is 0.24; it was previously reported as 0.47.
- Stitching between models (`analysis/full/stitch.py`) turned out to have no power; see below.

---

# Final picture: what different rewards do to behavior, weights and representations

Everything below uses only the trained 5 + 5 runs per view; no extra training. Every reward comparison is an exact
run-level permutation over the 252 ways to split the 10 runs.

## Over training (`analysis/full/timecourse.py`, every checkpoint from iteration 1 to 80)

![time course](../results/figures/timecourse_reward_gap.png)

**Partial view:**

| phase | reward gap (CKA, layer 24) | nearest neighbour has the same reward (chance 4/9) | visibility share, distance / semantic |
|---|---|---|---|
| early (iterations 1–8) | −0.005 | 0.15 | 0.24 / 0.25 |
| middle (12–32) | +0.001 | 0.40 | 0.34 / 0.29 |
| late (48–80) | **+0.070** (p ≤ 0.048 at 48, 64, 80) | **0.63** | **0.55 / 0.32** |

- Both rewards move the model the same way at first.
- From about iteration 16, the distance runs build up the "is the target in view?" axis.
- The runs split by reward between iterations 32 and 48, just as the distance runs reach their best success.

**Full view:** no significant reward gap at any iteration, and no clustering by reward. After iteration 32 there are fewer semantic
runs, because some stopped early.

## Is the partial-view effect robust? (`analysis/full/conclusive.py`)

- **The same everywhere.** The visibility-axis difference holds at layers 24 and 28, on the final-test states and
  on separate train/validation states, and at iterations 48, 64 and 80. Distance is about 0.54–0.58 against
  semantic 0.30–0.35, with p from 0.016 to 0.040.
- **Leave one run out:** the axis share alone predicts the held-out run's reward for 8 of 10 runs. The 2 misses
  are distance seed 1 and semantic seed 3, the two runs that also cluster with the other reward.
- **Not just "changed more":** the axis grows with drift from the base model, but the reward still adds
  +0.042 after accounting for drift (p = 0.032). At the same amount of drift, distance runs already have
  0.39 against 0.31.
- **Removing the axis removes the gap at layer 28 too** (from +0.054 to +0.006).

## Behavior

We found no difference between the rewards. We did not run an equivalence test.

- **Single decisions:** top-action agreement is similar within and across rewards, at every iteration.
- **Whole episodes** (250 held-out rooms):

| | distance | semantic | p |
|---|---|---|---|
| success, target out of view at start (95 rooms) | 0.83 | 0.83 | 1.0 |
| success, target visible at start | 0.95 | 0.93 | 0.52 |
| steps until the target is first seen | 1.7 | 1.6 | 0.77 |
| share of turns while searching | 0.98 | 0.95 | 0.37 |

## Is the shifted representation still functionally equivalent?

- **Representation-level transfer** (`transfer.py`): probes and the action readout of one model, applied to
  another model's states after an orthogonal rotation plus a global scale, keep the same accuracy across rewards
  as within a reward.

  | | same reward | cross reward |
  |---|---|---|
  | partial: concepts | 0.959 | 0.955 (p = 0.07) |
  | partial: decision readout | 0.834 | 0.832 |
  | full: decision readout | 0.924 | 0.917 |

- **In-model stitching** (`stitch.py`) has no power here. Replacing one token's residual flips 0.1–0.2% of
  decisions, even with the model's own state, because later layers re-read the prompt. Recorded as
  uninformative, not as evidence either way.
- **Steering** (`steer.py`): adding the visibility direction to every token at layer 24 changes the top action
  2.5–8.7× as often as a random direction of the same size (at ±3σ: distance 9–14%, semantic 22–27%; random 3–4%).
  So decisions are sensitive to this axis, even though it lies outside the linear action readout. Pushes this large may be outside
  the states the model normally visits. Semantic models,
  which represent it weakly, are pushed around more (13.9% vs 6.1% beyond random, p = 0.19).

## Weight space: different weights, similar models

The LoRA updates dW were compared exactly through their rank-64 factors:

| pair of runs | cosine of dW, partial | cosine of dW, full |
|---|---|---|
| same seed, different reward | 0.21 | 0.16 |
| different seeds (same or different reward) | 0.00 | 0.00 |

The update direction is set by the seed (random LoRA initialization and training-room order), not by the reward.
Runs with different seeds change the weights in orthogonal directions, yet reach similar representations
(CKA 0.75–0.85) and mostly the same decisions (top-action agreement 0.87 full, 0.78 partial).

## Conclusions

1. **The two rewards gave similar skill.** Success differs by −1.8 points (95% CI −6.2 to +2.5) in the full view and +1.1 (−3.8 to +6.1) in
   the partial view (distance minus semantic).
2. **Weight updates don't show the reward.** They are near-orthogonal across seeds, whatever the reward.
3. **In the full view we found no reward effect on the representations,** at any layer or iteration we tested.
4. **In the partial-view setup the runs separate by reward late in training,** mostly along "is the target in view?". The effect holds
   across layers, state sets and iterations of these runs, but has not been confirmed on new ones. We can't say that partial
   observability causes it, because the setups differ in other ways.
5. **Readouts transfer between models after a rotation** about as well across rewards as within one.
6. **The full-view skill depends on two hints in the prompt,** and the models represent obstacles without acting on them
   ("Known, not used, not computed").
7. **RL keeps what we can read but moves the directions that read it,** with no detectable reward effect in the full view ("Probe geometry").

**Limitations:**
- one task, LoRA rank 64, the last-prompt-token state, 5 runs per reward;
- the visibility axis was found by exploring, then checked inside the data (other layers, states, iterations,
  leave-one-run-out), not on new runs;
- why the distance reward produces it (it pays for progress toward unseen targets) is an interpretation, not
  tested by changing the reward.

---

# Why? Mechanism checks (`analysis/full/why.py`, existing runs only)

## Why 1: RL amplifies features the base model already has (supported)

**Where the change lives.** The base model's top 8 principal directions (of 3,584) hold 33–41% of the trained
models' state-dependent change at layer 24, against 0.2% for a random subspace of that size. The top 128
directions hold 69–76%. This holds in both views and for both rewards.

**A constant shift.** More than half of each run's change is one constant shift, the same for every state
(0.54–0.63 of the change).

**The visibility axis already existed in the base model.** Each trained model's axis points largely along the base
model's own axis (cosine: distance 0.48, semantic 0.73; random directions about 0.017). Training amplifies the
visible-vs-unseen separation 2.1× under distance and 1.5× under semantic.

**So:** both rewards mostly re-weight directions the untrained model already uses. This may be why the runs end up similar; we did not test
that.

## Why 2: why the distance reward amplifies visibility more (partly supported, refined)

The training rollouts were replayed to know at every step whether the target was in view (every 4th iteration,
64 episodes each, 5 + 5 runs).

| measure (all iterations) | distance | semantic | p |
|---|---|---|---|
| visibility explains the reward-to-come (η²) | 0.017 | 0.033 | 0.18 |
| visibility explains the per-step reward (η²) | 0.044 | 0.053 | 0.34 |
| share of the reward earned while the target is unseen | **0.082** | **0.010** | **0.008** |

The share earned while unseen is larger for distance in every phase (early 0.16 vs 0.03, middle 0.07 vs 0.01,
late 0.06 vs 0.004; all p = 0.008).

**The first hypothesis was not supported:** visibility doesn't explain more of the reward under the distance reward.

**What differs:** only the distance reward pays while the target is out of view. Behavior during the search phase
changes the return for reasons the agent can't observe at that moment. Under the semantic reward, that phase earns
almost nothing.

**Interpretation, consistent with but not proving the cause:** this makes "searching vs seeing" a distinction that
matters for the return, and the model amplifies its existing visibility feature accordingly.

## Why 3: different weights, same function (supported)

Mean pairwise similarity of what training changed:

| level | partial, different seeds | partial, same seed + different reward | full, different seeds | full, same seed + different reward |
|---|---|---|---|---|
| LoRA weight update dW | 0.003 | 0.205 | 0.002 | 0.163 |
| activation change, layer 13 | 0.29 | 0.31 | 0.27 | 0.34 |
| activation change, layer 24 | 0.48 | 0.46 | 0.41 | 0.55 |
| action-preference change | 0.65 | 0.65 | 0.64 | 0.64 |
| same top action | 0.78 | 0.81 | 0.87 | 0.88 |

- **Convergence builds up from weights to decisions.** Weight updates are orthogonal across seeds, the activation
  changes are partly shared, and the decisions are mostly shared.
- **The shared seed stops mattering by the activations** in the partial view (the 0.205 weight overlap is gone).
- **In the full view, same-seed pairs look more alike** (different rewards, 0.55) than different-seed pairs (0.41) at layer 24. We did not
  test this difference for significance.

---

# Known, not used, not computed (exploratory)

Numbers and code: `analysis/full/{games,game_findings,hints,hint_findings,know_vs_do}.py`; results in `results/games_20261206/`,
`results/hint_ablation_20261206/` and `results/know_vs_do_20261206/` on styx.

![known, not used, not computed](../results/figures/paper_know_vs_do.png)

**Obstacles are represented but not acted on (full view, layer 24).**

| | untrained | after RL (10 runs) |
|---|---|---|
| "route is blocked" readable, AUC between states at equal distance | 0.89 | 0.89 [0.89, 0.90] |
| right first action, route open | 0.58 | 0.74 [0.71, 0.77] |
| right first action, detour needed (101 states) | 0.27 | 0.29 [0.23, 0.35] |
| takes the straight-line action instead | 0.68 | 0.66 [0.60, 0.72] |

- Word patterns in the prompt (TF-IDF) reach AUC 0.80 on the same test, so part of the 0.89 may be shallow.
- A probe for the correct detour action did worse than always guessing one action (0.46 vs 0.63), so we make no claim from it.
- In whole games, trained full-view models solve 72% of open rooms and 5% [2, 8] of blocked rooms at the same distances (16 blocked rooms).
  Sampled training games show the same gap over 208 blocked rooms.
- Partial-view models solve 41% of the blocked rooms, but their training settings differ too.

**Direction is read from the hints, not computed.** With only coordinates in the prompt, a probe reads the target's direction at 0.29 after
RL and 0.38 before (chance 0.25), against 0.65 and 0.69 with the hints.

**What each hint does in whole games** (10 trained full-view runs, 250 rooms):

| prompt | first action optimal | reaches the target | picks up when facing it | success |
|---|---|---|---|---|
| all hints | 0.87 | 0.82 | 0.99 | 0.81 |
| no relative positions | 0.48 | 0.29 | 1.00 | 0.29 |
| no "in front of you" line | 0.86 | 0.76 | 0.00 | 0.004 |
| neither | 0.40 | 0.07 | 0.00 | 0.001 |

The models never trained without hints, so this shows what they rely on, not what they could learn.

**Partial-view failures are mostly invalid actions.** 70% of the trained models' failed games end because the model keeps writing actions
that don't exist, such as `GO_TO blue box` (untrained model: 1 of 58). Malformed outputs were excluded from that training data.

# Probe geometry: the information stays, its directions move (exploratory)

Victor's analysis ([probe_geometry.md](probe_geometry.md)) on the 7B runs. Experiments: `probe_geometry_7b`, `probe_geometry_7b_fine` and
`probing_fine`. Results on styx: `results/probe_geometry_7b/{main,strong}/` and `results/probe_geometry_7b_fine/{main,partial}/`.
The statistics are ours: `analysis/full/geometry_tests.py` → `tests.json` in each run directory except `probe_geometry_7b/main`, whose
iterations the finer run repeats.

![probe rotation](../results/figures/paper_probe_rotation.png)

Summary graphs of all four runs: [results/figures/probe_geometry_7b/](../results/figures/probe_geometry_7b/). The 1,336 PCA pictures (about
700 MB) stay on styx.

**Old probe vs refitted probe, layer 24** (mean of 10 runs, held-out rooms; R² for distance, otherwise accuracy averaged over class pairs):

| concept | guessing | untrained model | full view, it. 32: old probe / refitted | partial view: untrained | partial view, it. 80: old probe / refitted |
|---|---|---|---|---|---|
| distance to target (R²) | 0 | 0.71 | 0.50 / 0.71 | 0.79 | 0.45 / 0.80 |
| target direction | 0.60 / 0.51 | 0.90 | 0.80 / 0.89 | 0.94 | 0.71 / 0.93 |
| object in front | 0.68 / 0.79 | 1.00 | 0.97 / 1.00 | 1.00 | 0.96 / 1.00 |
| number of targets | 0.74 / 0.63 | 0.88 | 0.80 / 0.89 | 0.89 | 0.74 / 0.90 |
| best action | 0.49 / 0.56 | 0.95 | 0.91 / 0.95 | 0.94 | 0.81 / 0.94 |
| facing | 0.51 / 0.50 | 1.00 | 0.73 / 0.99 | 0.99 | 0.69 / 0.97 |
| target closer than a wrong object | 0.62 / 0.58 | 0.92 | 0.86 / 0.92 | 0.98 | 0.86 / 0.97 |
| target type | 0.53 / 0.50 | 0.79 | 0.64 / 0.79 | 0.81 | 0.65 / 0.75 |
| target color | 0.47 / 0.51 | 0.49 | 0.47 / 0.52 | 0.72 | 0.58 / 0.73 |
| target in view | – / 0.72 | – | – | 1.00 | 0.91 / 1.00 |

"Guessing" is always picking the commoner class (full / partial view).

- **The information stays.** Refitted probes match the untrained model's. The exception is target type in the partial view (0.81 → 0.75).
- **The directions move, by more than probe noise.** A probe refitted on other rooms also moves, so we split the rooms in half, refitted on
  each half and corrected for that. The corrected cosine to the untrained direction at layer 24 is 0.35–0.62 in the full view (without target
  color, whose probe barely works) and 0.22–0.56 in the partial view. The raw `drift_L*.png` curves overstate the movement.
- **Full view: no detectable reward effect.** At layers 24 and 28, none of 99 comparisons per layer (9 drift, 36 overlap, 54 angle) is
  significant after correction within each family (smallest corrected p = 0.60). Same-reward runs are not closer to each other than
  cross-reward runs (mean cosine 0.23 vs 0.25 at layer 24).
- **4× stronger shaping (3 vs 3 runs):** the same movement, and again no reward effect. This test is weak: with 3 vs 3 runs the smallest
  possible two-sided p is 0.1.
- **Partial view: hints only.** 7 of 45 overlaps have p < 0.05 at layer 24, and none survives correction. The one Victor asked about,
  distance to target vs "target closer", is 0.07 after distance training and 0.03 after semantic (untrained 0.05): p = 0.008, corrected 0.40.
  The full view shows no such difference (0.17 vs 0.16, p = 0.78).
- **Don't read conclusions from the PCA pictures.** On average the top 3 components hold under 5% of each probe direction.

**How this fits "RL re-weights existing directions".** That result is about where most of the *variance* of the change lies. These probe
directions lie almost entirely outside the top components, so both can be true.

**Caveat.** A ridge probe's direction depends on everything else that varies in the states, not only on the concept. So "the direction moved"
means the direction that best reads the concept moved.

# Bigger picture

1. **RL mostly re-weighted what the model already represents.** In these runs it did not add obstacle avoidance or computing direction from
   coordinates.
2. **A readable representation isn't a used one.** The obstacle result is a direct example.
3. **Several seeds per condition are essential.** Our first seed showed a reward effect on a probe that reversed with the second seed
   ([probing.md](probing.md), section 4).
4. **Success rates hide how models fail.** Replaying the games showed the obstacle, hint and invalid-action failures.
