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

# Partial view: does the reward shift the representation, or do the models find the same solution?

## Setup

- **Models:** 5 distance + 5 semantic GRPO runs (seeds 0–4) on the partial text view with a 4-step history
  (`experiments/pickupdist_7b_partial*.json`), each trained independently from the base model.
- **Skill:** both rewards end at about 90% greedy success on 250 unseen rooms (distance 0.90, semantic 0.89;
  base model 0.77).
- **Pipeline:** `experiments/representation_analysis_partial5.json`.
- **Shift-or-same tests:** `python -m analysis.full.reward_axis` (summary in `analysis_reward_axis/` of the run directory).
- **Statistics:** every p below comes from an exact run-level permutation (all 252 ways of splitting the 10 runs).

## Answer

**The same solution in behavior, but the representation shifts along one reward-relevant axis that the decision
readout doesn't use.**

| Question | Partial view | Full view (control) |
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
when the agent faces matching objects. In the full view the target is always visible, and there the rewards
produce the same solution inside and out.

## Caveats

- One task, LoRA adapters, 5 runs per reward, the last-prompt-token state.
- The decision subspace is a linear readout of action preferences (12 pooled ridge directions, 9% of the variance).
- Some semantic runs emit many malformed answers (seed 4 averages about one retry per step). How strongly a run
  leans toward one cluster doesn't significantly track this (ρ = −0.43, p = 0.21), but it is a possible confound.
- Earlier versions of `partial.py` shuffled the wrong number of labels in the permutation test at 5 vs 5
  (now fixed). The corrected classifier p is 0.24; it was previously reported as 0.47.
- Stitching between models (`analysis/full/stitch.py`) is running: it checks whether the shifted representations
  are still interchangeable for the decision.

---

# Final picture: what different rewards do to behavior, weights and representations

Everything below uses only the trained 5 + 5 runs per view; no extra training. Every reward comparison is an exact
run-level permutation over the 252 ways to split the 10 runs.

## Over training (`analysis/full/timecourse.py`, every checkpoint from iteration 1 to 80)

![time course](../results/figures/timecourse_reward_gap.png)

**Partial view:**

| phase | reward gap (CKA, layer 24) | nearest neighbour has the same reward | visibility share, distance / semantic |
|---|---|---|---|
| early (iterations 1–8) | −0.005 | 0.15 | 0.24 / 0.25 |
| middle (12–32) | +0.001 | 0.40 | 0.34 / 0.29 |
| late (48–80) | **+0.070** (p ≤ 0.048 at 48, 64, 80) | **0.63** | **0.55 / 0.32** |

- Both rewards move the model the same way at first.
- From about iteration 16, the distance runs build up the "is the target in view?" axis.
- The runs split by reward between iterations 32 and 48, just as the distance runs reach their best success.

**Full view:** no reward gap at any iteration, and no clustering by reward. Both rewards drift from the base model
at the same rate.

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

- **Single decisions:** top-action agreement is the same within and across rewards, at every iteration.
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
  3–7× more than a random direction of the same size (at ±3σ: distance 9–14%, semantic 22–27%; random 3–4%).
  So the policy uses this axis causally, even though it lies outside the linear action readout. Semantic models,
  which represent it weakly, are pushed around more (13.9% vs 6.1% beyond random, p = 0.19).

## Weight space: different weights, same solution

The LoRA updates dW were compared exactly through their rank-64 factors:

| pair of runs | cosine of dW, partial | cosine of dW, full |
|---|---|---|
| same seed, different reward | 0.21 | 0.16 |
| different seeds (same or different reward) | 0.00 | 0.00 |

The update direction is set by the seed (random LoRA initialization and training-room order), not by the reward.
Runs with different seeds change the weights in orthogonal directions, yet reach similar representations
(CKA 0.75–0.85) and the same decisions.

## Conclusions

1. **RL with different rewards converges on the same behavioral solution**, in both views: the same success,
   decisions and episode-level search.
2. **The weights don't tell you the reward.** Weight updates are near-orthogonal across seeds and reflect the
   initialization. Functionally equivalent solutions sit in different directions of weight space.
3. **With full observation the representations converge too.** No reward-specific geometry appears at any layer
   or iteration.
4. **With partial observation the reward decides which latent variable dominates late-layer representations.**
   Under the distance reward, "is the target in view?" becomes the largest direction of variation (55% of
   layer-24 variance, against 31% under semantic). This emerges late in training, holds across layers, state
   sets and iterations, predicts the reward of 8 of 10 runs, and isn't explained by drift alone.
5. **The shift doesn't change what the models know or do.** Readouts transfer after a rotation and the decisions
   are the same. But the axis is causally used: steering along it changes decisions.
6. **RL leans on what the prompt provides.** With full observation the trained policy depends on the spelled-out
   directions (83% → 42% without them). Only when information must be inferred (partial view) does the reward
   shape which internal variable the model builds.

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

**So:** both rewards turn up the same pre-existing features, and the reward mostly sets how much. That is why they
converge.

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
- **In the full view, seed beats reward.** Same-seed pairs (different rewards) have more similar activation changes
  than different-seed pairs, including same-reward pairs (0.55 vs 0.41 at layer 24).

## Bigger picture

1. **RL fine-tuning mostly re-weights existing capabilities.** Its changes sit in the base model's dominant
   directions and amplify pre-existing features instead of creating new ones. Different rewards therefore converge.
2. **The reward picks which existing feature to amplify, and only when it matters.** With full information every
   reward needs the same features. When information is hidden, a reward that pays during the uncertain phase
   amplifies the feature marking that phase.
3. **Function is the stable level; weights are incidental.** You can't read the training reward off the weights.
   Representations reveal it only where the reward depends on hidden information.
4. **Seed and data order can shape representations more than the reward.** Comparing rewards with one run each
   would mistake seed effects for reward effects. Several seeds per condition are essential.
