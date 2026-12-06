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
