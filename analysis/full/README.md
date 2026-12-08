# analysis/full — representation-analysis runbook (manageable version)

Implements Shriaan's *Complete Representation Analysis Execution Runbook* on branch `shriaan`
(from `9736269`). The trained GRPO adapters are read-only inputs. The only things trained here are
probes, classifiers and one sparse autoencoder.

## Status (2026-11-29): complete

Results and verdict: [docs/representation_analysis.md](../../docs/representation_analysis.md).
The run is `RUN_ID = 20261127T185025Z_9736269`.

Accepted outputs (`accepted_attempts.json` in the run directory):

| stage | accepted run |
|---|---|
| behavior, extraction, similarity, classifier, sensitivity, wording | `results/representation_analysis_shriaan_<RUN_ID>/<run>` |
| probes | `..._retry3_<RUN_ID>/analysis_probes_retry2` |
| patching (GPU) | `..._retry5_<RUN_ID>/patching_run_retry2` |
| patching statistics | `..._retry4_<RUN_ID>/analysis_patching_retry1` |
| report | `..._report_<RUN_ID>/report_final` |
| SAE with AuxK (post-freeze change) | `..._sae_auxk_<RUN_ID>/analysis_sae_auxk` |

Failed attempts kept in place:
- `analysis_probes`: timeout from BLAS oversubscription;
- `analysis_probes_retry1`: same cause, cancelled;
- `patching_run`: same-prompt control failed (batch-dependent bf16 rounding);
- `analysis_patching`: computed from that failed patching run;
- `analysis_sae` and `analysis_sae_auxk`: both fail the dead-feature gate.

Each retry has its own `experiments/representation_analysis_shriaan_*.json`, because `run.sh` never reuses
a run name or an edited experiment file.

## Running it

One run directory holds everything:
`results/representation_analysis_shriaan_<RUN_ID>/`, with `RUN_ID = <UTC timestamp>_9736269`.

```bash
OUT=results/representation_analysis_shriaan_<RUN_ID>
python -m analysis.full inventory          --output $OUT --roots results/grpo   # adapters + SHA-256
python -m analysis.full build-datasets     --output $OUT                        # 7 datasets (CPU, ~1 min)
python -m analysis.full validate-datasets  --output $OUT                        # rebuild/relabel/rerender every row
python -m analysis.full freeze-plan        --output $OUT                        # frozen_inputs/selection.json + hashes
./run.sh representation_analysis_shriaan_smoke --tag <RUN_ID>                   # NON_SCIENTIFIC_SMOKE_TEST
./run.sh representation_analysis_shriaan --tag <RUN_ID> --only behavior_eval --only extract_all
./run.sh representation_analysis_shriaan --tag <RUN_ID> --only patching_run      # after extract_all
./run.sh representation_analysis_shriaan --tag <RUN_ID> --only analysis_behavior # after behavior_eval
./run.sh representation_analysis_shriaan --tag <RUN_ID> --only analysis_similarity --only analysis_probes \
         --only analysis_classifier --only analysis_sensitivity --only analysis_sae   # after extract_all + analysis_behavior
./run.sh representation_analysis_shriaan --tag <RUN_ID> --only analysis_wording  # after analysis_probes
./run.sh representation_analysis_shriaan --tag <RUN_ID> --only analysis_patching # after patching_run
./run.sh representation_analysis_shriaan --tag <RUN_ID> --only report            # last
```

Run names are fixed, because later stages read earlier stages' outputs by name:
- `analysis_behavior/` holds the frozen pair tables;
- `analysis_probes/models/` holds the probes the wording stage reuses;
- the extraction outputs are found under `extract*/activations/`.

## Modules

| file | what it does |
|---|---|
| `ids.py` | SHA-256 stable ids and seeds, canonical JSON/JSONL, atomic writes |
| `state.py` | canonical state, exact rebuild into MiniGrid, prompt rendering (training renderer), BFS planner, all labels |
| `datasets.py` | the 7 datasets (reproduction, behavior, balanced, controlled, wording, Fixed SAE bank, patching pairs) |
| `validation.py` | rebuild, relabel and re-render every row; splits, duplicates, invariants, split registry, READMEs, checksums |
| `inventory.py` | checkpoint inventory (factors from each run's own config, adapter hashes, required-matrix check) |
| `plan.py` | frozen checkpoint/extraction selection and endpoint registry |
| `gpu.py` | behavior (vLLM greedy), extraction (forward hooks, pre-final-norm residual, action log-probs), patching, smoke test |
| `analyze.py` | behavior fairness and matching, CKA/RSA, update subspace, probes, held-out-run classifier, sensitivity, wording, patching statistics |
| `sae.py` | Fixed SAE (Top-K, width 8×3584, K pilot, 3 seeds, quality gates, f0 → f1 reward-feature replication) |
| `report.py` | validation checks, evidence matrix, fixed decision rule → `report/REPORT.md` |
| `cknna.py` | CKNNA and mutual k-NN alignment (Huh et al. 2024): local-neighbourhood similarity between models |
| `reward_axis.py` | shift-or-same tests: decision agreement, CKA per layer and iteration, update cosine, decision subspace vs rest, the target-visibility axis with controls (exact run-level permutations) |
| `stitch.py` | cross-model stitching: donor state -> orthogonal rotation + global scale -> recipient, on held-out patching pairs |
| `transfer.py` | representation-level stitching: one model's probes and action readout applied to another model's rotated states |
| `steer.py` | activation steering along the "target visible?" axis (every token, layer 24) against a random direction |
| `timecourse.py` | per-iteration comparisons (reward gap, nearest-neighbour clustering, drift, visibility axis, agreement, success) |
| `why.py` | mechanism checks: reward signal vs visibility in the training rollouts, amplification of base-model features, similarity from weights to activations to decisions |
| `games.py`, `game_findings.py` | replay every saved evaluation and training game: obstacles, loops, efficiency, shared failures, invalid actions |
| `hints.py`, `hint_findings.py` | whole full-view games with prompt hints removed, and what each hint is used for |
| `know_vs_do.py` | is "route blocked" / target direction in the representation, and does the policy act on it? |
| `geometry_inputs.py` | inputs for `analysis/probe_geometry.py` on the 7B runs: links the finer time course, builds the partial-view states |
| `geometry_tests.py` | statistics for probe geometry: run-level permutations with multiple-test correction, refit noise floor, base probes applied to trained models |
| `reward_signal.py` | both rewards scored on every saved training game and passed through the training advantage code |
| `reward_signal_parts.py` | does that agreement grow with skill, and does it come from the success reward, the shaping or the normalization? |
| `gradients.py` | policy gradients of the two rewards on the same saved games (GPU, nothing trained) |
| `cka_by_layer_all_seeds.py`, `cknna_figure.py` | same-reward vs different-reward similarity of the independent runs: CKA by layer (full view) and CKNNA (both views) |
| `hint_conflict.py` | prompts in which one hint contradicts the coordinates (GPU) |
| `reward_conflict.py` | exact optima of the 250 rooms (Sandra's solver) and whether models follow their own reward where the rewards disagree |
| `residual_geometry.py` | reward gap after removing task variables fitted on other rooms; mean shifts; shared whitening |
| `shared_failures.py` | rooms solved by any of k models; loop lengths |
| `followup_figure.py` | `paper_reward_signal.png` from the four analyses above |
| `paper_figures.py` | report and slide figures (`results/figures/paper_*.png`) |
| `conclusive.py` | no-training checks: robustness of the visibility effect, drift control, whole-episode behavior, LoRA weight space |
| `partial.py` | the same analyses for the partial-view runs (distance vs semantic, independent seeds): plan, behavior, CKA/RSA, classifier, probes, edits, patching stats, CKNNA, report |

**Partial-view prompts.** `ARL_PROMPT_FORMAT=partial_text` makes `state.py` render the partial text view with a
4-step history (step 0, so the history is empty), exactly as the runs `experiments/pickupdist_7b_partial*.json`
saw it. It also adds the label `target_visible`. Experiments: `representation_analysis_partial` (3 vs 3) and
`representation_analysis_partial5` (5 vs 5). The 3-vs-3 result is in
`results/representation_analysis_partial_<RUN_ID>/report/REPORT.md`.

## Deviations from the runbook text (all also written into the manifests)

- **Reduced extraction matrix.** Activations are extracted for 37 models: the base model, both warm-ups at
  iteration 8, the 12 branches at iterations 24 and 40, and the 10 independent runs at iteration 32. That
  replaces all 64 controlled checkpoints. Behavior covers all 64 controlled checkpoints plus the base and
  the independent runs.
- **Performance matching.** Matched pairs are computed over all checkpoints (as the runbook specifies), and
  separately over the extracted checkpoints only, which are the pairs the activation analyses can use.
- **Balanced dataset.** The best 4-placement group per room is chosen greedily, not by exhaustive
  enumeration. Two balance targets are missed and recorded as `INVALID_BALANCE`: route-blocked rows are
  19% (rare in a 5×5 room), and the first-action gap is 0.11.
- **Fixed SAE bank.** 9,970 of 10,000 rows: in 15 rooms the target is walled in, so no valid state exists.
  The dataset is recorded as failed.
- **Single-target rule.** Controlled and patching rooms need exactly one target. Roadblocks must keep the
  target reachable (+2 or more steps), because the repo defines no "recovery action" for an unreachable target.
- **Wording check scope.** The relation-word check covers the state block of the user message. The shared
  system prompt itself says "turn ... to your left".
- **Fewer, combined files.** The runbook's ~25 modules and 19 test files are condensed into the modules
  above and `tests/test_full_datasets.py` plus `tests/test_full_analysis.py`.
- **Not implemented.** The SAE feature-level patching intervention, the CrossCoder (skipped by its gate)
  and the PDF report.
- **Reward-feature effect.** The paired, prompt-centered difference (distance − semantic, averaged over the
  two sampling copies) replaces the ridge with sampling and success terms. With 4 checkpoints, that ridge is
  saturated.
