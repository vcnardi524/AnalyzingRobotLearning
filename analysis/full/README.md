# analysis/full — representation-analysis runbook (manageable version)

Implements Shriaan's *Complete Representation Analysis Execution Runbook* on branch `shriaan`
(from `9736269`). The trained GRPO adapters are read-only inputs. The only things trained here are
probes, classifiers and one sparse autoencoder.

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
