# Project reference: data appendix

Every result table of the project, for looking numbers up. Start with [PROJECT_REFERENCE.md](PROJECT_REFERENCE.md), which explains what each one means and which to trust.

**Generated** by `python -m analysis.project_reference` from the saved result files. Don't edit it by hand. Paths are relative to the repo; `results/` is on styx, not in git.

## Contents

- [D1. Integrity check: logged success recomputed from the saved games](#d1)
- [D2. Every training run on styx: settings, success at every checkpoint, training statistics](#d2)
- [D3. Linear probes: every concept, model and checkpoint (full view)](#d3)
- [D4. CKA by layer (full view)](#d4)
- [D5. The RL update: size, shared directions, reward test (full view)](#d5)
- [D6. Held-out-seed classifiers (full view)](#d6)
- [D7. Reward vs seed vs sampling: the factorial report, and the edit-sensitivity tables](#d7)
- [D8. Representation-analysis runbook, full view: final report](#d8)
- [D9. Runbook, full view: further tables](#d9)
- [D10. Partial view, 5 distance vs 5 semantic runs](#d10)
- [D11. Partial view, first analysis with 3 vs 3 runs (replaced by D10)](#d11)
- [D12. Over training: every checkpoint from iteration 1 to 80, both views](#d12)
- [D13. Robustness of the partial-view effect, whole-episode behavior, weight space](#d13)
- [D14. Mechanism checks](#d14)
- [D15. Interventions: steering and stitching](#d15)
- [D16. Replayed games, hint removal, known-vs-used](#d16)
- [D17. Probe geometry: all tests](#d17)
- [D18. All-pairs CKA matrix: group means at every layer (89 full-view models)](#d18)
- [D19. Tabular Q-learning study (Sandra)](#d19)
- [D20. Every job submitted through the launcher on styx](#d20)
- [D21. Training signal, conflict rooms, residual geometry, shared failures](#d21)

<a id="d1"></a>

## D1. Integrity check: logged success recomputed from the saved games

| check | result |
|---|---|
| training runs checked | 47 |
| evaluation files / games | 419 / 20496 |
| evaluation files whose success rate differs from the logged one | 0 |
| games whose success flag differs from the environment's final reward | 0 |
| rooms used for evaluation during training | 0–49 |
| rooms used in the 250-room evaluation | 1000–1249 |
| rooms seen in the replayed training games | 100052–199974 (156,928 games) |
| rooms in both training and evaluation | 0 |
| room seeds shared between runbook datasets or with training | [] |


<a id="d2"></a>

## D2. Every training run on styx: settings, success at every checkpoint, training statistics

*Source: `results/grpo/*/{config.json,metrics.jsonl}`, `results/pickupdist_7b_partial*/*/{config.json,metrics.jsonl}`*


### Settings that differ between runs

| run | group | view | reward | coef | seed | advantage | invalid outputs | history | start | sampling offset |
|---|---|---|---|---|---|---|---|---|---|---|
| branch_f0_distance_r0 | branch | full | distance | 0.5 | 10 | gigpo | episode_advantage | none | warm_f0 | 0 |
| branch_f0_distance_r1 | branch | full | distance | 0.5 | 10 | gigpo | episode_advantage | none | warm_f0 | 1 |
| branch_f0_semantic_r0 | branch | full | semantic | 1.0 | 10 | gigpo | episode_advantage | none | warm_f0 | 0 |
| branch_f0_semantic_r1 | branch | full | semantic | 1.0 | 10 | gigpo | episode_advantage | none | warm_f0 | 1 |
| branch_f0_sparse_r0 | branch | full | sparse | 1.0 | 10 | gigpo | episode_advantage | none | warm_f0 | 0 |
| branch_f0_sparse_r1 | branch | full | sparse | 1.0 | 10 | gigpo | episode_advantage | none | warm_f0 | 1 |
| branch_f1_distance_r0 | branch | full | distance | 0.5 | 11 | gigpo | episode_advantage | none | warm_f1 | 0 |
| branch_f1_distance_r1 | branch | full | distance | 0.5 | 11 | gigpo | episode_advantage | none | warm_f1 | 1 |
| branch_f1_semantic_r0 | branch | full | semantic | 1.0 | 11 | gigpo | episode_advantage | none | warm_f1 | 0 |
| branch_f1_semantic_r1 | branch | full | semantic | 1.0 | 11 | gigpo | episode_advantage | none | warm_f1 | 1 |
| branch_f1_sparse_r0 | branch | full | sparse | 1.0 | 11 | gigpo | episode_advantage | none | warm_f1 | 0 |
| branch_f1_sparse_r1 | branch | full | sparse | 1.0 | 11 | gigpo | episode_advantage | none | warm_f1 | 1 |
| distance | main (full view) | full | distance | 0.5 | 0 | gigpo | episode_advantage | none | base model | 0 |
| distance_seed1 | main (full view) | full | distance | 0.5 | 1 | gigpo | episode_advantage | none | base model | 0 |
| distance_seed2 | main (full view) | full | distance | 0.5 | 2 | gigpo | episode_advantage | none | base model | 0 |
| distance_seed2_rep | identical rerun | full | distance | 0.5 | 2 | gigpo | episode_advantage | none | base model | 0 |
| distance_seed3 | main (full view) | full | distance | 0.5 | 3 | gigpo | episode_advantage | none | base model | 0 |
| distance_seed4 | main (full view) | full | distance | 0.5 | 4 | gigpo | episode_advantage | none | base model | 0 |
| distance_strong_seed0 | strong (4x shaping) | full | distance | 2.0 | 0 | gigpo | episode_advantage | none | base model | 0 |
| distance_strong_seed1 | strong (4x shaping) | full | distance | 2.0 | 1 | gigpo | episode_advantage | none | base model | 0 |
| distance_strong_seed2 | strong (4x shaping) | full | distance | 2.0 | 2 | gigpo | episode_advantage | none | base model | 0 |
| pilot | pilot / smoke test | full | distance | 0.5 | 0 | gigpo | episode_advantage | none | base model | 0 |
| pilot_smokebranch | pilot / smoke test | full | semantic | 1.0 | 10 | gigpo | episode_advantage | none | pilot_smokewarm | 1 |
| pilot_smokewarm | pilot / smoke test | full | sparse | 1.0 | 10 | gigpo | episode_advantage | none | base model | 0 |
| pilot_text | pilot / smoke test | full | distance | 0.5 | 0 | gigpo | episode_advantage | none | base model | 0 |
| semantic | main (full view) | full | semantic | 1.0 | 0 | gigpo | episode_advantage | none | base model | 0 |
| semantic_seed1 | main (full view) | full | semantic | 1.0 | 1 | gigpo | episode_advantage | none | base model | 0 |
| semantic_seed2 | main (full view) | full | semantic | 1.0 | 2 | gigpo | episode_advantage | none | base model | 0 |
| semantic_seed2_rep | identical rerun | full | semantic | 1.0 | 2 | gigpo | episode_advantage | none | base model | 0 |
| semantic_seed3 | main (full view) | full | semantic | 1.0 | 3 | gigpo | episode_advantage | none | base model | 0 |
| semantic_seed4 | main (full view) | full | semantic | 1.0 | 4 | gigpo | episode_advantage | none | base model | 0 |
| semantic_strong_seed0 | strong (4x shaping) | full | semantic | 4.0 | 0 | gigpo | episode_advantage | none | base model | 0 |
| semantic_strong_seed1 | strong (4x shaping) | full | semantic | 4.0 | 1 | gigpo | episode_advantage | none | base model | 0 |
| semantic_strong_seed2 | strong (4x shaping) | full | semantic | 4.0 | 2 | gigpo | episode_advantage | none | base model | 0 |
| warm_f0 | warm-up | full | sparse | 1.0 | 10 | gigpo | episode_advantage | none | base model | 0 |
| warm_f1 | warm-up | full | sparse | 1.0 | 11 | gigpo | episode_advantage | none | base model | 0 |
| partial_distance_s0 | partial view | partial | distance | 0.5 | 0 | episode | drop | 4 | base model | 0 |
| partial_distance_s1 | partial view | partial | distance | 0.5 | 1 | episode | drop | 4 | base model | 0 |
| partial_distance_s2 | partial view | partial | distance | 0.5 | 2 | episode | drop | 4 | base model | 0 |
| partial_distance_pilot | pilot / smoke test | partial | distance | 0.5 | 0 | episode | drop | – | base model | 0 |
| partial_distance_s3 | partial view | partial | distance | 0.5 | 3 | episode | drop | 4 | base model | 0 |
| partial_distance_s4 | partial view | partial | distance | 0.5 | 4 | episode | drop | 4 | base model | 0 |
| partial_semantic_s3 | partial view | partial | semantic | 1.0 | 3 | episode | drop | 4 | base model | 0 |
| partial_semantic_s4 | partial view | partial | semantic | 1.0 | 4 | episode | drop | 4 | base model | 0 |
| partial_semantic_s0 | partial view | partial | semantic | 1.0 | 0 | episode | drop | 4 | base model | 0 |
| partial_semantic_s1 | partial view | partial | semantic | 1.0 | 1 | episode | drop | 4 | base model | 0 |
| partial_semantic_s2 | partial view | partial | semantic | 1.0 | 2 | episode | drop | 4 | base model | 0 |


### Greedy success (%) on evaluation rooms

Rooms 0–49 for every real run (pilots used fewer). A dash means no checkpoint: that run ended, or was not scheduled, there.

| run | 0 | 1 | 2 | 4 | 8 | 12 | 16 | 24 | 32 | 40 | 48 | 64 | 80 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| branch_f0_distance_r0 | – | – | – | – | 52 | 62 | 74 | 68 | 80 | 76 | – | – | – |
| branch_f0_distance_r1 | – | – | – | – | 54 | 60 | 66 | 66 | 84 | 84 | – | – | – |
| branch_f0_semantic_r0 | – | – | – | – | 54 | 60 | 78 | 80 | 82 | 82 | – | – | – |
| branch_f0_semantic_r1 | – | – | – | – | 52 | 66 | 72 | 70 | 82 | 86 | – | – | – |
| branch_f0_sparse_r0 | – | – | – | – | 54 | 60 | 72 | 72 | 88 | 92 | – | – | – |
| branch_f0_sparse_r1 | – | – | – | – | 52 | 60 | 76 | 82 | 82 | 86 | – | – | – |
| branch_f1_distance_r0 | – | – | – | – | 74 | 84 | 84 | 50 | 80 | 80 | – | – | – |
| branch_f1_distance_r1 | – | – | – | – | 72 | 72 | 80 | 82 | 88 | 86 | – | – | – |
| branch_f1_semantic_r0 | – | – | – | – | 74 | 82 | 80 | 86 | 88 | 88 | – | – | – |
| branch_f1_semantic_r1 | – | – | – | – | 74 | 76 | 80 | 58 | 84 | 86 | – | – | – |
| branch_f1_sparse_r0 | – | – | – | – | 74 | 80 | 80 | 78 | 70 | 84 | – | – | – |
| branch_f1_sparse_r1 | – | – | – | – | 72 | 76 | 74 | 86 | 78 | 76 | – | – | – |
| distance | 22 | 26 | 24 | 16 | 52 | 76 | 76 | 84 | 82 | – | 86 | 88 | 86 |
| distance_seed1 | 22 | 44 | 52 | 20 | 64 | 72 | 68 | 68 | 70 | – | 66 | 72 | 72 |
| distance_seed2 | 22 | 6 | 12 | 2 | 44 | 76 | 88 | 88 | 86 | – | 86 | 84 | 88 |
| distance_seed2_rep | 22 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 74 | – | 90 | 86 | 86 |
| distance_seed3 | 22 | 38 | 44 | 52 | 64 | 66 | 66 | 68 | 78 | – | 86 | 90 | 88 |
| distance_seed4 | 22 | 20 | 34 | 66 | 50 | 64 | 62 | 70 | 78 | – | 78 | 86 | 74 |
| distance_strong_seed0 | 22 | 46 | 50 | 36 | 54 | 80 | 76 | 66 | 74 | – | 72 | – | – |
| distance_strong_seed1 | 22 | 10 | 2 | 34 | 74 | 72 | 74 | 76 | 82 | – | 82 | 0 | – |
| distance_strong_seed2 | 22 | 30 | 44 | 56 | 84 | 86 | 90 | 90 | 82 | – | 80 | – | – |
| pilot | 0 | 0 | 0 | – | – | – | – | – | – | – | – | – | – |
| pilot_smokebranch | – | 0 | 0 | – | – | – | – | – | – | – | – | – | – |
| pilot_smokewarm | 0 | 0 | – | – | – | – | – | – | – | – | – | – | – |
| pilot_text | 10 | – | – | – | – | – | – | – | – | – | – | – | – |
| semantic | 22 | 26 | 24 | 40 | 48 | 60 | 72 | 76 | 86 | – | 84 | 86 | 82 |
| semantic_seed1 | 22 | 30 | 38 | 54 | 72 | 72 | 62 | 70 | 66 | – | 80 | 88 | – |
| semantic_seed2 | 22 | 0 | 0 | 0 | 30 | 82 | 88 | 82 | 88 | – | – | – | – |
| semantic_seed2_rep | 22 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | – | 0 | 0 | 0 |
| semantic_seed3 | 22 | 38 | 40 | 58 | 74 | 84 | 82 | 86 | 88 | – | 88 | – | – |
| semantic_seed4 | 22 | 26 | 20 | 14 | 42 | 50 | 68 | 76 | 84 | – | 82 | 88 | 92 |
| semantic_strong_seed0 | 22 | 30 | 24 | 36 | 50 | 70 | 76 | 84 | 74 | – | 88 | 92 | 92 |
| semantic_strong_seed1 | 22 | 24 | 30 | 76 | 76 | 66 | 70 | 72 | 62 | – | 86 | 88 | – |
| semantic_strong_seed2 | 22 | 0 | 0 | 0 | 0 | 0 | 0 | 62 | 80 | – | 88 | – | – |
| warm_f0 | 22 | – | – | 28 | 54 | – | – | – | – | – | – | – | – |
| warm_f1 | 22 | – | – | 74 | 72 | – | – | – | – | – | – | – | – |
| partial_distance_s0 | 70 | 68 | 74 | 54 | 66 | 54 | 78 | 80 | 80 | – | 96 | 96 | 90 |
| partial_distance_s1 | 70 | 62 | 68 | 60 | 80 | 88 | 80 | 94 | 78 | – | 90 | 88 | 84 |
| partial_distance_s2 | 70 | 68 | 76 | 70 | 80 | 72 | 82 | 76 | 76 | – | 78 | 90 | 88 |
| partial_distance_pilot | 70 | – | – | – | – | – | – | – | – | – | – | – | – |
| partial_distance_s3 | 70 | 74 | 60 | 86 | 90 | 94 | 66 | 78 | 86 | – | 96 | 86 | 88 |
| partial_distance_s4 | 70 | 60 | 56 | 54 | 54 | 48 | 76 | 68 | 84 | – | 92 | 84 | 92 |
| partial_semantic_s3 | 70 | 70 | 34 | 66 | 78 | 76 | 82 | 78 | 68 | – | 70 | 98 | 92 |
| partial_semantic_s4 | 70 | 66 | 60 | 66 | 46 | 8 | 16 | 82 | 84 | – | 92 | 62 | 90 |
| partial_semantic_s0 | 70 | 72 | 86 | 80 | 86 | 80 | 66 | 78 | 92 | – | 90 | 90 | 88 |
| partial_semantic_s1 | 70 | 76 | 76 | 80 | 78 | 68 | 66 | 68 | 78 | – | 82 | 86 | 84 |
| partial_semantic_s2 | 70 | 68 | 72 | 60 | 74 | 62 | 76 | 86 | 64 | – | 76 | 90 | 86 |

Evaluations at other iterations (a run that stops early is evaluated once more at the end): distance_strong_seed0 70 (iteration 53), distance_strong_seed1 84 (iteration 72), distance_strong_seed2 80 (iteration 49), pilot_text 30 (iteration 3), pilot_text 45 (iteration 6), semantic_seed2 88 (iteration 46), semantic_seed3 88 (iteration 50), semantic_strong_seed1 88 (iteration 65), semantic_strong_seed2 88 (iteration 50), partial_distance_pilot 70 (iteration 3).

`distance_strong_seed1` shows 0 at iteration 64 because it collapsed at iterations 59-65 (unparseable answers) and then recovered.


### Training statistics

*Worst sampled success* is the lowest training success in iterations 2–12 (relative to the run's first iteration), where early collapse shows. *Iterations without signal*: every group had identical returns, so nothing was trained. *Games* = 64 per iteration.

| run | last iteration | hours | first sampled success | worst sampled success | last sampled success | iterations without signal | mean invalid rate | last eval: episode length | last eval: invalid rate |
|---|---|---|---|---|---|---|---|---|---|
| branch_f0_distance_r0 | 40 | 0.66 | 0.72 | 0.55 | 0.88 | 1 | 0.00 | 15.58 | 0.00 |
| branch_f0_distance_r1 | 40 | 0.88 | 0.72 | 0.42 | 0.89 | 1 | 0.01 | 12.26 | 0.00 |
| branch_f0_semantic_r0 | 40 | 0.40 | 0.72 | 0.61 | 1 | 2 | 0.02 | 12.16 | 0.01 |
| branch_f0_semantic_r1 | 40 | 0.63 | 0.69 | 0.62 | 0.81 | 3 | 0.30 | 11.50 | 0.51 |
| branch_f0_sparse_r0 | 40 | 0.36 | 0.75 | 0.58 | 1 | 6 | 0.04 | 9.16 | 0.00 |
| branch_f0_sparse_r1 | 40 | 0.38 | 0.69 | 0.62 | 0.98 | 4 | 0.02 | 11.44 | 0.01 |
| branch_f1_distance_r0 | 40 | 0.65 | 0.91 | 0.80 | 0.92 | 0 | 0.04 | 13.92 | 0.00 |
| branch_f1_distance_r1 | 40 | 0.61 | 0.89 | 0.72 | 0.88 | 2 | 0.02 | 11.34 | 0.11 |
| branch_f1_semantic_r0 | 40 | 0.41 | 0.89 | 0.77 | 0.88 | 0 | 0.01 | 10.64 | 0.00 |
| branch_f1_semantic_r1 | 40 | 0.42 | 0.88 | 0.70 | 0.88 | 1 | 0.09 | 11.64 | 0.00 |
| branch_f1_sparse_r0 | 40 | 0.36 | 0.89 | 0.66 | 0.91 | 3 | 0.09 | 12.38 | 0.11 |
| branch_f1_sparse_r1 | 40 | 0.41 | 0.89 | 0.77 | 0.95 | 3 | 0.08 | 14.88 | 0.29 |
| distance | 80 | 1.96 | 0.30 | 0.39 | 0.97 | 6 | 0.06 | 11.48 | 0.23 |
| distance_seed1 | 80 | 1.60 | 0.52 | 0.45 | 0.75 | 4 | 0.09 | 17.26 | 0.15 |
| distance_seed2 | 80 | 1.72 | 0.41 | 0.27 | 0.88 | 8 | 0.00 | 10.86 | 0.00 |
| distance_seed2_rep | 80 | 1.91 | 0.41 | 0 | 0.92 | 4 | 0.00 | 11.34 | 0.00 |
| distance_seed3 | 80 | 2.15 | 0.83 | 0.41 | 0.62 | 6 | 0.15 | 10.52 | 0.08 |
| distance_seed4 | 80 | 1.75 | 0.55 | 0.25 | 0.75 | 2 | 0.01 | 16.38 | 0.00 |
| distance_strong_seed0 | 53 | 1.38 | 0.30 | 0.47 | 1 | 6 | 0.00 | 17.94 | 0.00 |
| distance_strong_seed1 | 72 | 1.49 | 0.52 | 0.34 | 1 | 6 | 0.06 | 12.86 | 0.00 |
| distance_strong_seed2 | 49 | 1.04 | 0.41 | 0.64 | 1 | 6 | 0.01 | 13.80 | 0.00 |
| pilot | 2 | 0.12 | 0 | 0 | 0 | 1 | 0.00 | 49 | 0.00 |
| pilot_smokebranch | 2 | 0.01 | 0.75 | – | 0.75 | 0 | 0.00 | 49 | 0.00 |
| pilot_smokewarm | 1 | 0.00 | 0 | – | 0 | 1 | 0.01 | 49 | 0.00 |
| pilot_text | 6 | 0.30 | 0.30 | 0.44 | 0.78 | 0 | 0.00 | 28.70 | 0.00 |
| semantic | 80 | 1.08 | 0.30 | 0.33 | 0.88 | 15 | 0.12 | 8.34 | 0.26 |
| semantic_seed1 | 67 | 0.72 | 0.50 | 0.42 | 0.88 | 14 | 0.01 | 10.66 | 0.00 |
| semantic_seed2 | 46 | 0.87 | 0.41 | 0.06 | 0.88 | 10 | 0.00 | 10.52 | 0.00 |
| semantic_seed2_rep | 80 | 2.27 | 0.41 | 0 | 0.05 | 0 | 0.01 | 49 | 0.00 |
| semantic_seed3 | 50 | 0.60 | 0.83 | 0.39 | 0.88 | 8 | 0.01 | 10.46 | 0.00 |
| semantic_seed4 | 80 | 2.05 | 0.55 | 0.28 | 0.88 | 11 | 0.42 | 9.04 | 0.50 |
| semantic_strong_seed0 | 80 | 1.13 | 0.30 | 0.38 | 0.88 | 7 | 0.02 | 8.90 | 0.01 |
| semantic_strong_seed1 | 65 | 0.87 | 0.50 | 0.47 | 0.88 | 12 | 0.01 | 10.60 | 0.00 |
| semantic_strong_seed2 | 50 | 1.63 | 0.41 | 0 | 1 | 8 | 0.03 | 10.60 | 0.00 |
| warm_f0 | 8 | 0.25 | 0.53 | 0.34 | 0.70 | 0 | 0.01 | 25 | 0.00 |
| warm_f1 | 8 | 0.26 | 0.23 | 0.58 | 0.81 | 0 | 0.03 | 17.52 | 0.00 |
| partial_distance_s0 | 80 | 1.67 | 0.73 | 0.42 | 0.97 | 2 | 0.10 | 6.12 | 0.05 |
| partial_distance_s1 | 80 | 2.61 | 0.72 | 0.70 | 0.83 | 2 | 0.04 | 5.18 | 0.09 |
| partial_distance_s2 | 80 | 2.16 | 0.95 | 0.39 | 1 | 3 | 0.07 | 7.44 | 0.04 |
| partial_distance_pilot | 3 | 1.37 | 0.67 | 0.53 | 0.53 | 0 | 0.09 | 15.75 | 0.18 |
| partial_distance_s3 | 80 | 2.03 | 0.89 | 0.66 | 0.73 | 5 | 0.07 | 5.44 | 0.07 |
| partial_distance_s4 | 80 | 2.34 | 0.88 | 0.52 | 1 | 1 | 0.08 | 6.96 | 0.03 |
| partial_semantic_s3 | 80 | 1.87 | 0.89 | 0.69 | 0.91 | 7 | 0.07 | 5.52 | 0.05 |
| partial_semantic_s4 | 80 | 2.57 | 0.88 | 0.38 | 0.88 | 0 | 0.50 | 10.70 | 0.50 |
| partial_semantic_s0 | 80 | 3.20 | 0.73 | 0.48 | 1 | 3 | 0.08 | 11.54 | 0.16 |
| partial_semantic_s1 | 80 | 1.84 | 0.73 | 0.73 | 0.91 | 5 | 0.11 | 5 | 0.09 |
| partial_semantic_s2 | 80 | 1.86 | 0.95 | 0.42 | 1 | 0 | 0.09 | 7.28 | 0.05 |


### Zero-shot baselines (no training)

| experiment | run | observation | history | games | success | episode length | mixed groups | actions |
|---|---|---|---|---|---|---|---|---|
| baseline | act_greedy | full_grid | none | 50 | 0 | 49 | – | MOVE_FORWARD 2441, TURN_LEFT 8, TURN_RIGHT 1 |
| baseline | groups_k8 | full_grid | none | 64 | 0 | 49 | 0/8 | MOVE_FORWARD 3086, TURN_RIGHT 30, TURN_LEFT 20 |
| partial_baseline | act_greedy | text | all steps | 50 | 0.64 | 22.30 | – | TURN_LEFT 241, MOVE_FORWARD 384, PICKUP 96, DROP 194, TURN_RIGHT 200 |
| partial_baseline | groups_k8 | text | all steps | 64 | 0.78 | 16.89 | 3/8 | TURN_RIGHT 195, MOVE_FORWARD 372, TURN_LEFT 194, PICKUP 127, DROP 193 |
| partial_h4_baseline | act_greedy | text | 4 | 50 | 0.70 | 20.40 | – | TURN_LEFT 312, MOVE_FORWARD 306, PICKUP 98, TURN_RIGHT 256, DROP 48 |
| partial_h4_baseline | groups_k8 | text | 4 | 64 | 0.80 | 16.05 | 3/8 | TURN_RIGHT 242, MOVE_FORWARD 293, TURN_LEFT 269, PICKUP 153, DROP 70 |
| text_baseline | act_greedy | full_text | none | 50 | 0.20 | 40.08 | – | TURN_LEFT 543, TURN_RIGHT 665, MOVE_FORWARD 786, PICKUP 10 |
| text_baseline | groups_k8 | full_text | none | 64 | 0.67 | 24.30 | 3/8 | TURN_RIGHT 590, TURN_LEFT 330, MOVE_FORWARD 587, PICKUP 48 |


<a id="d3"></a>

## D3. Linear probes: every concept, model and checkpoint (full view)

*Source: `results/probing/<run>/results_v2.json`*

Mean over layers 19–28. R² for `dist`, accuracy for the others. The `strong_seed1` row `distance_64` is a collapsed checkpoint (0% success), so don't read anything into it. 491 test states from 50 rooms (`opt_action` 392, `target_closer` 460, `target_type` 207 from 21 rooms, `target_color` 168 from 17 rooms). `initial` is training seed 0.

| run | model_iteration | dist | target_dir | front_match | n_targets | opt_action | facing | target_closer | target_type | target_color |
|---|---|---|---|---|---|---|---|---|---|---|
| – | guessing | 0.000 | 0.371 | 0.609 | 0.613 | 0.260 | 0.263 | 0.624 | 0.382 | 0.202 |
| any | base | 0.706 | 0.788 | 0.999 | 0.840 | 0.841 | 0.996 | 0.914 | 0.700 | 0.227 |
| initial | distance_12 | 0.706 | 0.819 | 1.000 | 0.849 | 0.871 | 0.997 | 0.927 | 0.751 | 0.303 |
| initial | distance_32 | 0.705 | 0.824 | 1.000 | 0.877 | 0.871 | 0.994 | 0.918 | 0.736 | 0.323 |
| initial | distance_4 | 0.704 | 0.816 | 0.999 | 0.843 | 0.867 | 0.996 | 0.907 | 0.756 | 0.255 |
| initial | distance_80 | 0.734 | 0.862 | 1.000 | 0.869 | 0.904 | 0.991 | 0.923 | 0.725 | 0.380 |
| initial | semantic_12 | 0.725 | 0.796 | 1.000 | 0.869 | 0.876 | 0.994 | 0.927 | 0.730 | 0.291 |
| initial | semantic_32 | 0.708 | 0.767 | 1.000 | 0.870 | 0.849 | 0.993 | 0.932 | 0.680 | 0.275 |
| initial | semantic_4 | 0.701 | 0.808 | 0.999 | 0.850 | 0.874 | 0.993 | 0.907 | 0.679 | 0.260 |
| initial | semantic_80 | 0.731 | 0.795 | 1.000 | 0.859 | 0.851 | 0.993 | 0.928 | 0.714 | 0.357 |
| seed1 | distance_12 | 0.716 | 0.788 | 0.999 | 0.856 | 0.877 | 0.988 | 0.916 | 0.744 | 0.342 |
| seed1 | distance_32 | 0.711 | 0.769 | 1.000 | 0.885 | 0.845 | 0.994 | 0.921 | 0.777 | 0.261 |
| seed1 | distance_4 | 0.707 | 0.798 | 0.999 | 0.860 | 0.868 | 0.995 | 0.903 | 0.749 | 0.329 |
| seed1 | distance_64 | 0.711 | 0.755 | 1.000 | 0.908 | 0.855 | 0.998 | 0.909 | 0.753 | 0.242 |
| seed1 | semantic_12 | 0.712 | 0.790 | 1.000 | 0.864 | 0.862 | 0.975 | 0.909 | 0.703 | 0.308 |
| seed1 | semantic_32 | 0.712 | 0.809 | 0.999 | 0.869 | 0.856 | 0.978 | 0.914 | 0.708 | 0.275 |
| seed1 | semantic_4 | 0.698 | 0.801 | 0.998 | 0.848 | 0.851 | 0.996 | 0.909 | 0.702 | 0.271 |
| seed1 | semantic_64 | 0.690 | 0.789 | 1.000 | 0.859 | 0.873 | 0.975 | 0.910 | 0.662 | 0.260 |
| seed2 | distance_12 | 0.713 | 0.789 | 1.000 | 0.856 | 0.846 | 0.992 | 0.918 | 0.725 | 0.240 |
| seed2 | distance_32 | 0.724 | 0.778 | 1.000 | 0.870 | 0.861 | 0.993 | 0.915 | 0.694 | 0.226 |
| seed2 | distance_4 | 0.714 | 0.785 | 1.000 | 0.875 | 0.852 | 0.993 | 0.917 | 0.720 | 0.224 |
| seed2 | semantic_12 | 0.696 | 0.795 | 1.000 | 0.846 | 0.840 | 0.995 | 0.912 | 0.701 | 0.274 |
| seed2 | semantic_32 | 0.688 | 0.781 | 1.000 | 0.860 | 0.842 | 0.998 | 0.921 | 0.692 | 0.268 |
| seed2 | semantic_4 | 0.695 | 0.783 | 1.000 | 0.855 | 0.854 | 0.998 | 0.903 | 0.731 | 0.281 |
| seed3 | distance_12 | 0.713 | 0.818 | 1.000 | 0.862 | 0.871 | 0.989 | 0.913 | 0.708 | 0.284 |
| seed3 | distance_32 | 0.738 | 0.842 | 1.000 | 0.866 | 0.867 | 0.997 | 0.927 | 0.740 | 0.360 |
| seed3 | distance_4 | 0.698 | 0.810 | 0.997 | 0.832 | 0.863 | 0.982 | 0.918 | 0.707 | 0.215 |
| seed3 | distance_48 | 0.753 | 0.856 | 1.000 | 0.856 | 0.886 | 0.999 | 0.922 | 0.739 | 0.368 |
| seed3 | semantic_12 | 0.708 | 0.789 | 1.000 | 0.851 | 0.853 | 0.983 | 0.913 | 0.689 | 0.270 |
| seed3 | semantic_32 | 0.708 | 0.785 | 1.000 | 0.873 | 0.848 | 0.992 | 0.917 | 0.701 | 0.295 |
| seed3 | semantic_4 | 0.697 | 0.787 | 0.998 | 0.836 | 0.838 | 0.988 | 0.919 | 0.671 | 0.262 |
| seed3 | semantic_48 | 0.700 | 0.799 | 1.000 | 0.883 | 0.857 | 0.991 | 0.932 | 0.667 | 0.295 |
| seed4 | distance_12 | 0.706 | 0.796 | 1.000 | 0.855 | 0.839 | 0.981 | 0.907 | 0.746 | 0.285 |
| seed4 | distance_32 | 0.721 | 0.825 | 1.000 | 0.853 | 0.880 | 0.984 | 0.913 | 0.736 | 0.287 |
| seed4 | distance_4 | 0.716 | 0.800 | 1.000 | 0.866 | 0.861 | 0.994 | 0.911 | 0.733 | 0.285 |
| seed4 | distance_80 | 0.719 | 0.794 | 1.000 | 0.849 | 0.842 | 0.970 | 0.924 | 0.642 | 0.336 |
| seed4 | semantic_12 | 0.730 | 0.844 | 1.000 | 0.837 | 0.863 | 0.998 | 0.924 | 0.737 | 0.262 |
| seed4 | semantic_32 | 0.718 | 0.828 | 1.000 | 0.851 | 0.859 | 0.989 | 0.926 | 0.730 | 0.301 |
| seed4 | semantic_4 | 0.713 | 0.826 | 0.996 | 0.861 | 0.867 | 0.996 | 0.909 | 0.714 | 0.259 |
| seed4 | semantic_80 | 0.721 | 0.841 | 1.000 | 0.873 | 0.889 | 0.989 | 0.938 | 0.746 | 0.397 |
| strong_seed0 | distance_12 | 0.697 | 0.768 | 0.999 | 0.871 | 0.847 | 0.994 | 0.926 | 0.694 | 0.296 |
| strong_seed0 | distance_32 | 0.736 | 0.818 | 0.998 | 0.838 | 0.859 | 0.994 | 0.918 | 0.697 | 0.280 |
| strong_seed0 | distance_4 | 0.717 | 0.808 | 0.998 | 0.834 | 0.861 | 0.998 | 0.910 | 0.747 | 0.302 |
| strong_seed0 | distance_48 | 0.737 | 0.846 | 1.000 | 0.850 | 0.886 | 0.985 | 0.923 | 0.653 | 0.293 |
| strong_seed0 | semantic_12 | 0.734 | 0.818 | 1.000 | 0.893 | 0.887 | 0.997 | 0.916 | 0.754 | 0.353 |
| strong_seed0 | semantic_32 | 0.747 | 0.812 | 1.000 | 0.889 | 0.869 | 0.991 | 0.926 | 0.756 | 0.312 |
| strong_seed0 | semantic_4 | 0.712 | 0.805 | 0.999 | 0.859 | 0.868 | 0.996 | 0.910 | 0.722 | 0.257 |
| strong_seed0 | semantic_48 | 0.743 | 0.787 | 1.000 | 0.926 | 0.859 | 0.993 | 0.928 | 0.731 | 0.325 |
| strong_seed1 | distance_12 | 0.718 | 0.794 | 1.000 | 0.853 | 0.854 | 0.986 | 0.920 | 0.706 | 0.309 |
| strong_seed1 | distance_32 | 0.717 | 0.797 | 1.000 | 0.864 | 0.855 | 0.988 | 0.916 | 0.684 | 0.294 |
| strong_seed1 | distance_4 | 0.718 | 0.816 | 1.000 | 0.851 | 0.855 | 1.000 | 0.910 | 0.720 | 0.278 |
| strong_seed1 | distance_64 | 0.743 | 0.818 | 1.000 | 0.876 | 0.870 | 0.990 | 0.925 | 0.686 | 0.347 |
| strong_seed1 | semantic_12 | 0.705 | 0.779 | 1.000 | 0.856 | 0.867 | 0.996 | 0.913 | 0.717 | 0.280 |
| strong_seed1 | semantic_32 | 0.725 | 0.845 | 1.000 | 0.863 | 0.895 | 0.990 | 0.920 | 0.659 | 0.283 |
| strong_seed1 | semantic_4 | 0.709 | 0.807 | 0.999 | 0.854 | 0.844 | 0.999 | 0.913 | 0.735 | 0.274 |
| strong_seed1 | semantic_64 | 0.705 | 0.801 | 1.000 | 0.853 | 0.840 | 0.996 | 0.924 | 0.684 | 0.232 |
| strong_seed2 | distance_12 | 0.712 | 0.774 | 1.000 | 0.868 | 0.826 | 0.997 | 0.891 | 0.682 | 0.268 |
| strong_seed2 | distance_32 | 0.718 | 0.781 | 1.000 | 0.846 | 0.856 | 0.991 | 0.915 | 0.682 | 0.304 |
| strong_seed2 | distance_4 | 0.710 | 0.758 | 1.000 | 0.871 | 0.832 | 0.998 | 0.908 | 0.699 | 0.257 |
| strong_seed2 | distance_48 | 0.725 | 0.803 | 1.000 | 0.857 | 0.885 | 0.996 | 0.927 | 0.663 | 0.248 |
| strong_seed2 | semantic_12 | 0.731 | 0.812 | 0.999 | 0.865 | 0.864 | 0.999 | 0.916 | 0.738 | 0.276 |
| strong_seed2 | semantic_32 | 0.678 | 0.753 | 1.000 | 0.881 | 0.839 | 0.994 | 0.905 | 0.700 | 0.207 |
| strong_seed2 | semantic_4 | 0.710 | 0.811 | 0.999 | 0.847 | 0.854 | 0.996 | 0.909 | 0.726 | 0.214 |
| strong_seed2 | semantic_48 | 0.694 | 0.785 | 1.000 | 0.860 | 0.862 | 0.992 | 0.909 | 0.721 | 0.198 |


### Distance minus semantic, same training seed, every shared checkpoint

95% cluster-bootstrap intervals over test rooms. They cover noise from the choice of test rooms for this one pair of models, **not** variation between training runs. Bold = the interval excludes 0. No correction for multiple tests.

| run | concept | 1st checkpoint | 2nd | 3rd | 4th |
|---|---|---|---|---|---|
| initial | dist | it 4: +0.003 [-0.017, +0.023] | it 12: -0.019 [-0.045, +0.006] | it 32: -0.003 [-0.033, +0.033] | it 80: +0.003 [-0.026, +0.036] |
| initial | target_dir | it 4: +0.009 [-0.009, +0.028] | **it 12: +0.023 [+0.003, +0.045]** | **it 32: +0.057 [+0.035, +0.083]** | **it 80: +0.067 [+0.042, +0.090]** |
| initial | front_match | it 4: +0.000 [-0.000, +0.001] | it 12: -0.000 [-0.001, +0.000] | it 32: +0.000 [+0.000, +0.000] | it 80: +0.000 [+0.000, +0.000] |
| initial | n_targets | it 4: -0.007 [-0.030, +0.015] | it 12: -0.020 [-0.045, +0.003] | it 32: +0.006 [-0.021, +0.038] | it 80: +0.009 [-0.016, +0.035] |
| initial | opt_action | it 4: -0.007 [-0.023, +0.009] | it 12: -0.005 [-0.019, +0.009] | it 32: +0.023 [-0.006, +0.049] | **it 80: +0.054 [+0.031, +0.077]** |
| initial | facing | it 4: +0.002 [-0.001, +0.007] | it 12: +0.003 [-0.000, +0.006] | it 32: +0.001 [-0.005, +0.008] | it 80: -0.002 [-0.008, +0.004] |
| initial | target_closer | it 4: +0.000 [-0.013, +0.015] | it 12: -0.000 [-0.012, +0.014] | it 32: -0.013 [-0.030, +0.002] | it 80: -0.005 [-0.019, +0.008] |
| initial | target_type | **it 4: +0.077 [+0.042, +0.113]** | it 12: +0.020 [-0.013, +0.056] | **it 32: +0.056 [+0.004, +0.112]** | it 80: +0.011 [-0.045, +0.073] |
| initial | target_color | it 4: -0.005 [-0.046, +0.038] | it 12: +0.012 [-0.027, +0.050] | it 32: +0.048 [-0.005, +0.103] | it 80: +0.024 [-0.042, +0.086] |
| seed1 | dist | it 4: +0.009 [-0.016, +0.033] | it 12: +0.004 [-0.019, +0.026] | it 32: -0.001 [-0.033, +0.028] | it 64: +0.021 [-0.017, +0.056] |
| seed1 | target_dir | it 4: -0.003 [-0.021, +0.016] | it 12: -0.001 [-0.025, +0.022] | **it 32: -0.040 [-0.066, -0.014]** | **it 64: -0.034 [-0.058, -0.009]** |
| seed1 | front_match | it 4: +0.001 [-0.001, +0.003] | it 12: -0.001 [-0.003, +0.000] | it 32: +0.001 [+0.000, +0.001] | it 64: +0.000 [+0.000, +0.000] |
| seed1 | n_targets | it 4: +0.012 [-0.009, +0.036] | it 12: -0.008 [-0.037, +0.019] | **it 32: +0.016 [+0.001, +0.032]** | **it 64: +0.049 [+0.023, +0.080]** |
| seed1 | opt_action | **it 4: +0.017 [+0.003, +0.032]** | it 12: +0.015 [-0.005, +0.034] | it 32: -0.010 [-0.038, +0.016] | it 64: -0.018 [-0.046, +0.012] |
| seed1 | facing | it 4: -0.001 [-0.006, +0.005] | **it 12: +0.013 [+0.004, +0.022]** | **it 32: +0.016 [+0.008, +0.026]** | **it 64: +0.023 [+0.016, +0.031]** |
| seed1 | target_closer | it 4: -0.005 [-0.021, +0.011] | it 12: +0.008 [-0.006, +0.023] | it 32: +0.007 [-0.009, +0.024] | it 64: -0.002 [-0.015, +0.013] |
| seed1 | target_type | **it 4: +0.047 [+0.017, +0.077]** | **it 12: +0.041 [+0.001, +0.088]** | **it 32: +0.069 [+0.020, +0.120]** | **it 64: +0.091 [+0.029, +0.155]** |
| seed1 | target_color | **it 4: +0.057 [+0.005, +0.109]** | it 12: +0.033 [-0.021, +0.086] | it 32: -0.014 [-0.067, +0.044] | it 64: -0.017 [-0.074, +0.039] |
| seed2 | dist | it 4: +0.020 [-0.009, +0.048] | it 12: +0.018 [-0.011, +0.045] | **it 32: +0.036 [+0.010, +0.063]** | – |
| seed2 | target_dir | it 4: +0.002 [-0.022, +0.024] | it 12: -0.007 [-0.028, +0.014] | it 32: -0.003 [-0.026, +0.018] | – |
| seed2 | front_match | it 4: +0.000 [+0.000, +0.000] | it 12: +0.000 [+0.000, +0.001] | it 32: +0.000 [+0.000, +0.000] | – |
| seed2 | n_targets | **it 4: +0.021 [+0.006, +0.039]** | it 12: +0.010 [-0.008, +0.028] | it 32: +0.011 [-0.009, +0.033] | – |
| seed2 | opt_action | it 4: -0.001 [-0.024, +0.020] | it 12: +0.006 [-0.016, +0.028] | it 32: +0.019 [-0.007, +0.047] | – |
| seed2 | facing | **it 4: -0.005 [-0.010, -0.000]** | it 12: -0.002 [-0.007, +0.002] | **it 32: -0.005 [-0.011, -0.001]** | – |
| seed2 | target_closer | it 4: +0.014 [-0.000, +0.029] | it 12: +0.006 [-0.007, +0.019] | it 32: -0.006 [-0.018, +0.006] | – |
| seed2 | target_type | it 4: -0.011 [-0.057, +0.038] | it 12: +0.024 [-0.032, +0.079] | it 32: +0.002 [-0.048, +0.057] | – |
| seed2 | target_color | it 4: -0.057 [-0.117, +0.014] | it 12: -0.034 [-0.073, +0.001] | **it 32: -0.042 [-0.077, -0.012]** | – |
| seed3 | dist | it 4: +0.002 [-0.017, +0.020] | it 12: +0.005 [-0.027, +0.040] | **it 32: +0.030 [+0.007, +0.055]** | **it 48: +0.053 [+0.031, +0.078]** |
| seed3 | target_dir | **it 4: +0.024 [+0.006, +0.041]** | **it 12: +0.028 [+0.009, +0.047]** | **it 32: +0.057 [+0.033, +0.080]** | **it 48: +0.057 [+0.035, +0.079]** |
| seed3 | front_match | it 4: -0.001 [-0.003, +0.000] | it 12: -0.000 [-0.001, +0.000] | it 32: +0.000 [+0.000, +0.000] | it 48: +0.000 [+0.000, +0.000] |
| seed3 | n_targets | it 4: -0.004 [-0.026, +0.020] | it 12: +0.012 [-0.013, +0.038] | it 32: -0.007 [-0.028, +0.015] | **it 48: -0.027 [-0.056, -0.002]** |
| seed3 | opt_action | **it 4: +0.024 [+0.007, +0.042]** | **it 12: +0.018 [+0.000, +0.037]** | it 32: +0.019 [-0.006, +0.046] | **it 48: +0.028 [+0.004, +0.052]** |
| seed3 | facing | it 4: -0.006 [-0.015, +0.002] | it 12: +0.007 [-0.001, +0.014] | **it 32: +0.005 [+0.001, +0.010]** | **it 48: +0.009 [+0.004, +0.013]** |
| seed3 | target_closer | it 4: -0.001 [-0.010, +0.008] | it 12: +0.000 [-0.014, +0.014] | it 32: +0.010 [-0.002, +0.023] | it 48: -0.011 [-0.027, +0.005] |
| seed3 | target_type | it 4: +0.036 [-0.006, +0.079] | it 12: +0.018 [-0.024, +0.059] | it 32: +0.039 [-0.013, +0.088] | **it 48: +0.071 [+0.023, +0.123]** |
| seed3 | target_color | it 4: -0.047 [-0.098, +0.004] | it 12: +0.014 [-0.025, +0.054] | **it 32: +0.065 [+0.013, +0.124]** | **it 48: +0.073 [+0.028, +0.126]** |
| seed4 | dist | it 4: +0.003 [-0.024, +0.031] | it 12: -0.024 [-0.051, +0.003] | it 32: +0.003 [-0.024, +0.029] | it 80: -0.003 [-0.038, +0.033] |
| seed4 | target_dir | **it 4: -0.026 [-0.045, -0.006]** | **it 12: -0.048 [-0.077, -0.020]** | it 32: -0.003 [-0.026, +0.018] | **it 80: -0.047 [-0.072, -0.018]** |
| seed4 | front_match | **it 4: +0.004 [+0.001, +0.007]** | it 12: +0.000 [-0.001, +0.001] | it 32: +0.000 [+0.000, +0.000] | it 80: +0.000 [+0.000, +0.000] |
| seed4 | n_targets | it 4: +0.005 [-0.023, +0.031] | it 12: +0.017 [-0.015, +0.050] | it 32: +0.002 [-0.025, +0.029] | it 80: -0.024 [-0.055, +0.002] |
| seed4 | opt_action | it 4: -0.007 [-0.022, +0.007] | it 12: -0.024 [-0.050, +0.000] | it 32: +0.020 [-0.002, +0.047] | **it 80: -0.047 [-0.077, -0.016]** |
| seed4 | facing | it 4: -0.002 [-0.006, +0.003] | **it 12: -0.017 [-0.024, -0.010]** | it 32: -0.005 [-0.012, +0.002] | **it 80: -0.019 [-0.033, -0.007]** |
| seed4 | target_closer | it 4: +0.002 [-0.013, +0.017] | it 12: -0.017 [-0.036, +0.001] | it 32: -0.013 [-0.027, +0.002] | it 80: -0.014 [-0.031, +0.001] |
| seed4 | target_type | it 4: +0.018 [-0.028, +0.057] | it 12: +0.009 [-0.058, +0.076] | it 32: +0.006 [-0.043, +0.059] | **it 80: -0.104 [-0.159, -0.049]** |
| seed4 | target_color | it 4: +0.026 [-0.002, +0.057] | it 12: +0.023 [-0.016, +0.062] | it 32: -0.014 [-0.052, +0.027] | **it 80: -0.061 [-0.113, -0.007]** |
| strong_seed0 | dist | it 4: +0.004 [-0.017, +0.029] | **it 12: -0.037 [-0.070, -0.007]** | it 32: -0.010 [-0.031, +0.013] | it 48: -0.006 [-0.037, +0.026] |
| strong_seed0 | target_dir | it 4: +0.002 [-0.014, +0.019] | **it 12: -0.050 [-0.076, -0.023]** | it 32: +0.006 [-0.020, +0.037] | **it 48: +0.059 [+0.035, +0.083]** |
| strong_seed0 | front_match | it 4: -0.001 [-0.002, +0.000] | it 12: -0.001 [-0.004, +0.000] | it 32: -0.002 [-0.005, +0.000] | it 48: +0.000 [+0.000, +0.000] |
| strong_seed0 | n_targets | **it 4: -0.024 [-0.043, -0.009]** | it 12: -0.022 [-0.049, +0.002] | **it 32: -0.051 [-0.079, -0.026]** | **it 48: -0.077 [-0.113, -0.046]** |
| strong_seed0 | opt_action | it 4: -0.007 [-0.022, +0.009] | **it 12: -0.040 [-0.062, -0.019]** | it 32: -0.010 [-0.038, +0.018] | it 48: +0.027 [-0.003, +0.057] |
| strong_seed0 | facing | it 4: +0.002 [-0.000, +0.005] | it 12: -0.003 [-0.008, +0.001] | it 32: +0.003 [-0.003, +0.011] | **it 48: -0.009 [-0.017, -0.001]** |
| strong_seed0 | target_closer | it 4: +0.000 [-0.014, +0.014] | it 12: +0.010 [-0.006, +0.027] | it 32: -0.008 [-0.019, +0.003] | it 48: -0.005 [-0.026, +0.012] |
| strong_seed0 | target_type | it 4: +0.025 [-0.006, +0.055] | **it 12: -0.059 [-0.111, -0.011]** | it 32: -0.058 [-0.123, +0.002] | **it 48: -0.079 [-0.140, -0.017]** |
| strong_seed0 | target_color | it 4: +0.045 [-0.016, +0.101] | **it 12: -0.057 [-0.107, -0.005]** | it 32: -0.032 [-0.076, +0.008] | it 48: -0.032 [-0.090, +0.024] |
| strong_seed1 | dist | it 4: +0.009 [-0.010, +0.029] | it 12: +0.014 [-0.011, +0.039] | it 32: -0.008 [-0.044, +0.022] | **it 64: +0.037 [+0.013, +0.066]** |
| strong_seed1 | target_dir | it 4: +0.009 [-0.015, +0.031] | it 12: +0.015 [-0.007, +0.036] | **it 32: -0.048 [-0.073, -0.024]** | it 64: +0.017 [-0.007, +0.041] |
| strong_seed1 | front_match | it 4: +0.001 [+0.000, +0.002] | it 12: +0.000 [+0.000, +0.000] | it 32: +0.000 [+0.000, +0.000] | it 64: +0.000 [+0.000, +0.000] |
| strong_seed1 | n_targets | it 4: -0.004 [-0.027, +0.018] | it 12: -0.003 [-0.027, +0.020] | it 32: +0.001 [-0.022, +0.024] | **it 64: +0.024 [+0.003, +0.049]** |
| strong_seed1 | opt_action | it 4: +0.010 [-0.008, +0.028] | it 12: -0.013 [-0.036, +0.009] | **it 32: -0.040 [-0.067, -0.017]** | **it 64: +0.031 [+0.007, +0.054]** |
| strong_seed1 | facing | it 4: +0.001 [+0.000, +0.003] | **it 12: -0.010 [-0.016, -0.003]** | it 32: -0.001 [-0.008, +0.006] | **it 64: -0.006 [-0.012, -0.000]** |
| strong_seed1 | target_closer | it 4: -0.004 [-0.014, +0.006] | it 12: +0.007 [-0.006, +0.020] | it 32: -0.004 [-0.021, +0.012] | it 64: +0.000 [-0.011, +0.013] |
| strong_seed1 | target_type | it 4: -0.014 [-0.046, +0.017] | it 12: -0.011 [-0.052, +0.026] | it 32: +0.025 [-0.046, +0.094] | it 64: +0.002 [-0.051, +0.054] |
| strong_seed1 | target_color | it 4: +0.004 [-0.028, +0.038] | it 12: +0.029 [-0.001, +0.060] | it 32: +0.011 [-0.034, +0.061] | **it 64: +0.115 [+0.073, +0.163]** |
| strong_seed2 | dist | it 4: +0.000 [-0.027, +0.029] | it 12: -0.018 [-0.055, +0.019] | **it 32: +0.039 [+0.014, +0.065]** | it 48: +0.031 [-0.005, +0.066] |
| strong_seed2 | target_dir | **it 4: -0.052 [-0.072, -0.034]** | **it 12: -0.038 [-0.067, -0.011]** | **it 32: +0.028 [+0.006, +0.049]** | it 48: +0.018 [-0.004, +0.040] |
| strong_seed2 | front_match | it 4: +0.001 [+0.000, +0.002] | it 12: +0.001 [+0.000, +0.003] | it 32: +0.000 [+0.000, +0.000] | it 48: +0.000 [+0.000, +0.000] |
| strong_seed2 | n_targets | **it 4: +0.025 [+0.002, +0.050]** | it 12: +0.003 [-0.023, +0.027] | **it 32: -0.035 [-0.064, -0.009]** | it 48: -0.003 [-0.024, +0.018] |
| strong_seed2 | opt_action | **it 4: -0.022 [-0.042, -0.002]** | **it 12: -0.038 [-0.066, -0.011]** | it 32: +0.017 [-0.010, +0.044] | it 48: +0.023 [-0.006, +0.052] |
| strong_seed2 | facing | it 4: +0.002 [-0.002, +0.006] | it 12: -0.002 [-0.004, +0.000] | it 32: -0.003 [-0.009, +0.003] | it 48: +0.004 [-0.002, +0.010] |
| strong_seed2 | target_closer | it 4: -0.001 [-0.017, +0.015] | **it 12: -0.025 [-0.049, -0.003]** | it 32: +0.010 [-0.008, +0.028] | it 48: +0.018 [-0.003, +0.038] |
| strong_seed2 | target_type | it 4: -0.028 [-0.075, +0.019] | **it 12: -0.056 [-0.110, -0.005]** | it 32: -0.018 [-0.073, +0.041] | it 48: -0.058 [-0.132, +0.015] |
| strong_seed2 | target_color | **it 4: +0.043 [+0.008, +0.076]** | it 12: -0.008 [-0.055, +0.036] | **it 32: +0.097 [+0.023, +0.166]** | it 48: +0.050 [-0.004, +0.096] |


### Trained minus base, last probed checkpoint

| run | concept | distance − base | semantic − base |
|---|---|---|---|
| initial | dist | **it 80: +0.029 [+0.004, +0.058]** | it 80: +0.026 [-0.005, +0.057] |
| initial | target_dir | **it 80: +0.074 [+0.050, +0.097]** | it 80: +0.007 [-0.020, +0.034] |
| initial | front_match | it 80: +0.001 [+0.000, +0.003] | it 80: +0.001 [+0.000, +0.003] |
| initial | n_targets | **it 80: +0.029 [+0.002, +0.062]** | it 80: +0.020 [-0.000, +0.045] |
| initial | opt_action | **it 80: +0.063 [+0.040, +0.086]** | it 80: +0.009 [-0.015, +0.035] |
| initial | facing | **it 80: -0.005 [-0.011, -0.001]** | it 80: -0.003 [-0.008, +0.001] |
| initial | target_closer | it 80: +0.009 [-0.006, +0.024] | it 80: +0.015 [-0.001, +0.028] |
| initial | target_type | it 80: +0.025 [-0.022, +0.077] | it 80: +0.014 [-0.045, +0.065] |
| initial | target_color | **it 80: +0.153 [+0.094, +0.207]** | **it 80: +0.129 [+0.067, +0.193]** |
| seed1 | dist | it 64: +0.005 [-0.037, +0.048] | it 64: -0.016 [-0.045, +0.018] |
| seed1 | target_dir | **it 64: -0.033 [-0.057, -0.010]** | it 64: +0.001 [-0.019, +0.023] |
| seed1 | front_match | it 64: +0.001 [+0.000, +0.003] | it 64: +0.001 [+0.000, +0.003] |
| seed1 | n_targets | **it 64: +0.068 [+0.033, +0.109]** | it 64: +0.019 [-0.005, +0.045] |
| seed1 | opt_action | it 64: +0.014 [-0.018, +0.049] | **it 64: +0.032 [+0.008, +0.055]** |
| seed1 | facing | it 64: +0.002 [-0.001, +0.004] | **it 64: -0.022 [-0.029, -0.014]** |
| seed1 | target_closer | it 64: -0.005 [-0.023, +0.012] | it 64: -0.004 [-0.019, +0.010] |
| seed1 | target_type | it 64: +0.053 [-0.011, +0.119] | it 64: -0.038 [-0.085, +0.009] |
| seed1 | target_color | it 64: +0.015 [-0.042, +0.065] | it 64: +0.032 [-0.008, +0.070] |
| seed2 | dist | it 32: +0.018 [-0.013, +0.057] | it 32: -0.017 [-0.049, +0.019] |
| seed2 | target_dir | it 32: -0.010 [-0.031, +0.013] | it 32: -0.007 [-0.028, +0.015] |
| seed2 | front_match | it 32: +0.001 [+0.000, +0.003] | it 32: +0.001 [+0.000, +0.003] |
| seed2 | n_targets | **it 32: +0.031 [+0.007, +0.064]** | **it 32: +0.020 [+0.001, +0.045]** |
| seed2 | opt_action | it 32: +0.020 [-0.006, +0.044] | it 32: +0.001 [-0.022, +0.022] |
| seed2 | facing | it 32: -0.003 [-0.009, +0.002] | it 32: +0.002 [-0.001, +0.005] |
| seed2 | target_closer | it 32: +0.001 [-0.016, +0.017] | it 32: +0.007 [-0.007, +0.021] |
| seed2 | target_type | it 32: -0.006 [-0.052, +0.035] | it 32: -0.008 [-0.078, +0.051] |
| seed2 | target_color | it 32: -0.001 [-0.044, +0.039] | it 32: +0.040 [-0.008, +0.086] |
| seed3 | dist | **it 48: +0.047 [+0.021, +0.078]** | it 48: -0.006 [-0.031, +0.021] |
| seed3 | target_dir | **it 48: +0.068 [+0.048, +0.089]** | it 48: +0.011 [-0.009, +0.032] |
| seed3 | front_match | it 48: +0.001 [+0.000, +0.003] | it 48: +0.001 [+0.000, +0.003] |
| seed3 | n_targets | it 48: +0.017 [-0.009, +0.050] | **it 48: +0.044 [+0.011, +0.083]** |
| seed3 | opt_action | **it 48: +0.045 [+0.024, +0.064]** | it 48: +0.016 [-0.012, +0.044] |
| seed3 | facing | **it 48: +0.003 [+0.001, +0.006]** | **it 48: -0.005 [-0.010, -0.001]** |
| seed3 | target_closer | it 48: +0.008 [-0.006, +0.022] | it 48: +0.018 [-0.001, +0.037] |
| seed3 | target_type | it 48: +0.039 [-0.012, +0.096] | it 48: -0.033 [-0.097, +0.035] |
| seed3 | target_color | **it 48: +0.140 [+0.097, +0.181]** | it 48: +0.067 [-0.001, +0.127] |
| seed4 | dist | it 80: +0.013 [-0.019, +0.046] | it 80: +0.016 [-0.020, +0.054] |
| seed4 | target_dir | it 80: +0.006 [-0.016, +0.029] | **it 80: +0.053 [+0.028, +0.075]** |
| seed4 | front_match | it 80: +0.001 [+0.000, +0.003] | it 80: +0.001 [+0.000, +0.003] |
| seed4 | n_targets | it 80: +0.009 [-0.013, +0.031] | **it 80: +0.034 [+0.006, +0.064]** |
| seed4 | opt_action | it 80: +0.001 [-0.026, +0.029] | **it 80: +0.048 [+0.025, +0.074]** |
| seed4 | facing | **it 80: -0.026 [-0.040, -0.014]** | **it 80: -0.007 [-0.012, -0.002]** |
| seed4 | target_closer | it 80: +0.010 [-0.005, +0.025] | **it 80: +0.024 [+0.006, +0.042]** |
| seed4 | target_type | it 80: -0.058 [-0.122, +0.008] | it 80: +0.046 [-0.010, +0.104] |
| seed4 | target_color | **it 80: +0.108 [+0.054, +0.160]** | **it 80: +0.170 [+0.100, +0.236]** |
| strong_seed0 | dist | **it 48: +0.031 [+0.003, +0.063]** | **it 48: +0.037 [+0.007, +0.070]** |
| strong_seed0 | target_dir | **it 48: +0.058 [+0.036, +0.080]** | it 48: -0.001 [-0.025, +0.022] |
| strong_seed0 | front_match | it 48: +0.001 [+0.000, +0.003] | it 48: +0.001 [+0.000, +0.003] |
| strong_seed0 | n_targets | it 48: +0.010 [-0.014, +0.037] | **it 48: +0.087 [+0.045, +0.139]** |
| strong_seed0 | opt_action | **it 48: +0.045 [+0.021, +0.067]** | it 48: +0.018 [-0.010, +0.048] |
| strong_seed0 | facing | **it 48: -0.012 [-0.018, -0.006]** | it 48: -0.003 [-0.009, +0.002] |
| strong_seed0 | target_closer | it 48: +0.009 [-0.007, +0.025] | it 48: +0.014 [-0.004, +0.034] |
| strong_seed0 | target_type | it 48: -0.047 [-0.117, +0.008] | it 48: +0.031 [-0.025, +0.092] |
| strong_seed0 | target_color | **it 48: +0.065 [+0.018, +0.107]** | **it 48: +0.098 [+0.039, +0.154]** |
| strong_seed1 | dist | **it 64: +0.037 [+0.011, +0.065]** | it 64: -0.000 [-0.031, +0.033] |
| strong_seed1 | target_dir | **it 64: +0.030 [+0.011, +0.047]** | it 64: +0.013 [-0.009, +0.036] |
| strong_seed1 | front_match | it 64: +0.001 [+0.000, +0.003] | it 64: +0.001 [+0.000, +0.003] |
| strong_seed1 | n_targets | **it 64: +0.037 [+0.009, +0.070]** | it 64: +0.013 [-0.006, +0.034] |
| strong_seed1 | opt_action | **it 64: +0.029 [+0.009, +0.049]** | it 64: -0.002 [-0.026, +0.023] |
| strong_seed1 | facing | **it 64: -0.006 [-0.011, -0.001]** | it 64: -0.000 [-0.004, +0.003] |
| strong_seed1 | target_closer | it 64: +0.011 [-0.006, +0.026] | it 64: +0.010 [-0.008, +0.026] |
| strong_seed1 | target_type | it 64: -0.014 [-0.064, +0.035] | it 64: -0.016 [-0.083, +0.047] |
| strong_seed1 | target_color | **it 64: +0.120 [+0.074, +0.166]** | it 64: +0.004 [-0.049, +0.055] |
| strong_seed2 | dist | it 48: +0.019 [-0.019, +0.062] | it 48: -0.012 [-0.045, +0.025] |
| strong_seed2 | target_dir | it 48: +0.015 [-0.006, +0.035] | it 48: -0.003 [-0.026, +0.020] |
| strong_seed2 | front_match | it 48: +0.001 [+0.000, +0.003] | it 48: +0.001 [+0.000, +0.003] |
| strong_seed2 | n_targets | it 48: +0.018 [-0.016, +0.051] | it 48: +0.020 [-0.003, +0.047] |
| strong_seed2 | opt_action | **it 48: +0.044 [+0.016, +0.072]** | it 48: +0.021 [-0.005, +0.044] |
| strong_seed2 | facing | it 48: +0.000 [-0.004, +0.004] | it 48: -0.004 [-0.010, +0.002] |
| strong_seed2 | target_closer | it 48: +0.013 [-0.005, +0.030] | it 48: -0.005 [-0.025, +0.015] |
| strong_seed2 | target_type | it 48: -0.037 [-0.119, +0.032] | it 48: +0.021 [-0.042, +0.086] |
| strong_seed2 | target_color | it 48: +0.020 [-0.041, +0.075] | it 48: -0.030 [-0.065, +0.007] |


### Base model: every concept at every layer

| layer | dist | target_dir | front_match | n_targets | opt_action | facing | target_closer | target_type | target_color |
|---|---|---|---|---|---|---|---|---|---|
| 0 | -0.010 | 0.371 | 0.609 | 0.613 | 0.260 | 0.263 | 0.624 | 0.382 | 0.202 |
| 1 | 0.148 | 0.540 | 0.807 | 0.845 | 0.548 | 1.000 | 0.624 | 0.459 | 0.280 |
| 2 | 0.169 | 0.560 | 0.829 | 0.831 | 0.569 | 1.000 | 0.635 | 0.570 | 0.161 |
| 3 | 0.243 | 0.585 | 0.935 | 0.855 | 0.648 | 1.000 | 0.737 | 0.507 | 0.179 |
| 4 | 0.221 | 0.582 | 0.941 | 0.857 | 0.612 | 1.000 | 0.720 | 0.478 | 0.196 |
| 5 | 0.272 | 0.589 | 0.980 | 0.851 | 0.676 | 1.000 | 0.750 | 0.464 | 0.315 |
| 6 | 0.317 | 0.578 | 0.986 | 0.839 | 0.691 | 1.000 | 0.793 | 0.459 | 0.256 |
| 7 | 0.325 | 0.613 | 0.996 | 0.845 | 0.714 | 1.000 | 0.785 | 0.585 | 0.280 |
| 8 | 0.376 | 0.580 | 1.000 | 0.841 | 0.707 | 1.000 | 0.811 | 0.551 | 0.327 |
| 9 | 0.372 | 0.570 | 0.998 | 0.839 | 0.699 | 1.000 | 0.811 | 0.541 | 0.351 |
| 10 | 0.369 | 0.572 | 1.000 | 0.841 | 0.704 | 1.000 | 0.793 | 0.570 | 0.286 |
| 11 | 0.381 | 0.591 | 0.996 | 0.841 | 0.702 | 1.000 | 0.798 | 0.599 | 0.280 |
| 12 | 0.414 | 0.591 | 1.000 | 0.839 | 0.714 | 1.000 | 0.802 | 0.643 | 0.327 |
| 13 | 0.411 | 0.589 | 1.000 | 0.841 | 0.666 | 1.000 | 0.802 | 0.604 | 0.286 |
| 14 | 0.450 | 0.564 | 1.000 | 0.841 | 0.724 | 1.000 | 0.807 | 0.580 | 0.256 |
| 15 | 0.521 | 0.640 | 1.000 | 0.839 | 0.768 | 1.000 | 0.835 | 0.565 | 0.185 |
| 16 | 0.567 | 0.650 | 1.000 | 0.845 | 0.745 | 1.000 | 0.848 | 0.686 | 0.286 |
| 17 | 0.620 | 0.692 | 1.000 | 0.843 | 0.786 | 1.000 | 0.861 | 0.647 | 0.226 |
| 18 | 0.639 | 0.713 | 1.000 | 0.868 | 0.804 | 1.000 | 0.867 | 0.671 | 0.226 |
| 19 | 0.675 | 0.743 | 1.000 | 0.872 | 0.824 | 1.000 | 0.896 | 0.700 | 0.208 |
| 20 | 0.709 | 0.782 | 1.000 | 0.872 | 0.827 | 0.998 | 0.922 | 0.754 | 0.196 |
| 21 | 0.709 | 0.796 | 1.000 | 0.841 | 0.834 | 0.998 | 0.913 | 0.758 | 0.173 |
| 22 | 0.715 | 0.819 | 0.998 | 0.853 | 0.860 | 0.996 | 0.926 | 0.725 | 0.173 |
| 23 | 0.710 | 0.804 | 0.998 | 0.833 | 0.844 | 0.998 | 0.928 | 0.696 | 0.167 |
| 24 | 0.708 | 0.802 | 1.000 | 0.833 | 0.849 | 0.996 | 0.917 | 0.676 | 0.149 |
| 25 | 0.708 | 0.796 | 0.998 | 0.837 | 0.847 | 0.990 | 0.913 | 0.696 | 0.304 |
| 26 | 0.707 | 0.772 | 0.998 | 0.831 | 0.842 | 0.998 | 0.911 | 0.686 | 0.292 |
| 27 | 0.708 | 0.776 | 0.998 | 0.829 | 0.844 | 0.994 | 0.911 | 0.662 | 0.327 |
| 28 | 0.708 | 0.788 | 0.998 | 0.794 | 0.839 | 0.994 | 0.902 | 0.647 | 0.286 |


<a id="d4"></a>

## D4. CKA by layer (full view)

*Source: `results/probing/<run>/results.json`, `results/probing/seed_compare.json`*

Linear CKA on the 2,445 probe states, iteration 32. Layer 0 is undefined: every prompt ends in the same token.

B–D: base vs distance. B–S: base vs semantic. D–S: distance vs semantic of the same seed.

| layer | initial B–D | initial B–S | initial D–S | seed1 B–D | seed1 B–S | seed1 D–S | seed2 B–D | seed2 B–S | seed2 D–S | seed3 B–D | seed3 B–S | seed3 D–S | seed4 B–D | seed4 B–S | seed4 D–S | strong_seed0 B–D | strong_seed0 B–S | strong_seed0 D–S | strong_seed1 B–D | strong_seed1 B–S | strong_seed1 D–S | strong_seed2 B–D | strong_seed2 B–S | strong_seed2 D–S |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 2 | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 3 | 0.99 | 0.99 | 0.99 | 0.99 | 1.00 | 0.99 | 0.99 | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 4 | 0.99 | 0.99 | 0.99 | 0.99 | 1.00 | 0.99 | 0.99 | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.99 | 0.99 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 5 | 0.98 | 1.00 | 0.99 | 0.99 | 1.00 | 0.99 | 0.98 | 1.00 | 0.98 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.99 | 0.98 | 0.99 | 0.99 | 0.99 | 1.00 | 0.99 | 1.00 | 0.99 | 0.99 |
| 6 | 0.98 | 0.99 | 0.98 | 0.99 | 0.99 | 0.99 | 0.98 | 0.99 | 0.98 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.98 |
| 7 | 0.99 | 1.00 | 0.98 | 0.99 | 1.00 | 0.99 | 0.99 | 1.00 | 0.99 | 1.00 | 1.00 | 0.99 | 1.00 | 1.00 | 0.99 | 0.99 | 0.99 | 0.99 | 1.00 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 |
| 8 | 0.99 | 1.00 | 0.98 | 0.99 | 1.00 | 0.99 | 0.99 | 1.00 | 0.99 | 1.00 | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 0.99 | 0.99 | 0.99 | 1.00 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 |
| 9 | 0.99 | 0.99 | 0.98 | 0.99 | 1.00 | 0.99 | 0.99 | 1.00 | 0.99 | 0.99 | 1.00 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 1.00 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 |
| 10 | 0.98 | 0.99 | 0.98 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.98 |
| 11 | 0.98 | 0.99 | 0.97 | 0.99 | 0.99 | 0.98 | 0.98 | 0.99 | 0.98 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.98 | 0.99 | 0.98 | 0.98 | 0.98 | 0.99 | 0.98 |
| 12 | 0.98 | 0.98 | 0.96 | 0.98 | 0.99 | 0.98 | 0.98 | 0.99 | 0.98 | 0.98 | 0.99 | 0.98 | 0.99 | 0.98 | 0.98 | 0.98 | 0.98 | 0.97 | 0.99 | 0.98 | 0.97 | 0.98 | 0.98 | 0.98 |
| 13 | 0.98 | 0.97 | 0.97 | 0.98 | 0.99 | 0.97 | 0.96 | 0.99 | 0.96 | 0.98 | 0.99 | 0.98 | 0.99 | 0.98 | 0.98 | 0.99 | 0.98 | 0.97 | 0.99 | 0.98 | 0.97 | 0.98 | 0.99 | 0.98 |
| 14 | 0.94 | 0.93 | 0.90 | 0.94 | 0.97 | 0.94 | 0.93 | 0.97 | 0.93 | 0.95 | 0.97 | 0.95 | 0.98 | 0.97 | 0.97 | 0.97 | 0.96 | 0.95 | 0.97 | 0.96 | 0.96 | 0.97 | 0.97 | 0.97 |
| 15 | 0.89 | 0.86 | 0.83 | 0.90 | 0.95 | 0.89 | 0.87 | 0.96 | 0.87 | 0.90 | 0.95 | 0.92 | 0.96 | 0.94 | 0.96 | 0.94 | 0.92 | 0.91 | 0.94 | 0.94 | 0.94 | 0.95 | 0.95 | 0.95 |
| 16 | 0.83 | 0.79 | 0.76 | 0.84 | 0.92 | 0.84 | 0.85 | 0.93 | 0.84 | 0.81 | 0.92 | 0.85 | 0.94 | 0.92 | 0.95 | 0.90 | 0.89 | 0.87 | 0.92 | 0.93 | 0.91 | 0.92 | 0.93 | 0.92 |
| 17 | 0.69 | 0.69 | 0.67 | 0.74 | 0.84 | 0.71 | 0.75 | 0.84 | 0.77 | 0.63 | 0.75 | 0.82 | 0.87 | 0.70 | 0.81 | 0.76 | 0.82 | 0.79 | 0.84 | 0.85 | 0.83 | 0.87 | 0.87 | 0.88 |
| 18 | 0.70 | 0.67 | 0.77 | 0.72 | 0.81 | 0.72 | 0.73 | 0.75 | 0.79 | 0.73 | 0.72 | 0.87 | 0.78 | 0.69 | 0.86 | 0.76 | 0.77 | 0.84 | 0.83 | 0.79 | 0.82 | 0.82 | 0.72 | 0.80 |
| 19 | 0.77 | 0.74 | 0.93 | 0.83 | 0.78 | 0.70 | 0.51 | 0.52 | 0.95 | 0.85 | 0.71 | 0.76 | 0.75 | 0.81 | 0.80 | 0.72 | 0.68 | 0.73 | 0.80 | 0.77 | 0.88 | 0.59 | 0.75 | 0.81 |
| 20 | 0.77 | 0.71 | 0.86 | 0.79 | 0.74 | 0.65 | 0.56 | 0.60 | 0.95 | 0.81 | 0.73 | 0.83 | 0.75 | 0.79 | 0.88 | 0.65 | 0.71 | 0.69 | 0.78 | 0.75 | 0.88 | 0.62 | 0.70 | 0.85 |
| 21 | 0.75 | 0.70 | 0.83 | 0.75 | 0.72 | 0.63 | 0.55 | 0.63 | 0.95 | 0.83 | 0.70 | 0.82 | 0.74 | 0.78 | 0.87 | 0.64 | 0.74 | 0.69 | 0.78 | 0.74 | 0.88 | 0.62 | 0.70 | 0.89 |
| 22 | 0.74 | 0.71 | 0.82 | 0.75 | 0.68 | 0.62 | 0.54 | 0.66 | 0.92 | 0.82 | 0.71 | 0.82 | 0.74 | 0.77 | 0.87 | 0.64 | 0.74 | 0.72 | 0.78 | 0.71 | 0.85 | 0.65 | 0.68 | 0.90 |
| 23 | 0.71 | 0.70 | 0.79 | 0.73 | 0.66 | 0.60 | 0.56 | 0.66 | 0.92 | 0.80 | 0.69 | 0.80 | 0.73 | 0.75 | 0.87 | 0.62 | 0.74 | 0.69 | 0.77 | 0.71 | 0.85 | 0.67 | 0.68 | 0.91 |
| 24 | 0.67 | 0.70 | 0.75 | 0.70 | 0.66 | 0.59 | 0.56 | 0.65 | 0.91 | 0.78 | 0.68 | 0.78 | 0.73 | 0.74 | 0.86 | 0.61 | 0.73 | 0.69 | 0.76 | 0.71 | 0.85 | 0.66 | 0.67 | 0.91 |
| 25 | 0.68 | 0.68 | 0.77 | 0.69 | 0.64 | 0.58 | 0.54 | 0.63 | 0.91 | 0.76 | 0.67 | 0.78 | 0.71 | 0.73 | 0.86 | 0.60 | 0.73 | 0.69 | 0.75 | 0.69 | 0.85 | 0.66 | 0.66 | 0.91 |
| 26 | 0.65 | 0.67 | 0.76 | 0.65 | 0.62 | 0.55 | 0.52 | 0.61 | 0.91 | 0.74 | 0.65 | 0.77 | 0.68 | 0.71 | 0.83 | 0.58 | 0.70 | 0.68 | 0.72 | 0.67 | 0.83 | 0.64 | 0.64 | 0.91 |
| 27 | 0.59 | 0.63 | 0.73 | 0.61 | 0.58 | 0.53 | 0.49 | 0.58 | 0.91 | 0.70 | 0.59 | 0.74 | 0.62 | 0.67 | 0.80 | 0.54 | 0.67 | 0.65 | 0.68 | 0.63 | 0.82 | 0.61 | 0.60 | 0.91 |
| 28 | 0.59 | 0.56 | 0.67 | 0.60 | 0.50 | 0.40 | 0.45 | 0.51 | 0.88 | 0.70 | 0.59 | 0.74 | 0.63 | 0.65 | 0.82 | 0.51 | 0.66 | 0.65 | 0.66 | 0.58 | 0.75 | 0.58 | 0.58 | 0.87 |


### Seed 0 vs seed 1, last checkpoints, mean over layers 18–28

| pair | kind | CKA |
|---|---|---|
| distance_s0 vs semantic_s0 | different reward, same seed | 0.797 |
| distance_s0 vs distance_s1 | same reward, different seed | 0.567 |
| distance_s0 vs semantic_s1 | different reward and seed | 0.872 |
| semantic_s0 vs distance_s1 | different reward and seed | 0.755 |
| semantic_s0 vs semantic_s1 | same reward, different seed | 0.809 |
| distance_s1 vs semantic_s1 | different reward, same seed | 0.580 |


<a id="d5"></a>

## D5. The RL update: size, shared directions, reward test (full view)


### main, 10 runs, iteration 32

*Source: `results/probing/final_subspace_main/results.json`*

*constant part* = share of the update that is the same for every state. *overlap* = mean overlap of two runs' top-16 update directions (chance 0.0045), within and between rewards, with the run-level permutation p. *explained by other runs* = variance of a held-out run's update captured by a 16-dimensional subspace learned from the other runs; *own* = by its own top 16.

| layer | update size | constant part | overlap same reward | overlap other reward | p | explained by other runs | own | random |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.412 | 0.902 | 0.832 | 0.835 | 0.762 | 0.509 | 0.523 | 0.004 |
| 2 | 0.704 | 0.932 | 0.805 | 0.810 | 0.833 | 0.539 | 0.574 | 0.005 |
| 3 | 1.017 | 0.953 | 0.733 | 0.734 | 0.452 | 0.504 | 0.558 | 0.004 |
| 4 | 1.303 | 0.962 | 0.690 | 0.684 | 0.222 | 0.442 | 0.507 | 0.004 |
| 5 | 1.455 | 0.964 | 0.665 | 0.663 | 0.349 | 0.454 | 0.555 | 0.004 |
| 6 | 1.832 | 0.969 | 0.585 | 0.582 | 0.325 | 0.459 | 0.591 | 0.005 |
| 7 | 1.996 | 0.971 | 0.546 | 0.546 | 0.476 | 0.401 | 0.569 | 0.004 |
| 8 | 2.042 | 0.971 | 0.437 | 0.438 | 0.484 | 0.339 | 0.572 | 0.004 |
| 9 | 2.145 | 0.969 | 0.409 | 0.407 | 0.405 | 0.329 | 0.605 | 0.004 |
| 10 | 2.594 | 0.974 | 0.408 | 0.400 | 0.286 | 0.323 | 0.601 | 0.004 |
| 11 | 2.811 | 0.971 | 0.430 | 0.427 | 0.389 | 0.350 | 0.600 | 0.004 |
| 12 | 2.893 | 0.968 | 0.426 | 0.424 | 0.452 | 0.353 | 0.594 | 0.005 |
| 13 | 2.847 | 0.962 | 0.449 | 0.446 | 0.413 | 0.387 | 0.606 | 0.004 |
| 14 | 3.211 | 0.955 | 0.464 | 0.467 | 0.579 | 0.427 | 0.615 | 0.004 |
| 15 | 3.276 | 0.949 | 0.456 | 0.465 | 0.810 | 0.417 | 0.593 | 0.005 |
| 16 | 3.184 | 0.936 | 0.489 | 0.496 | 0.714 | 0.444 | 0.593 | 0.004 |
| 17 | 3.170 | 0.914 | 0.449 | 0.464 | 0.881 | 0.450 | 0.592 | 0.005 |
| 18 | 2.804 | 0.882 | 0.475 | 0.486 | 0.746 | 0.424 | 0.567 | 0.005 |
| 19 | 1.893 | 0.627 | 0.499 | 0.515 | 0.833 | 0.561 | 0.708 | 0.005 |
| 20 | 1.775 | 0.563 | 0.505 | 0.523 | 0.794 | 0.532 | 0.710 | 0.004 |
| 21 | 1.613 | 0.543 | 0.603 | 0.617 | 0.778 | 0.535 | 0.694 | 0.005 |
| 22 | 1.672 | 0.564 | 0.577 | 0.590 | 0.627 | 0.523 | 0.682 | 0.005 |
| 23 | 1.797 | 0.587 | 0.591 | 0.599 | 0.556 | 0.532 | 0.702 | 0.004 |
| 24 | 1.858 | 0.597 | 0.598 | 0.606 | 0.571 | 0.553 | 0.721 | 0.004 |
| 25 | 1.875 | 0.591 | 0.607 | 0.612 | 0.524 | 0.563 | 0.738 | 0.004 |
| 26 | 1.966 | 0.608 | 0.607 | 0.607 | 0.444 | 0.569 | 0.746 | 0.004 |
| 27 | 2.068 | 0.629 | 0.605 | 0.602 | 0.357 | 0.592 | 0.766 | 0.005 |
| 28 | 2.363 | 0.683 | 0.647 | 0.635 | 0.230 | 0.612 | 0.784 | 0.005 |


### 4x shaping, 6 runs, iteration 32

*Source: `results/probing/final_subspace_strong/results.json`*

*constant part* = share of the update that is the same for every state. *overlap* = mean overlap of two runs' top-16 update directions (chance 0.0045), within and between rewards, with the run-level permutation p. *explained by other runs* = variance of a held-out run's update captured by a 16-dimensional subspace learned from the other runs; *own* = by its own top 16.

| layer | update size | constant part | overlap same reward | overlap other reward | p | explained by other runs | own | random |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.339 | 0.877 | 0.849 | 0.850 | 0.500 | 0.515 | 0.530 | 0.004 |
| 2 | 0.613 | 0.920 | 0.831 | 0.832 | 0.600 | 0.547 | 0.575 | 0.005 |
| 3 | 1.015 | 0.959 | 0.738 | 0.749 | 0.900 | 0.505 | 0.551 | 0.005 |
| 4 | 1.308 | 0.966 | 0.699 | 0.719 | 1.000 | 0.439 | 0.500 | 0.004 |
| 5 | 1.505 | 0.967 | 0.673 | 0.679 | 0.700 | 0.463 | 0.566 | 0.004 |
| 6 | 2.082 | 0.976 | 0.578 | 0.590 | 0.700 | 0.483 | 0.623 | 0.005 |
| 7 | 2.150 | 0.977 | 0.534 | 0.549 | 0.900 | 0.420 | 0.608 | 0.005 |
| 8 | 2.182 | 0.975 | 0.426 | 0.444 | 1.000 | 0.355 | 0.606 | 0.004 |
| 9 | 2.365 | 0.975 | 0.397 | 0.409 | 0.600 | 0.326 | 0.632 | 0.004 |
| 10 | 2.842 | 0.978 | 0.399 | 0.403 | 0.500 | 0.320 | 0.618 | 0.005 |
| 11 | 3.373 | 0.980 | 0.407 | 0.420 | 0.800 | 0.340 | 0.616 | 0.004 |
| 12 | 3.514 | 0.978 | 0.398 | 0.416 | 0.800 | 0.337 | 0.608 | 0.005 |
| 13 | 3.427 | 0.973 | 0.419 | 0.438 | 0.700 | 0.363 | 0.615 | 0.004 |
| 14 | 3.523 | 0.966 | 0.466 | 0.477 | 0.700 | 0.404 | 0.613 | 0.004 |
| 15 | 3.658 | 0.963 | 0.465 | 0.477 | 0.700 | 0.392 | 0.587 | 0.004 |
| 16 | 3.549 | 0.955 | 0.500 | 0.508 | 0.700 | 0.414 | 0.577 | 0.004 |
| 17 | 3.647 | 0.938 | 0.501 | 0.497 | 0.500 | 0.434 | 0.575 | 0.005 |
| 18 | 3.172 | 0.916 | 0.516 | 0.520 | 0.500 | 0.408 | 0.537 | 0.004 |
| 19 | 1.971 | 0.732 | 0.575 | 0.594 | 0.800 | 0.549 | 0.662 | 0.005 |
| 20 | 1.904 | 0.680 | 0.577 | 0.615 | 0.900 | 0.551 | 0.684 | 0.004 |
| 21 | 1.800 | 0.687 | 0.686 | 0.713 | 0.900 | 0.564 | 0.666 | 0.005 |
| 22 | 2.052 | 0.748 | 0.686 | 0.717 | 0.900 | 0.572 | 0.660 | 0.005 |
| 23 | 2.272 | 0.790 | 0.709 | 0.739 | 1.000 | 0.598 | 0.682 | 0.004 |
| 24 | 2.340 | 0.801 | 0.713 | 0.749 | 1.000 | 0.618 | 0.700 | 0.005 |
| 25 | 2.321 | 0.792 | 0.725 | 0.758 | 1.000 | 0.637 | 0.717 | 0.004 |
| 26 | 2.421 | 0.805 | 0.734 | 0.766 | 1.000 | 0.651 | 0.728 | 0.004 |
| 27 | 2.529 | 0.819 | 0.743 | 0.771 | 1.000 | 0.679 | 0.750 | 0.004 |
| 28 | 2.941 | 0.847 | 0.735 | 0.766 | 1.000 | 0.684 | 0.771 | 0.005 |


<a id="d6"></a>

## D6. Held-out-seed classifiers (full view)

A linear classifier learns from some seeds and is tested on the one left out. Chance is 0.5. The `3seeds` rows are earlier runs of the same test with 3 seeds per reward; the 5-seed rows replace them.

*Source: `results/probing/{final_reward_sig_*,final_stage_ctrl_main,reward_signature_3seeds_*,stage_control_3seeds}/results.json`*

| test | layer | accuracy | runs right | mean of shuffled labels | p |
|---|---|---|---|---|---|
| reward, main, 5 seeds | 13 | 0.389 | 4/10 | 0.507 | 0.871 |
| reward, main, 5 seeds | 19 | 0.321 | 3/10 | 0.512 | 0.871 |
| reward, main, 5 seeds | 24 | 0.386 | 4/10 | 0.508 | 0.742 |
| reward, main, 5 seeds | 28 | 0.380 | 4/10 | 0.508 | 0.677 |
| training stage (4 vs 32), main, 5 seeds | 13 | 0.822 | 16/20 | 0.479 | 0.032 |
| training stage (4 vs 32), main, 5 seeds | 19 | 0.863 | 18/20 | 0.476 | 0.032 |
| training stage (4 vs 32), main, 5 seeds | 24 | 0.862 | 18/20 | 0.476 | 0.032 |
| training stage (4 vs 32), main, 5 seeds | 28 | 0.858 | 18/20 | 0.476 | 0.032 |
| reward, 4x shaping, 3 seeds | 13 | 0.817 | 5/6 | 0.394 | 0.143 |
| reward, 4x shaping, 3 seeds | 19 | 0.501 | 3/6 | 0.500 | 0.429 |
| reward, 4x shaping, 3 seeds | 24 | 0.454 | 3/6 | 0.515 | 0.714 |
| reward, 4x shaping, 3 seeds | 28 | 0.284 | 2/6 | 0.572 | 0.714 |
| reward, 3 seeds, iteration 32 (earlier) | 13 | 0.348 | 2/6 | 0.551 | 1.000 |
| reward, 3 seeds, iteration 32 (earlier) | 19 | 0.712 | 4/6 | 0.429 | 0.143 |
| reward, 3 seeds, iteration 32 (earlier) | 24 | 0.391 | 2/6 | 0.536 | 1.000 |
| reward, 3 seeds, iteration 32 (earlier) | 28 | 0.403 | 3/6 | 0.532 | 1.000 |
| reward, 3 seeds, last iteration (earlier) | 13 | 0.667 | 4/6 | 0.444 | 0.143 |
| reward, 3 seeds, last iteration (earlier) | 19 | 0.500 | 3/6 | 0.500 | 0.714 |
| reward, 3 seeds, last iteration (earlier) | 24 | 0.512 | 3/6 | 0.496 | 0.429 |
| reward, 3 seeds, last iteration (earlier) | 28 | 0.672 | 5/6 | 0.443 | 0.143 |
| training stage, 3 seeds (earlier) | 13 | 0.647 | 8/12 | 0.451 | 0.143 |
| training stage, 3 seeds (earlier) | 19 | 0.793 | 10/12 | 0.402 | 0.143 |
| training stage, 3 seeds (earlier) | 24 | 0.848 | 11/12 | 0.384 | 0.143 |
| training stage, 3 seeds (earlier) | 28 | 0.743 | 9/12 | 0.419 | 0.143 |


<a id="d7"></a>

## D7. Reward vs seed vs sampling: the factorial report, and the edit-sensitivity tables

*Source: `results/report/REPORT.md`*

> **Read this first:** the *noise floor* section includes `semantic_seed2_rep`, a run that collapsed to 0% success, so its similarity numbers are not a valid noise floor. In the second sensitivity table, `branch_f0_semantic_r1_40` shows action change 0.00 and accuracy 0.00 because its first answer is almost always malformed; those action numbers are an artifact.

#### Representation analysis report

*Auto-generated 2026-11-24 10:30 by `python -m analysis.report`. Question: do the two dense rewards (distance vs semantic), or dense vs sparse reward, leave a consistent mark on the model's latent representation, beyond run-to-run (seed / sampling) variation?*

##### Summary

- **Noise floor (identical configs rerun)** — identical-config reruns CKA 0.839 vs different seeds 0.752
- **Main runs: 5 seeds per reward** — reward: no consistent signature (reliability -0.18, p=0.68)
- **Strong contrast: 4x shaping, 3 seeds per reward** — reward: no consistent signature (reliability -0.04, p=0.43)
- **Branching design: shared warm-up, then reward x sampling** — reward: no consistent signature (reliability -0.28, p=0.87); density: no consistent signature (reliability -0.08, p=0.47)
- **Held-out-seed reward classifier (main, layer 24)**: reward accuracy 0.39 (chance 0.5, p=0.74) vs training-stage control 0.86 (p=0.032)

##### Noise floor (identical configs rerun)

Runs (6, iteration 32): `distance_s2`, `semantic_s2`, `distance_s2_rep`, `semantic_s2_rep`, `distance_s3`, `semantic_s3`


Pair similarity by which factors differ (layer 24; mean ± sd):

| pairs differing in | n | CKA | RSA | update overlap |
|---|---|---|---|---|
| replicate+reward | 2 | 0.862 ± 0.038 | 0.852 ± 0.021 | 0.732 ± 0.097 |
| replicate | 2 | 0.839 ± 0.069 | 0.841 ± 0.054 | 0.755 ± 0.100 |
| reward | 3 | 0.808 ± 0.078 | 0.765 ± 0.105 | 0.655 ± 0.123 |
| family+reward | 2 | 0.773 ± 0.021 | 0.685 ± 0.073 | 0.536 ± 0.063 |
| family | 2 | 0.752 ± 0.090 | 0.699 ± 0.100 | 0.553 ± 0.075 |
| family+replicate | 2 | 0.677 ± 0.014 | 0.629 ± 0.021 | 0.580 ± 0.096 |
| family+replicate+reward | 2 | 0.669 ± 0.110 | 0.657 ± 0.093 | 0.554 ± 0.059 |


##### Main runs: 5 seeds per reward

Runs (10, iteration 32): `distance_s0`, `semantic_s0`, `distance_s1`, `semantic_s1`, `distance_s2`, `semantic_s2`, `distance_s3`, `semantic_s3`, `distance_s4`, `semantic_s4`

- **reward** (layer 24): no consistent signature (reliability -0.18, p=0.68)
- **positive control: training stage** (layer 24): reliability 0.32, p=0.161

Pair similarity by which factors differ (layer 24; mean ± sd):

| pairs differing in | n | CKA | RSA | update overlap |
|---|---|---|---|---|
| reward | 5 | 0.778 ± 0.112 | 0.677 ± 0.152 | 0.627 ± 0.101 |
| family+reward | 20 | 0.773 ± 0.063 | 0.693 ± 0.083 | 0.601 ± 0.075 |
| family | 20 | 0.752 ± 0.083 | 0.659 ± 0.101 | 0.598 ± 0.081 |

Same-level vs different-level similarity (permutation within families):

| factor | measure | same level | different level | p |
|---|---|---|---|---|
| reward | CKA | 0.752 | 0.773 | 0.88 |
| reward | RSA (state-geometry) | 0.659 | 0.693 | 0.88 |
| reward | update-subspace overlap | 0.598 | 0.601 | 0.50 |

Probe-score differences (layers 20/24/28; 9 tests): none significant at p≤0.05.


##### Strong contrast: 4x shaping, 3 seeds per reward

Runs (6, iteration 32): `distance_s0`, `semantic_s0`, `distance_s1`, `semantic_s1`, `distance_s2`, `semantic_s2`

- **reward** (layer 24): no consistent signature (reliability -0.04, p=0.43)
- **positive control: training stage** (layer 24): reliability 0.89, p=0.143

Pair similarity by which factors differ (layer 24; mean ± sd):

| pairs differing in | n | CKA | RSA | update overlap |
|---|---|---|---|---|
| family+reward | 6 | 0.852 ± 0.060 | 0.802 ± 0.049 | 0.770 ± 0.092 |
| family | 6 | 0.819 ± 0.064 | 0.740 ± 0.061 | 0.713 ± 0.057 |
| reward | 3 | 0.817 ± 0.094 | 0.744 ± 0.119 | 0.706 ± 0.050 |

Same-level vs different-level similarity (permutation within families):

| factor | measure | same level | different level | p |
|---|---|---|---|---|
| reward | CKA | 0.819 | 0.852 | 0.75 |
| reward | RSA (state-geometry) | 0.740 | 0.802 | 1.00 |
| reward | update-subspace overlap | 0.713 | 0.770 | 1.00 |

Probe-score differences (layers 20/24/28; 9 tests): none significant at p≤0.05.


##### Branching design: shared warm-up, then reward x sampling

Runs (12, iteration 40): `branch_f0_distance_r0`, `branch_f0_distance_r1`, `branch_f0_semantic_r0`, `branch_f0_semantic_r1`, `branch_f0_sparse_r0`, `branch_f0_sparse_r1`, `branch_f1_distance_r0`, `branch_f1_distance_r1`, `branch_f1_semantic_r0`, `branch_f1_semantic_r1`, `branch_f1_sparse_r0`, `branch_f1_sparse_r1`

- **reward** (layer 24): no consistent signature (reliability -0.28, p=0.87)
- **density** (layer 24): no consistent signature (reliability -0.08, p=0.47)
- **positive control: training stage** (layer 24): reliability 0.66, p=0.067

Pair similarity by which factors differ (layer 24; mean ± sd):

| pairs differing in | n | CKA | RSA | update overlap |
|---|---|---|---|---|
| sampling | 6 | 0.905 ± 0.032 | 0.855 ± 0.034 | 0.641 ± 0.112 |
| density+reward | 8 | 0.903 ± 0.030 | 0.849 ± 0.017 | 0.666 ± 0.098 |
| family | 6 | 0.900 ± 0.036 | 0.842 ± 0.036 | 0.598 ± 0.064 |
| reward+sampling | 4 | 0.899 ± 0.024 | 0.855 ± 0.027 | 0.691 ± 0.118 |
| family+sampling | 6 | 0.897 ± 0.028 | 0.842 ± 0.045 | 0.578 ± 0.072 |
| density+reward+sampling | 8 | 0.895 ± 0.034 | 0.836 ± 0.035 | 0.644 ± 0.077 |
| density+family+reward+sampling | 8 | 0.893 ± 0.032 | 0.826 ± 0.035 | 0.607 ± 0.065 |
| family+reward+sampling | 4 | 0.892 ± 0.039 | 0.849 ± 0.031 | 0.592 ± 0.030 |
| reward | 4 | 0.890 ± 0.033 | 0.845 ± 0.041 | 0.675 ± 0.122 |
| density+family+reward | 8 | 0.886 ± 0.032 | 0.816 ± 0.033 | 0.571 ± 0.079 |
| family+reward | 4 | 0.875 ± 0.029 | 0.821 ± 0.029 | 0.580 ± 0.057 |

Same-level vs different-level similarity (permutation within families):

| factor | measure | same level | different level | p |
|---|---|---|---|---|
| reward | CKA | 0.894 | 0.895 | 0.67 |
| reward | RSA (state-geometry) | 0.847 | 0.850 | 0.78 |
| reward | update-subspace overlap | 0.668 | 0.683 | 0.89 |
| density | CKA | 0.899 | 0.899 | 0.38 |
| density | RSA (state-geometry) | 0.852 | 0.842 | 0.19 |
| density | update-subspace overlap | 0.665 | 0.655 | 0.38 |

Probe-score differences (layers 20/24/28; 18 tests): none significant at p≤0.05.


##### Behaviour

Greedy eval success on 50 held-out rooms at selected iterations:

| run | it 8 | it 24 | it 32 | it 40 | last |
|---|---|---|---|---|---|
| distance_seed2_rep | 0.00 | 0.00 | 0.74 | – | 0.86 |
| semantic_seed2_rep | 0.00 | 0.00 | 0.00 | – | 0.00 |
| warm_f0 | 0.54 | – | – | – | 0.54 |
| warm_f1 | 0.72 | – | – | – | 0.72 |
| branch_f0_distance_r0 | 0.52 | 0.68 | 0.80 | 0.76 | 0.76 |
| branch_f0_distance_r1 | 0.54 | 0.66 | 0.84 | 0.84 | 0.84 |
| branch_f0_semantic_r0 | 0.54 | 0.80 | 0.82 | 0.82 | 0.82 |
| branch_f0_semantic_r1 | 0.52 | 0.70 | 0.82 | 0.86 | 0.86 |
| branch_f0_sparse_r0 | 0.54 | 0.72 | 0.88 | 0.92 | 0.92 |
| branch_f0_sparse_r1 | 0.52 | 0.82 | 0.82 | 0.86 | 0.86 |
| branch_f1_distance_r0 | 0.74 | 0.50 | 0.80 | 0.80 | 0.80 |
| branch_f1_distance_r1 | 0.72 | 0.82 | 0.88 | 0.86 | 0.86 |
| branch_f1_semantic_r0 | 0.74 | 0.86 | 0.88 | 0.88 | 0.88 |
| branch_f1_semantic_r1 | 0.74 | 0.58 | 0.84 | 0.86 | 0.86 |
| branch_f1_sparse_r0 | 0.74 | 0.78 | 0.70 | 0.84 | 0.84 |
| branch_f1_sparse_r1 | 0.72 | 0.86 | 0.78 | 0.76 | 0.76 |

Perturbation sensitivity (`final_perturb_all`; representation sensitivity layers 19–28 / action change):

| model | move target | move distractor | recolor distractor | swap mission | optimal-action acc |
|---|---|---|---|---|---|
| base | 0.76 / 0.47 | 0.42 / 0.16 | 0.17 / 0.07 | 0.93 / 0.56 | 0.62 |
| distance_s0 | 0.74 / 0.53 | 0.29 / 0.05 | 0.09 / 0.01 | 0.95 / 0.66 | 0.82 |
| distance_s1 | 0.66 / 0.53 | 0.40 / 0.15 | 0.14 / 0.01 | 0.78 / 0.54 | 0.58 |
| distance_s2 | 0.64 / 0.54 | 0.37 / 0.07 | 0.11 / 0.01 | 0.87 / 0.66 | 0.88 |
| distance_s3 | 0.73 / 0.55 | 0.25 / 0.14 | 0.08 / 0.04 | 0.90 / 0.68 | 0.55 |
| distance_s4 | 0.73 / 0.55 | 0.30 / 0.10 | 0.10 / 0.03 | 0.91 / 0.66 | 0.85 |
| distance_strong_s0 | 0.75 / 0.52 | 0.33 / 0.06 | 0.11 / 0.01 | 0.91 / 0.63 | 0.83 |
| distance_strong_s1 | 0.67 / 0.55 | 0.35 / 0.09 | 0.13 / 0.02 | 0.84 / 0.63 | 0.86 |
| distance_strong_s2 | 0.65 / 0.54 | 0.33 / 0.06 | 0.11 / 0.01 | 0.88 / 0.63 | 0.90 |
| semantic_s0 | 0.67 / 0.57 | 0.37 / 0.17 | 0.10 / 0.02 | 0.83 / 0.70 | 0.79 |
| semantic_s1 | 0.77 / 0.56 | 0.31 / 0.04 | 0.11 / 0.01 | 0.93 / 0.65 | 0.82 |
| semantic_s2 | 0.63 / 0.53 | 0.34 / 0.07 | 0.10 / 0.01 | 0.86 / 0.63 | 0.89 |
| semantic_s3 | 0.67 / 0.53 | 0.36 / 0.10 | 0.11 / 0.01 | 0.85 / 0.61 | 0.91 |
| semantic_s4 | 0.75 / 0.54 | 0.27 / 0.13 | 0.09 / 0.04 | 0.91 / 0.67 | 0.57 |
| semantic_strong_s0 | 0.68 / 0.54 | 0.36 / 0.09 | 0.14 / 0.01 | 0.89 / 0.65 | 0.84 |
| semantic_strong_s1 | 0.73 / 0.54 | 0.32 / 0.07 | 0.11 / 0.02 | 0.89 / 0.61 | 0.82 |
| semantic_strong_s2 | 0.68 / 0.57 | 0.36 / 0.10 | 0.15 / 0.02 | 0.86 / 0.64 | 0.85 |

Perturbation sensitivity (`overnight_perturb`; representation sensitivity layers 19–28 / action change):

| model | move target | move distractor | recolor distractor | swap mission | optimal-action acc |
|---|---|---|---|---|---|
| base | 0.75 / 0.46 | 0.43 / 0.14 | 0.18 / 0.06 | 0.93 / 0.58 | 0.62 |
| warm_f0_8 | 0.75 / 0.51 | 0.37 / 0.10 | 0.14 / 0.05 | 0.93 / 0.62 | 0.73 |
| branch_f0_distance_r0_40 | 0.71 / 0.51 | 0.28 / 0.04 | 0.10 / 0.00 | 0.89 / 0.62 | 0.86 |
| branch_f0_distance_r1_40 | 0.66 / 0.53 | 0.33 / 0.07 | 0.13 / 0.01 | 0.83 / 0.59 | 0.88 |
| branch_f0_semantic_r0_40 | 0.72 / 0.55 | 0.33 / 0.05 | 0.11 / 0.01 | 0.92 / 0.66 | 0.84 |
| branch_f0_semantic_r1_40 | 0.72 / 0.00 | 0.28 / 0.00 | 0.09 / 0.00 | 0.90 / 0.00 | 0.00 |
| branch_f0_sparse_r0_40 | 0.66 / 0.51 | 0.32 / 0.08 | 0.10 / 0.01 | 0.87 / 0.61 | 0.88 |
| branch_f0_sparse_r1_40 | 0.61 / 0.50 | 0.33 / 0.08 | 0.11 / 0.02 | 0.83 / 0.61 | 0.89 |
| warm_f1_8 | 0.74 / 0.56 | 0.34 / 0.08 | 0.13 / 0.03 | 0.88 / 0.62 | 0.80 |
| branch_f1_distance_r0_40 | 0.73 / 0.50 | 0.32 / 0.07 | 0.11 / 0.01 | 0.92 / 0.63 | 0.88 |
| branch_f1_distance_r1_40 | 0.67 / 0.52 | 0.30 / 0.08 | 0.09 / 0.01 | 0.84 / 0.62 | 0.85 |
| branch_f1_semantic_r0_40 | 0.68 / 0.53 | 0.34 / 0.07 | 0.11 / 0.01 | 0.87 / 0.61 | 0.89 |
| branch_f1_semantic_r1_40 | 0.71 / 0.51 | 0.32 / 0.08 | 0.11 / 0.01 | 0.88 / 0.60 | 0.88 |
| branch_f1_sparse_r0_40 | 0.68 / 0.49 | 0.32 / 0.12 | 0.10 / 0.02 | 0.87 / 0.58 | 0.72 |
| branch_f1_sparse_r1_40 | 0.68 / 0.56 | 0.35 / 0.09 | 0.12 / 0.01 | 0.90 / 0.65 | 0.84 |
| distance_seed2_rep | 0.59 / 0.47 | 0.35 / 0.11 | 0.12 / 0.01 | 0.84 / 0.56 | 0.76 |
| semantic_seed2_rep | 0.68 / 0.37 | 0.36 / 0.08 | 0.12 / 0.01 | 0.96 / 0.56 | 0.74 |

##### How to read this

- **Signature reliability** is the most direct test: for a factor with a consistent effect, the run-averaged difference field (level A − level B, per state, 3584-d) estimated from disjoint units agrees. Reliability ~0 = the factor's effect is idiosyncratic to each unit (seed/sampling).
- The **training-stage control** (late − early checkpoint) is a signature we know is consistent: if it is detected and the reward is not, the test had the power and the reward has no consistent effect.
- **CKA / RSA / overlap** are rotation-invariant similarities between two runs; compare categories: if 'differ: reward' pairs are as similar as 'differ: sampling' or 'replicate' pairs, the reward adds nothing beyond noise.
- p-values are exact or Monte-Carlo permutation tests within families/units; the minimum attainable p depends on the number of units (e.g. 5 units → 1/31).


<a id="d8"></a>

## D8. Representation-analysis runbook, full view: final report

*Source: `results/representation_analysis_shriaan_report_20261127T185025Z_9736269/report_final/REPORT.md`*

> **NOT FULLY VALIDATED** — failed or unavailable checks: sae_quality_gates, extraction_audits_pass

#### Does the reward leave a repeatable mark on Qwen's representations?

**Integrated conclusion (fixed decision rule): `INCONCLUSIVE`**

##### Decision-rule conditions

| condition | met |
|---|---|
| same iteration difference exceeds same reward variation | no |
| difference remains in 5pt matched pairs | no |
| heldout run classifier passes | no |
| fixed sae feature replicates f0 to f1 | not available |
| patching passes controls and fdr and replicates f1 | yes |

##### What was compared

Qwen2.5-7B-Instruct + GRPO LoRA adapters on BabyAI PickupDist (full_text prompts). Controlled design: two shared warm-ups (families f0, f1), each branched into distance / semantic / sparse reward with two sampling copies; plus five independently trained distance and semantic runs. All analyses use the residual stream at the last prompt token.

##### Checkpoints

- adapters found: 297 (266 unique hashes); controlled matrix 64/64
- activations extracted for 37 models; behavior for 75

##### Datasets

- balanced: failed (failed: balance_within_tolerance)
- behavior: validated
- controlled: validated
- fixed_sae: failed (failed: row_count)
- patching: validated
- reproduction: validated
- wording: validated

##### Behavioral fairness

- checkpoints evaluated: 75 (missing: 0 [])
- 250 rooms (seeds 1000-1249), greedy, step limit 49.

| checkpoint | success | 95% CI | parse fail/step |
|---|---|---|---|
| branch_f0_distance_r0__iter_0012 | 0.628 | 0.567-0.686 | 0.0000 |
| branch_f0_distance_r0__iter_0016 | 0.796 | 0.742-0.841 | 0.0000 |
| branch_f0_distance_r0__iter_0024 | 0.760 | 0.703-0.809 | 0.0000 |
| branch_f0_distance_r0__iter_0032 | 0.804 | 0.750-0.848 | 0.0006 |
| branch_f0_distance_r0__iter_0040 | 0.816 | 0.763-0.859 | 0.0000 |
| branch_f0_semantic_r0__iter_0012 | 0.664 | 0.603-0.720 | 0.0000 |
| branch_f0_semantic_r0__iter_0016 | 0.800 | 0.746-0.845 | 0.0000 |
| branch_f0_semantic_r0__iter_0024 | 0.844 | 0.794-0.884 | 0.0000 |
| branch_f0_semantic_r0__iter_0032 | 0.808 | 0.755-0.852 | 0.0222 |
| branch_f0_semantic_r0__iter_0040 | 0.776 | 0.720-0.823 | 0.0399 |
| branch_f0_sparse_r0__iter_0012 | 0.636 | 0.575-0.693 | 0.0000 |
| branch_f0_sparse_r0__iter_0016 | 0.756 | 0.699-0.805 | 0.0671 |
| branch_f0_sparse_r0__iter_0024 | 0.776 | 0.720-0.823 | 0.0009 |
| branch_f0_sparse_r0__iter_0032 | 0.848 | 0.798-0.887 | 0.0188 |
| branch_f0_sparse_r0__iter_0040 | 0.852 | 0.803-0.891 | 0.0011 |
| branch_f0_distance_r1__iter_0012 | 0.620 | 0.558-0.678 | 0.0000 |
| branch_f0_distance_r1__iter_0016 | 0.612 | 0.550-0.670 | 0.0000 |
| branch_f0_distance_r1__iter_0024 | 0.632 | 0.571-0.689 | 0.0000 |
| branch_f0_distance_r1__iter_0032 | 0.832 | 0.781-0.873 | 0.0000 |
| branch_f0_distance_r1__iter_0040 | 0.836 | 0.785-0.877 | 0.0003 |
| branch_f0_semantic_r1__iter_0012 | 0.636 | 0.575-0.693 | 0.0002 |
| branch_f0_semantic_r1__iter_0016 | 0.736 | 0.678-0.787 | 0.0000 |
| branch_f0_semantic_r1__iter_0024 | 0.764 | 0.708-0.812 | 1.0674 |
| branch_f0_semantic_r1__iter_0032 | 0.832 | 0.781-0.873 | 1.0014 |
| branch_f0_semantic_r1__iter_0040 | 0.824 | 0.772-0.866 | 1.0045 |
| branch_f0_sparse_r1__iter_0012 | 0.632 | 0.571-0.689 | 0.0000 |
| branch_f0_sparse_r1__iter_0016 | 0.764 | 0.708-0.812 | 0.0000 |
| branch_f0_sparse_r1__iter_0024 | 0.876 | 0.829-0.911 | 0.0125 |
| branch_f0_sparse_r1__iter_0032 | 0.844 | 0.794-0.884 | 0.0190 |
| branch_f0_sparse_r1__iter_0040 | 0.840 | 0.789-0.880 | 0.0032 |
| warm_f0__iter_0004 | 0.324 | 0.269-0.384 | 0.0000 |
| warm_f0__iter_0008 | 0.524 | 0.462-0.585 | 0.0000 |
| branch_f1_distance_r0__iter_0012 | 0.848 | 0.798-0.887 | 0.0045 |
| branch_f1_distance_r0__iter_0016 | 0.848 | 0.798-0.887 | 0.0081 |
| branch_f1_distance_r0__iter_0024 | 0.572 | 0.510-0.632 | 0.0719 |
| branch_f1_distance_r0__iter_0032 | 0.808 | 0.755-0.852 | 0.0000 |
| branch_f1_distance_r0__iter_0040 | 0.820 | 0.768-0.863 | 0.0000 |
| branch_f1_semantic_r0__iter_0012 | 0.796 | 0.742-0.841 | 0.0000 |
| branch_f1_semantic_r0__iter_0016 | 0.812 | 0.759-0.856 | 0.0010 |
| branch_f1_semantic_r0__iter_0024 | 0.852 | 0.803-0.891 | 0.0011 |
| branch_f1_semantic_r0__iter_0032 | 0.844 | 0.794-0.884 | 0.0003 |
| branch_f1_semantic_r0__iter_0040 | 0.872 | 0.825-0.908 | 0.0000 |
| branch_f1_sparse_r0__iter_0012 | 0.824 | 0.772-0.866 | 0.0673 |
| branch_f1_sparse_r0__iter_0016 | 0.832 | 0.781-0.873 | 0.0700 |
| branch_f1_sparse_r0__iter_0024 | 0.800 | 0.746-0.845 | 0.0619 |
| branch_f1_sparse_r0__iter_0032 | 0.788 | 0.733-0.834 | 0.0607 |
| branch_f1_sparse_r0__iter_0040 | 0.844 | 0.794-0.884 | 0.0923 |
| branch_f1_distance_r1__iter_0012 | 0.812 | 0.759-0.856 | 0.0009 |
| branch_f1_distance_r1__iter_0016 | 0.820 | 0.768-0.863 | 0.0083 |
| branch_f1_distance_r1__iter_0024 | 0.844 | 0.794-0.884 | 0.0000 |
| branch_f1_distance_r1__iter_0032 | 0.828 | 0.776-0.870 | 0.0602 |
| branch_f1_distance_r1__iter_0040 | 0.820 | 0.768-0.863 | 0.1091 |
| branch_f1_semantic_r1__iter_0012 | 0.804 | 0.750-0.848 | 0.0019 |
| branch_f1_semantic_r1__iter_0016 | 0.816 | 0.763-0.859 | 0.0100 |
| branch_f1_semantic_r1__iter_0024 | 0.692 | 0.632-0.746 | 0.2356 |
| branch_f1_semantic_r1__iter_0032 | 0.844 | 0.794-0.884 | 0.0438 |
| branch_f1_semantic_r1__iter_0040 | 0.828 | 0.776-0.870 | 0.0612 |
| branch_f1_sparse_r1__iter_0012 | 0.804 | 0.750-0.848 | 0.0210 |
| branch_f1_sparse_r1__iter_0016 | 0.768 | 0.712-0.816 | 0.1521 |
| branch_f1_sparse_r1__iter_0024 | 0.832 | 0.781-0.873 | 0.0149 |
| branch_f1_sparse_r1__iter_0032 | 0.788 | 0.733-0.834 | 0.0101 |
| branch_f1_sparse_r1__iter_0040 | 0.824 | 0.772-0.866 | 0.2959 |
| warm_f1__iter_0004 | 0.732 | 0.674-0.783 | 0.0007 |
| warm_f1__iter_0008 | 0.764 | 0.708-0.812 | 0.0029 |
| base | 0.152 | 0.113-0.202 | 0.0000 |
| distance__iter_0032 | 0.792 | 0.737-0.838 | 0.0029 |
| distance_seed1__iter_0032 | 0.764 | 0.708-0.812 | 0.0829 |
| distance_seed2__iter_0032 | 0.836 | 0.785-0.877 | 0.0021 |
| distance_seed3__iter_0032 | 0.804 | 0.750-0.848 | 0.0741 |
| distance_seed4__iter_0032 | 0.804 | 0.750-0.848 | 0.0000 |
| semantic__iter_0032 | 0.836 | 0.785-0.877 | 0.0962 |
| semantic_seed1__iter_0032 | 0.764 | 0.708-0.812 | 0.0008 |
| semantic_seed2__iter_0032 | 0.848 | 0.798-0.887 | 0.0000 |
| semantic_seed3__iter_0032 | 0.832 | 0.781-0.873 | 0.0053 |
| semantic_seed4__iter_0032 | 0.812 | 0.759-0.856 | 0.0921 |

- same-iteration distance/semantic pairs: 20
- 5-point performance-matched pairs (all checkpoints): 16

##### Global similarity (CKA, RSA, update subspace)

Balanced-concepts final-test rows (480 = 120 rooms x 4), linear CKA and RSA (Spearman).

**Primary (layer 24, iteration 40):** excess cross-reward dissimilarity = (1 - CKA(distance, semantic)) - mean(1 - CKA same reward, other sampling copy):

- f0 r0: cross 0.0727, baseline 0.0984, excess -0.0257
- f0 r1: cross 0.1157, baseline 0.0984, excess +0.0173
- f1 r0: cross 0.0517, baseline 0.0519, excess -0.0002
- f1 r1: cross 0.0640, baseline 0.0519, excess +0.0122
- independent runs @32, layer 13: mean CKA cross-reward 0.9727 vs same-reward 0.9720 (excess dissimilarity -0.0007)
- independent runs @32, layer 19: mean CKA cross-reward 0.8229 vs same-reward 0.8124 (excess dissimilarity -0.0105)
- independent runs @32, layer 24: mean CKA cross-reward 0.8232 vs same-reward 0.8024 (excess dissimilarity -0.0208)
- independent runs @32, layer 28: mean CKA cross-reward 0.7681 vs same-reward 0.7455 (excess dissimilarity -0.0226)

- controls: self CKA = 1 passed: True
- matched (5-point) pairs among extracted checkpoints: 5

##### Concept probes

Logistic-regression probes, balanced concepts (train 1440 / val 480 / test 480 rows), C chosen on validation macro-F1, retrained on train+val, final test once. Layer 24 for every model; layers 13/19/28 for the representative subset.

| label | base | warm f0 @8 | dist f0r0 @40 | sem f0r0 @40 | text TF-IDF | majority |
|---|---|---|---|---|---|---|
| target_color | 0.525 | 0.541 | 0.471 | 0.511 | 0.740 | 0.167 |
| target_type | 0.785 | 0.813 | 0.773 | 0.842 | 0.790 | 0.333 |
| target_direction | 0.759 | 0.769 | 0.757 | 0.747 | 0.694 | 0.250 |
| ready_distance_bucket | 0.641 | 0.677 | 0.653 | 0.656 | 0.542 | 0.208 |
| route_blocked | 0.786 | 0.795 | 0.778 | 0.775 | 0.672 | 0.800 |
| unique_optimal_action | 0.772 | 0.739 | 0.788 | 0.784 | 0.681 | 0.290 |

Reward contrast (distance - semantic macro-F1, layer 24, iteration 40):

- target_color f0: -0.098
- target_color f1: -0.029
- target_type f0: -0.055
- target_type f1: +0.012
- target_direction f0: -0.012
- target_direction f1: +0.019
- ready_distance_bucket f0: -0.023
- ready_distance_bucket f1: +0.007
- route_blocked f0: -0.015
- route_blocked f1: +0.022
- unique_optimal_action f0: -0.012
- unique_optimal_action f1: +0.004

##### Held-out-run reward classifier

Independent main runs at iteration 32 (5 distance + 5 semantic), layer 24, features = h - h_base, leave-one-seed-out (each fold holds out one distance and one semantic run), balanced-concepts rows (train/val rooms to fit, final-test rooms to score).

- run-balanced accuracy: **0.508** (chance 0.5); folds: 0.75, 0.56, 0.75, 0.34, 0.13
- exact run-level permutation test (252 assignments, fixed C=0.001): p = 0.349
- held-out runs above chance: 3/5
- stage_start_vs_final_leave_one_family_out: 0.8133680555555556
- seed_identification_distance (chance 0.2): 1.0
- seed_identification_semantic (chance 0.2): 1.0
- raw_activations_reward: 0.5393749999999999
- performance_residualized_reward: 0.5066666666666667

Allowed conclusion: no reliable reward signature across held-out runs.

##### Controlled sensitivity

Controlled-change families (500 rooms x 6 versions). delta = ||h_edit - h_orig|| / sqrt(3584).

| model (layer 24) | meaningful - harmless | 95% CI |
|---|---|---|
| base | 0.5372 | 0.5230-0.5528 |
| branch_f0_distance_r0__iter_0040 | 0.7082 | 0.6906-0.7255 |
| branch_f0_semantic_r0__iter_0040 | 0.5864 | 0.5721-0.6014 |
| branch_f0_sparse_r0__iter_0040 | 0.7116 | 0.6906-0.7319 |
| branch_f1_distance_r0__iter_0040 | 0.7444 | 0.7252-0.7642 |
| branch_f1_semantic_r0__iter_0040 | 0.6533 | 0.6339-0.6713 |
| branch_f1_sparse_r0__iter_0040 | 0.9016 | 0.8754-0.9269 |
| warm_f0__iter_0008 | 0.5614 | 0.5468-0.5751 |

Distance - semantic activation change per edit (iteration 40, layer 24, BH across edits):

- mission_swap: -0.0371 [-0.3636, +0.1661], q=0.652
- target_move: -0.0762 [-0.4579, +0.1843], q=0.652
- guaranteed_roadblock: -0.0357 [-0.1242, +0.0486], q=0.652
- harmless_distractor_move: -0.0379 [-0.0833, -0.0022], q=0.130
- distractor_recolor: -0.0052 [-0.0117, +0.0009], q=0.245

##### Prompt-wording controls

Probes trained on normal balanced prompts (layer 24) applied unchanged to wording final-test triples (60 states x 3 wordings).

| label | model | normal F1 | coords-only F1 | category |
|---|---|---|---|---|
| target_color | base | 0.495 | 0.394 | partially_wording_dependent |
| target_type | base | 0.865 | 0.804 | partially_wording_dependent |
| target_direction | base | 0.507 | 0.283 | strongly_wording_dependent |
| ready_distance_bucket | base | 0.568 | 0.205 | strongly_wording_dependent |
| route_blocked | base | 0.537 | 0.464 | partially_wording_dependent |
| unique_optimal_action | base | 0.798 | 0.168 | strongly_wording_dependent |
| target_color | branch_f0_distance_r0__iter_0040 | 0.408 | 0.251 | strongly_wording_dependent |
| target_type | branch_f0_distance_r0__iter_0040 | 0.769 | 0.636 | partially_wording_dependent |
| target_direction | branch_f0_distance_r0__iter_0040 | 0.582 | 0.174 | strongly_wording_dependent |
| ready_distance_bucket | branch_f0_distance_r0__iter_0040 | 0.501 | 0.226 | strongly_wording_dependent |
| route_blocked | branch_f0_distance_r0__iter_0040 | 0.630 | 0.474 | strongly_wording_dependent |
| unique_optimal_action | branch_f0_distance_r0__iter_0040 | 0.800 | 0.288 | strongly_wording_dependent |
| target_color | branch_f0_semantic_r0__iter_0040 | 0.470 | 0.291 | strongly_wording_dependent |
| target_type | branch_f0_semantic_r0__iter_0040 | 0.883 | 0.631 | strongly_wording_dependent |
| target_direction | branch_f0_semantic_r0__iter_0040 | 0.507 | 0.207 | strongly_wording_dependent |
| ready_distance_bucket | branch_f0_semantic_r0__iter_0040 | 0.536 | 0.230 | strongly_wording_dependent |
| route_blocked | branch_f0_semantic_r0__iter_0040 | 0.505 | 0.316 | strongly_wording_dependent |
| unique_optimal_action | branch_f0_semantic_r0__iter_0040 | 0.760 | 0.231 | strongly_wording_dependent |

Action accuracy by wording (argmax of the 4 movement/pickup log-probs):

- base: normal 0.593, coords-only 0.397, shuffled 0.607
- branch_f0_distance_r0__iter_0040: normal 0.830, coords-only 0.420, shuffled 0.860
- branch_f0_semantic_r0__iter_0040: normal 0.820, coords-only 0.430, shuffled 0.860

##### Fixed SAE

Frozen SAE status: **failed** (see quality.json).
Reward-associated features: 100 frozen from f0 (train prompts, iteration 40, distance vs semantic averaged over 2 sampling copies); replication on held-out family f1, final-test prompts, room families as units, BH over the 100.

- replicate (sign match, q<0.05, |effect|>=0.20): **9/100**
- replicate AND same sign in both f1 sampling copies: **0/100**
- sign agreement f0 -> f1 among the 100: 40/100 (50 expected by chance)

Caveat: f1 is one held-out training family (2 sampling copies per reward), so this tests transfer to one independent family; room families are the statistical unit.

##### Activation patching

Whole-residual patching of the last prompt token (200 pairs; 60/20/20 per type). Same-prompt control max |effect| = 0.0 (passes < 1e-4: True).

| model | pair type | layer | mean effect (log-odds toward source answer) | 95% CI | q (BH) | random-vector ctrl | unrelated-source ctrl |
|---|---|---|---|---|---|---|---|
| branch_f0_distance_r0__iter_0040 | mission_swap | 24 (preregistered) | +0.119 | +0.075..+0.163 | 0.0004 | 0.006228405237197876 | 0.06382507085800171 |
| branch_f0_distance_r0__iter_0040 | mission_swap | 20 (validation) | +0.701 | +0.511..+0.887 | nan | 0.3085922122001648 | 0.27337067723274233 |
| branch_f0_distance_r0__iter_0040 | roadblock | 24 (preregistered) | +0.014 | -0.027..+0.058 | 0.5099 | -0.015609848499298095 | 0.036805570125579834 |
| branch_f0_distance_r0__iter_0040 | roadblock | 20 (validation) | +0.174 | +0.053..+0.311 | nan | 0.3791261434555054 | 0.5204010128974914 |
| branch_f0_semantic_r0__iter_0040 | mission_swap | 24 (preregistered) | +0.052 | +0.009..+0.094 | 0.0480 | -0.0369011402130127 | 0.05110439658164978 |
| branch_f0_semantic_r0__iter_0040 | mission_swap | 20 (validation) | +0.487 | +0.324..+0.652 | nan | 0.25673988461494446 | 0.2928264975547791 |
| branch_f0_semantic_r0__iter_0040 | roadblock | 24 (preregistered) | +0.030 | -0.008..+0.073 | 0.1931 | 0.0026042938232421877 | 0.05278060436248779 |
| branch_f0_semantic_r0__iter_0040 | roadblock | 20 (validation) | +0.208 | +0.110..+0.320 | nan | 0.4200175583362579 | 0.4527801752090454 |
| branch_f1_distance_r0__iter_0040 | mission_swap | 24 (preregistered) | +0.126 | +0.067..+0.191 | 0.0035 | 0.03698344230651855 | 0.04600073099136352 |
| branch_f1_distance_r0__iter_0040 | mission_swap | 20 (validation) | +0.296 | +0.190..+0.399 | nan | 0.08142531514167786 | 0.08399176001548767 |
| branch_f1_distance_r0__iter_0040 | roadblock | 24 (preregistered) | +0.041 | +0.002..+0.081 | 0.0772 | 0.02540891170501709 | 0.06850630640983582 |
| branch_f1_distance_r0__iter_0040 | roadblock | 20 (validation) | +0.174 | +0.106..+0.246 | nan | 0.1832727909088135 | 0.2927654027938843 |
| branch_f1_semantic_r0__iter_0040 | mission_swap | 24 (preregistered) | +0.074 | +0.043..+0.103 | 0.0000 | 0.028293943405151366 | 0.0466122031211853 |
| branch_f1_semantic_r0__iter_0040 | mission_swap | 21 (validation) | +0.192 | +0.113..+0.274 | nan | 0.16700714230537414 | 0.1358671545982361 |
| branch_f1_semantic_r0__iter_0040 | roadblock | 24 (preregistered) | +0.045 | +0.001..+0.085 | 0.0772 | 0.07626116871833802 | 0.06999300718307495 |
| branch_f1_semantic_r0__iter_0040 | roadblock | 20 (validation) | +0.231 | +0.110..+0.367 | nan | 0.1482471704483032 | 0.24805753231048583 |

Clean action accuracy: branch_f0_distance_r0__iter_0040: 0.738, branch_f0_semantic_r0__iter_0040: 0.740, branch_f1_distance_r0__iter_0040: 0.740, branch_f1_semantic_r0__iter_0040: 0.785

##### Evidence matrix

| analysis | result | status |
|---|---|---|
| behavior matching | 5 five-point matched pairs among extracted checkpoints | done |
| CKA (iter 40, layer 24) | excess dissimilarity -0.0257, +0.0173, -0.0002, +0.0122 | done |
| independent runs CKA (layer 24) | cross 0.8232 vs same 0.8024 | |
| reward classifier | 0.508, p=0.349 | |
| Fixed SAE replication | 9/100 (both copies 0); SAE failed | |
| patching layer 24 | branch_f0_distance_r0/mission_swap: +0.12 (q=0.0004); branch_f0_distance_r0/roadblock: +0.01 (q=0.51); branch_f0_semantic_r0/mission_swap: +0.05 (q=0.048); branch_f0_semantic_r0/roadblock: +0.03 (q=0.193); branch_f1_distance_r0/mission_swap: +0.13 (q=0.00347); branch_f1_distance_r0/roadblock: +0.04 (q=0.0772); branch_f1_semantic_r0/mission_swap: +0.07 (q=0); branch_f1_semantic_r0/roadblock: +0.04 (q=0.0772) | |
| CrossCoder (optional) | skipped by gate (decision file) | skipped_by_gate |

##### Limitations

- One task, one prompt format, LoRA adapters, last-prompt-token representations.
- Two controlled families x two sampling copies: family-level replication has n = 1 held-out family.
- Activations were extracted for a reduced checkpoint set (warm-ups @8, branches @24/@40, independent runs @32).
- Balanced dataset misses two balance targets (route_blocked is rare in a 5x5 room; first-action gap 0.11).
- The full_text prompt states relative positions; the wording control measures how much results depend on it.
- Patching shows causal relevance of the patched state for the decision; it is not a mechanism or circuit.
- Extraction audit (20 prompts re-run one at a time per model): min cosine 0.9967, max |diff| 2.00. The runbook thresholds (cosine >= 0.999, max |diff| <= 0.05) are not met for every model: bf16 results depend on batch composition (padding next to longer prompts). Every model sees identical batches, so this noise is shared across the models being compared; it is recorded as a failed check, not hidden.


<a id="d9"></a>

## D9. Runbook, full view: further tables


### Excess cross-reward dissimilarity, every iteration, family, copy and layer

*Source: `results/representation_analysis_shriaan_20261127T185025Z_9736269/analysis_similarity/excess_dissimilarity.csv`*

| iteration | family | sampling_copy | layer | cross_reward_dissimilarity | same_reward_baseline | excess |
|---|---|---|---|---|---|---|
| 24 | 0 | 0 | 13 | 0.0129 | 0.0144 | -0.0015 |
| 24 | 0 | 0 | 19 | 0.0710 | 0.0593 | 0.0117 |
| 24 | 0 | 0 | 24 | 0.1550 | 0.1425 | 0.0125 |
| 24 | 0 | 0 | 28 | 0.2073 | 0.1865 | 0.0208 |
| 24 | 0 | 1 | 13 | 0.0151 | 0.0144 | 0.0007 |
| 24 | 0 | 1 | 19 | 0.0848 | 0.0593 | 0.0255 |
| 24 | 0 | 1 | 24 | 0.1215 | 0.1425 | -0.0210 |
| 24 | 0 | 1 | 28 | 0.2044 | 0.1865 | 0.0180 |
| 24 | 1 | 0 | 13 | 0.0105 | 0.0086 | 0.0019 |
| 24 | 1 | 0 | 19 | 0.0546 | 0.0277 | 0.0269 |
| 24 | 1 | 0 | 24 | 0.0620 | 0.0473 | 0.0147 |
| 24 | 1 | 0 | 28 | 0.1013 | 0.0602 | 0.0411 |
| 24 | 1 | 1 | 13 | 0.0079 | 0.0086 | -0.0007 |
| 24 | 1 | 1 | 19 | 0.1141 | 0.0277 | 0.0864 |
| 24 | 1 | 1 | 24 | 0.0393 | 0.0473 | -0.0081 |
| 24 | 1 | 1 | 28 | 0.0518 | 0.0602 | -0.0085 |
| 40 | 0 | 0 | 13 | 0.0109 | 0.0164 | -0.0056 |
| 40 | 0 | 0 | 19 | 0.0601 | 0.1212 | -0.0610 |
| 40 | 0 | 0 | 24 | 0.0727 | 0.0984 | -0.0257 |
| 40 | 0 | 0 | 28 | 0.1036 | 0.1453 | -0.0418 |
| 40 | 0 | 1 | 13 | 0.0203 | 0.0164 | 0.0039 |
| 40 | 0 | 1 | 19 | 0.0622 | 0.1212 | -0.0589 |
| 40 | 0 | 1 | 24 | 0.1157 | 0.0984 | 0.0173 |
| 40 | 0 | 1 | 28 | 0.1703 | 0.1453 | 0.0250 |
| 40 | 1 | 0 | 13 | 0.0143 | 0.0151 | -0.0008 |
| 40 | 1 | 0 | 19 | 0.0798 | 0.0585 | 0.0213 |
| 40 | 1 | 0 | 24 | 0.0517 | 0.0519 | -0.0002 |
| 40 | 1 | 0 | 28 | 0.1019 | 0.0898 | 0.0121 |
| 40 | 1 | 1 | 13 | 0.0132 | 0.0151 | -0.0019 |
| 40 | 1 | 1 | 19 | 0.0534 | 0.0585 | -0.0051 |
| 40 | 1 | 1 | 24 | 0.0640 | 0.0519 | 0.0122 |
| 40 | 1 | 1 | 28 | 0.0983 | 0.0898 | 0.0085 |


### Success by reward and iteration (4 branches each, 250 rooms)

| reward | iteration | runs | mean_success | min | max |
|---|---|---|---|---|---|
| distance | 12 | 4 | 0.727 | 0.620 | 0.848 |
| distance | 16 | 4 | 0.769 | 0.612 | 0.848 |
| distance | 24 | 4 | 0.702 | 0.572 | 0.844 |
| distance | 32 | 4 | 0.818 | 0.804 | 0.832 |
| distance | 40 | 4 | 0.823 | 0.816 | 0.836 |
| semantic | 12 | 4 | 0.725 | 0.636 | 0.804 |
| semantic | 16 | 4 | 0.791 | 0.736 | 0.816 |
| semantic | 24 | 4 | 0.788 | 0.692 | 0.852 |
| semantic | 32 | 4 | 0.832 | 0.808 | 0.844 |
| semantic | 40 | 4 | 0.825 | 0.776 | 0.872 |
| sparse | 12 | 4 | 0.724 | 0.632 | 0.824 |
| sparse | 16 | 4 | 0.780 | 0.756 | 0.832 |
| sparse | 24 | 4 | 0.821 | 0.776 | 0.876 |
| sparse | 32 | 4 | 0.817 | 0.788 | 0.848 |
| sparse | 40 | 4 | 0.840 | 0.824 | 0.852 |


### Behavior details of all 75 checkpoints (250 rooms, greedy)

*Source: `results/representation_analysis_shriaan_20261127T185025Z_9736269/analysis_behavior/checkpoint_table.csv`*

| checkpoint_id | success_rate | mean_return | mean_steps_success | wrong_pickup_rate | timeout_rate | parse_fail_per_step | episodes_with_parse_fail |
|---|---|---|---|---|---|---|---|
| branch_f0_distance_r0__iter_0012 | 0.628 | 0.580 | 4.185 | 0.036 | 0.372 | 0.000 | 0.000 |
| branch_f0_distance_r0__iter_0016 | 0.796 | 0.732 | 4.362 | 0.008 | 0.204 | 0.000 | 0.000 |
| branch_f0_distance_r0__iter_0024 | 0.760 | 0.694 | 4.721 | 0.120 | 0.240 | 0.000 | 0.000 |
| branch_f0_distance_r0__iter_0032 | 0.804 | 0.737 | 4.522 | 0.004 | 0.196 | 0.001 | 0.008 |
| branch_f0_distance_r0__iter_0040 | 0.816 | 0.750 | 4.422 | 0.000 | 0.184 | 0.000 | 0.000 |
| branch_f0_semantic_r0__iter_0012 | 0.664 | 0.612 | 4.253 | 0.008 | 0.336 | 0.000 | 0.000 |
| branch_f0_semantic_r0__iter_0016 | 0.800 | 0.736 | 4.350 | 0.000 | 0.200 | 0.000 | 0.000 |
| branch_f0_semantic_r0__iter_0024 | 0.844 | 0.772 | 4.635 | 0.004 | 0.156 | 0.000 | 0.000 |
| branch_f0_semantic_r0__iter_0032 | 0.808 | 0.742 | 4.460 | 0.008 | 0.172 | 0.022 | 0.036 |
| branch_f0_semantic_r0__iter_0040 | 0.776 | 0.714 | 4.376 | 0.008 | 0.192 | 0.040 | 0.080 |
| branch_f0_sparse_r0__iter_0012 | 0.636 | 0.587 | 4.201 | 0.004 | 0.364 | 0.000 | 0.000 |
| branch_f0_sparse_r0__iter_0016 | 0.756 | 0.696 | 4.291 | 0.004 | 0.244 | 0.067 | 0.124 |
| branch_f0_sparse_r0__iter_0024 | 0.776 | 0.715 | 4.284 | 0.008 | 0.220 | 0.001 | 0.004 |
| branch_f0_sparse_r0__iter_0032 | 0.848 | 0.778 | 4.481 | 0.000 | 0.152 | 0.019 | 0.008 |
| branch_f0_sparse_r0__iter_0040 | 0.852 | 0.780 | 4.610 | 0.004 | 0.148 | 0.001 | 0.012 |
| branch_f0_distance_r1__iter_0012 | 0.620 | 0.572 | 4.258 | 0.024 | 0.380 | 0.000 | 0.000 |
| branch_f0_distance_r1__iter_0016 | 0.612 | 0.565 | 4.216 | 0.032 | 0.388 | 0.000 | 0.000 |
| branch_f0_distance_r1__iter_0024 | 0.632 | 0.584 | 4.158 | 0.008 | 0.368 | 0.000 | 0.000 |
| branch_f0_distance_r1__iter_0032 | 0.832 | 0.764 | 4.457 | 0.004 | 0.168 | 0.000 | 0.000 |
| branch_f0_distance_r1__iter_0040 | 0.836 | 0.769 | 4.392 | 0.000 | 0.164 | 0.000 | 0.004 |
| branch_f0_semantic_r1__iter_0012 | 0.636 | 0.586 | 4.258 | 0.004 | 0.364 | 0.000 | 0.004 |
| branch_f0_semantic_r1__iter_0016 | 0.736 | 0.677 | 4.364 | 0.008 | 0.264 | 0.000 | 0.000 |
| branch_f0_semantic_r1__iter_0024 | 0.764 | 0.701 | 4.482 | 0.000 | 0.204 | 1.067 | 1.000 |
| branch_f0_semantic_r1__iter_0032 | 0.832 | 0.764 | 4.442 | 0.000 | 0.164 | 1.001 | 1.000 |
| branch_f0_semantic_r1__iter_0040 | 0.824 | 0.756 | 4.476 | 0.000 | 0.160 | 1.005 | 1.000 |
| branch_f0_sparse_r1__iter_0012 | 0.632 | 0.583 | 4.234 | 0.016 | 0.368 | 0.000 | 0.000 |
| branch_f0_sparse_r1__iter_0016 | 0.764 | 0.698 | 4.712 | 0.000 | 0.236 | 0.000 | 0.000 |
| branch_f0_sparse_r1__iter_0024 | 0.876 | 0.799 | 4.795 | 0.000 | 0.124 | 0.012 | 0.036 |
| branch_f0_sparse_r1__iter_0032 | 0.844 | 0.775 | 4.445 | 0.000 | 0.156 | 0.019 | 0.032 |
| branch_f0_sparse_r1__iter_0040 | 0.840 | 0.771 | 4.471 | 0.000 | 0.156 | 0.003 | 0.028 |
| warm_f0__iter_0004 | 0.324 | 0.304 | 3.333 | 0.036 | 0.676 | 0.000 | 0.000 |
| warm_f0__iter_0008 | 0.524 | 0.487 | 3.832 | 0.024 | 0.476 | 0.000 | 0.000 |
| branch_f1_distance_r0__iter_0012 | 0.848 | 0.774 | 4.722 | 0.000 | 0.152 | 0.005 | 0.052 |
| branch_f1_distance_r0__iter_0016 | 0.848 | 0.776 | 4.618 | 0.000 | 0.152 | 0.008 | 0.088 |
| branch_f1_distance_r0__iter_0024 | 0.572 | 0.530 | 4.035 | 0.000 | 0.260 | 0.072 | 0.236 |
| branch_f1_distance_r0__iter_0032 | 0.808 | 0.742 | 4.426 | 0.000 | 0.192 | 0.000 | 0.000 |
| branch_f1_distance_r0__iter_0040 | 0.820 | 0.753 | 4.459 | 0.000 | 0.180 | 0.000 | 0.000 |
| branch_f1_semantic_r0__iter_0012 | 0.796 | 0.732 | 4.387 | 0.004 | 0.204 | 0.000 | 0.000 |
| branch_f1_semantic_r0__iter_0016 | 0.812 | 0.747 | 4.345 | 0.000 | 0.184 | 0.001 | 0.004 |
| branch_f1_semantic_r0__iter_0024 | 0.852 | 0.782 | 4.469 | 0.000 | 0.148 | 0.001 | 0.012 |
| branch_f1_semantic_r0__iter_0032 | 0.844 | 0.774 | 4.512 | 0.000 | 0.156 | 0.000 | 0.004 |
| branch_f1_semantic_r0__iter_0040 | 0.872 | 0.795 | 4.789 | 0.000 | 0.128 | 0.000 | 0.000 |
| branch_f1_sparse_r0__iter_0012 | 0.824 | 0.754 | 4.617 | 0.000 | 0.176 | 0.067 | 0.824 |
| branch_f1_sparse_r0__iter_0016 | 0.832 | 0.763 | 4.534 | 0.000 | 0.168 | 0.070 | 0.832 |
| branch_f1_sparse_r0__iter_0024 | 0.800 | 0.737 | 4.290 | 0.000 | 0.192 | 0.062 | 0.752 |
| branch_f1_sparse_r0__iter_0032 | 0.788 | 0.722 | 4.528 | 0.000 | 0.204 | 0.061 | 0.768 |
| branch_f1_sparse_r0__iter_0040 | 0.844 | 0.769 | 4.867 | 0.000 | 0.140 | 0.092 | 0.864 |
| branch_f1_distance_r1__iter_0012 | 0.812 | 0.745 | 4.483 | 0.000 | 0.188 | 0.001 | 0.012 |
| branch_f1_distance_r1__iter_0016 | 0.820 | 0.752 | 4.517 | 0.000 | 0.180 | 0.008 | 0.016 |
| branch_f1_distance_r1__iter_0024 | 0.844 | 0.775 | 4.479 | 0.000 | 0.156 | 0.000 | 0.000 |
| branch_f1_distance_r1__iter_0032 | 0.828 | 0.760 | 4.498 | 0.008 | 0.164 | 0.060 | 0.044 |
| branch_f1_distance_r1__iter_0040 | 0.820 | 0.752 | 4.493 | 0.044 | 0.180 | 0.109 | 0.084 |
| branch_f1_semantic_r1__iter_0012 | 0.804 | 0.739 | 4.393 | 0.000 | 0.192 | 0.002 | 0.016 |
| branch_f1_semantic_r1__iter_0016 | 0.816 | 0.750 | 4.397 | 0.000 | 0.180 | 0.010 | 0.028 |
| branch_f1_semantic_r1__iter_0024 | 0.692 | 0.639 | 4.150 | 0.000 | 0.128 | 0.236 | 0.356 |
| branch_f1_semantic_r1__iter_0032 | 0.844 | 0.773 | 4.569 | 0.000 | 0.156 | 0.044 | 0.040 |
| branch_f1_semantic_r1__iter_0040 | 0.828 | 0.758 | 4.580 | 0.000 | 0.172 | 0.061 | 0.048 |
| branch_f1_sparse_r1__iter_0012 | 0.804 | 0.737 | 4.557 | 0.000 | 0.180 | 0.021 | 0.136 |
| branch_f1_sparse_r1__iter_0016 | 0.768 | 0.706 | 4.427 | 0.004 | 0.188 | 0.152 | 0.216 |
| branch_f1_sparse_r1__iter_0024 | 0.832 | 0.762 | 4.601 | 0.000 | 0.168 | 0.015 | 0.084 |
| branch_f1_sparse_r1__iter_0032 | 0.788 | 0.725 | 4.360 | 0.000 | 0.212 | 0.010 | 0.124 |
| branch_f1_sparse_r1__iter_0040 | 0.824 | 0.757 | 4.447 | 0.000 | 0.168 | 0.296 | 0.224 |
| warm_f1__iter_0004 | 0.732 | 0.669 | 4.705 | 0.004 | 0.268 | 0.001 | 0.012 |
| warm_f1__iter_0008 | 0.764 | 0.701 | 4.497 | 0.004 | 0.236 | 0.003 | 0.044 |
| base | 0.152 | 0.142 | 3.684 | 0.004 | 0.848 | 0.000 | 0.000 |
| distance__iter_0032 | 0.792 | 0.727 | 4.460 | 0.004 | 0.208 | 0.003 | 0.016 |
| distance_seed1__iter_0032 | 0.764 | 0.705 | 4.183 | 0.108 | 0.236 | 0.083 | 0.884 |
| distance_seed2__iter_0032 | 0.836 | 0.767 | 4.512 | 0.000 | 0.156 | 0.002 | 0.008 |
| distance_seed3__iter_0032 | 0.804 | 0.737 | 4.512 | 0.004 | 0.180 | 0.074 | 0.828 |
| distance_seed4__iter_0032 | 0.804 | 0.739 | 4.368 | 0.028 | 0.196 | 0.000 | 0.000 |
| semantic__iter_0032 | 0.836 | 0.766 | 4.565 | 0.000 | 0.164 | 0.096 | 0.448 |
| semantic_seed1__iter_0032 | 0.764 | 0.703 | 4.314 | 0.004 | 0.232 | 0.001 | 0.004 |
| semantic_seed2__iter_0032 | 0.848 | 0.778 | 4.495 | 0.000 | 0.152 | 0.000 | 0.000 |
| semantic_seed3__iter_0032 | 0.832 | 0.763 | 4.486 | 0.000 | 0.156 | 0.005 | 0.032 |
| semantic_seed4__iter_0032 | 0.812 | 0.747 | 4.374 | 0.004 | 0.188 | 0.092 | 0.832 |


### Concept probes: macro-F1 of every model, layer and label

*Source: `results/representation_analysis_shriaan_retry3_20261127T185025Z_9736269/analysis_probes_retry2/metrics.csv`*

| model | layer | ready_distance_bucket | route_blocked | target_color | target_direction | target_type | unique_optimal_action |
|---|---|---|---|---|---|---|---|
| base | 13 | 0.573 | 0.738 | 0.665 | 0.712 | 0.796 | 0.722 |
| base | 19 | 0.630 | 0.748 | 0.579 | 0.767 | 0.809 | 0.752 |
| base | 24 | 0.641 | 0.786 | 0.525 | 0.759 | 0.785 | 0.772 |
| base | 28 | 0.656 | 0.784 | 0.696 | 0.761 | 0.811 | 0.771 |
| branch_f0_distance_r0__iter_0024 | 24 | 0.663 | 0.773 | 0.480 | 0.776 | 0.798 | 0.798 |
| branch_f0_distance_r0__iter_0040 | 13 | 0.568 | 0.713 | 0.702 | 0.715 | 0.798 | 0.706 |
| branch_f0_distance_r0__iter_0040 | 19 | 0.665 | 0.791 | 0.580 | 0.773 | 0.816 | 0.770 |
| branch_f0_distance_r0__iter_0040 | 24 | 0.653 | 0.778 | 0.471 | 0.757 | 0.773 | 0.788 |
| branch_f0_distance_r0__iter_0040 | 28 | 0.637 | 0.764 | 0.663 | 0.742 | 0.763 | 0.787 |
| branch_f0_distance_r1__iter_0024 | 24 | 0.685 | 0.810 | 0.552 | 0.804 | 0.808 | 0.791 |
| branch_f0_distance_r1__iter_0040 | 24 | 0.664 | 0.786 | 0.500 | 0.787 | 0.802 | 0.780 |
| branch_f0_semantic_r0__iter_0024 | 24 | 0.694 | 0.812 | 0.538 | 0.800 | 0.844 | 0.829 |
| branch_f0_semantic_r0__iter_0040 | 13 | 0.565 | 0.716 | 0.675 | 0.707 | 0.784 | 0.725 |
| branch_f0_semantic_r0__iter_0040 | 19 | 0.684 | 0.783 | 0.624 | 0.766 | 0.829 | 0.818 |
| branch_f0_semantic_r0__iter_0040 | 24 | 0.656 | 0.775 | 0.511 | 0.747 | 0.842 | 0.784 |
| branch_f0_semantic_r0__iter_0040 | 28 | 0.633 | 0.766 | 0.721 | 0.730 | 0.798 | 0.776 |
| branch_f0_semantic_r1__iter_0024 | 24 | 0.721 | 0.795 | 0.576 | 0.803 | 0.835 | 0.823 |
| branch_f0_semantic_r1__iter_0040 | 24 | 0.707 | 0.819 | 0.657 | 0.821 | 0.844 | 0.808 |
| branch_f0_sparse_r0__iter_0024 | 24 | 0.666 | 0.757 | 0.522 | 0.761 | 0.808 | 0.785 |
| branch_f0_sparse_r0__iter_0040 | 13 | 0.535 | 0.691 | 0.690 | 0.692 | 0.794 | 0.708 |
| branch_f0_sparse_r0__iter_0040 | 19 | 0.659 | 0.766 | 0.595 | 0.778 | 0.817 | 0.764 |
| branch_f0_sparse_r0__iter_0040 | 24 | 0.665 | 0.770 | 0.482 | 0.719 | 0.825 | 0.773 |
| branch_f0_sparse_r0__iter_0040 | 28 | 0.636 | 0.747 | 0.714 | 0.706 | 0.806 | 0.774 |
| branch_f0_sparse_r1__iter_0024 | 24 | 0.683 | 0.815 | 0.564 | 0.800 | 0.837 | 0.814 |
| branch_f0_sparse_r1__iter_0040 | 24 | 0.634 | 0.806 | 0.581 | 0.777 | 0.810 | 0.787 |
| branch_f1_distance_r0__iter_0024 | 24 | 0.702 | 0.799 | 0.555 | 0.814 | 0.814 | 0.822 |
| branch_f1_distance_r0__iter_0040 | 13 | 0.545 | 0.724 | 0.662 | 0.713 | 0.806 | 0.695 |
| branch_f1_distance_r0__iter_0040 | 19 | 0.661 | 0.791 | 0.553 | 0.774 | 0.834 | 0.773 |
| branch_f1_distance_r0__iter_0040 | 24 | 0.659 | 0.787 | 0.494 | 0.786 | 0.827 | 0.795 |
| branch_f1_distance_r0__iter_0040 | 28 | 0.673 | 0.791 | 0.726 | 0.784 | 0.809 | 0.789 |
| branch_f1_distance_r1__iter_0024 | 24 | 0.667 | 0.795 | 0.521 | 0.732 | 0.815 | 0.829 |
| branch_f1_distance_r1__iter_0040 | 24 | 0.675 | 0.794 | 0.494 | 0.755 | 0.830 | 0.801 |
| branch_f1_semantic_r0__iter_0024 | 24 | 0.669 | 0.796 | 0.473 | 0.766 | 0.819 | 0.820 |
| branch_f1_semantic_r0__iter_0040 | 13 | 0.544 | 0.678 | 0.659 | 0.712 | 0.808 | 0.698 |
| branch_f1_semantic_r0__iter_0040 | 19 | 0.639 | 0.751 | 0.610 | 0.773 | 0.806 | 0.745 |
| branch_f1_semantic_r0__iter_0040 | 24 | 0.638 | 0.777 | 0.525 | 0.734 | 0.832 | 0.794 |
| branch_f1_semantic_r0__iter_0040 | 28 | 0.633 | 0.736 | 0.723 | 0.745 | 0.819 | 0.797 |
| branch_f1_semantic_r1__iter_0024 | 24 | 0.668 | 0.778 | 0.508 | 0.767 | 0.821 | 0.808 |
| branch_f1_semantic_r1__iter_0040 | 24 | 0.681 | 0.758 | 0.521 | 0.768 | 0.802 | 0.795 |
| branch_f1_sparse_r0__iter_0024 | 24 | 0.696 | 0.832 | 0.465 | 0.779 | 0.811 | 0.808 |
| branch_f1_sparse_r0__iter_0040 | 13 | 0.580 | 0.722 | 0.680 | 0.699 | 0.750 | 0.712 |
| branch_f1_sparse_r0__iter_0040 | 19 | 0.702 | 0.756 | 0.573 | 0.806 | 0.840 | 0.795 |
| branch_f1_sparse_r0__iter_0040 | 24 | 0.681 | 0.749 | 0.537 | 0.804 | 0.829 | 0.804 |
| branch_f1_sparse_r0__iter_0040 | 28 | 0.705 | 0.767 | 0.718 | 0.802 | 0.823 | 0.812 |
| branch_f1_sparse_r1__iter_0024 | 24 | 0.650 | 0.787 | 0.530 | 0.765 | 0.819 | 0.765 |
| branch_f1_sparse_r1__iter_0040 | 24 | 0.651 | 0.774 | 0.539 | 0.771 | 0.829 | 0.788 |
| distance__iter_0032 | 24 | 0.672 | 0.770 | 0.618 | 0.758 | 0.817 | 0.781 |
| distance_seed1__iter_0032 | 24 | 0.646 | 0.793 | 0.617 | 0.757 | 0.813 | 0.758 |
| distance_seed2__iter_0032 | 24 | 0.673 | 0.758 | 0.561 | 0.748 | 0.844 | 0.809 |
| distance_seed3__iter_0032 | 24 | 0.704 | 0.789 | 0.641 | 0.800 | 0.829 | 0.807 |
| distance_seed4__iter_0032 | 24 | 0.662 | 0.768 | 0.560 | 0.788 | 0.823 | 0.792 |
| semantic__iter_0032 | 24 | 0.657 | 0.782 | 0.545 | 0.765 | 0.829 | 0.810 |
| semantic_seed1__iter_0032 | 24 | 0.666 | 0.775 | 0.464 | 0.756 | 0.812 | 0.755 |
| semantic_seed2__iter_0032 | 24 | 0.614 | 0.780 | 0.573 | 0.740 | 0.838 | 0.776 |
| semantic_seed3__iter_0032 | 24 | 0.684 | 0.788 | 0.453 | 0.792 | 0.837 | 0.817 |
| semantic_seed4__iter_0032 | 24 | 0.695 | 0.812 | 0.624 | 0.763 | 0.827 | 0.797 |
| warm_f0__iter_0008 | 13 | 0.559 | 0.691 | 0.663 | 0.697 | 0.779 | 0.689 |
| warm_f0__iter_0008 | 19 | 0.669 | 0.761 | 0.573 | 0.795 | 0.825 | 0.792 |
| warm_f0__iter_0008 | 24 | 0.677 | 0.795 | 0.541 | 0.769 | 0.813 | 0.739 |
| warm_f0__iter_0008 | 28 | 0.644 | 0.771 | 0.707 | 0.756 | 0.821 | 0.788 |
| warm_f1__iter_0008 | 13 | 0.525 | 0.716 | 0.690 | 0.707 | 0.794 | 0.688 |
| warm_f1__iter_0008 | 19 | 0.627 | 0.796 | 0.621 | 0.769 | 0.817 | 0.774 |
| warm_f1__iter_0008 | 24 | 0.635 | 0.751 | 0.474 | 0.750 | 0.796 | 0.804 |
| warm_f1__iter_0008 | 28 | 0.648 | 0.746 | 0.672 | 0.750 | 0.808 | 0.790 |


### First-action accuracy under three prompt wordings (300 states)

| checkpoint_id | action_acc_normal_full_text | action_acc_coordinates_only | action_acc_shuffled_object_order | argmax_agree_normal_coords |
|---|---|---|---|---|
| base | 0.593 | 0.397 | 0.607 | 0.333 |
| warm_f0__iter_0008 | 0.673 | 0.383 | 0.687 | 0.270 |
| warm_f1__iter_0008 | 0.787 | 0.430 | 0.823 | 0.463 |
| branch_f0_distance_r0__iter_0024 | 0.783 | 0.413 | 0.823 | 0.467 |
| branch_f0_distance_r0__iter_0040 | 0.830 | 0.420 | 0.860 | 0.437 |
| branch_f0_distance_r1__iter_0024 | 0.733 | 0.427 | 0.767 | 0.297 |
| branch_f0_distance_r1__iter_0040 | 0.830 | 0.433 | 0.867 | 0.437 |
| branch_f0_semantic_r0__iter_0024 | 0.843 | 0.437 | 0.837 | 0.460 |
| branch_f0_semantic_r0__iter_0040 | 0.820 | 0.430 | 0.860 | 0.443 |
| branch_f0_semantic_r1__iter_0024 | 0.717 | 0.423 | 0.700 | 0.287 |
| branch_f0_semantic_r1__iter_0040 | 0.777 | 0.417 | 0.780 | 0.337 |
| branch_f0_sparse_r0__iter_0024 | 0.820 | 0.427 | 0.840 | 0.447 |
| branch_f0_sparse_r0__iter_0040 | 0.823 | 0.427 | 0.847 | 0.447 |
| branch_f0_sparse_r1__iter_0024 | 0.813 | 0.430 | 0.833 | 0.513 |
| branch_f0_sparse_r1__iter_0040 | 0.813 | 0.430 | 0.857 | 0.453 |
| branch_f1_distance_r0__iter_0024 | 0.743 | 0.430 | 0.767 | 0.327 |
| branch_f1_distance_r0__iter_0040 | 0.833 | 0.430 | 0.833 | 0.457 |
| branch_f1_distance_r1__iter_0024 | 0.820 | 0.350 | 0.830 | 0.387 |
| branch_f1_distance_r1__iter_0040 | 0.820 | 0.437 | 0.847 | 0.450 |
| branch_f1_semantic_r0__iter_0024 | 0.803 | 0.430 | 0.820 | 0.470 |
| branch_f1_semantic_r0__iter_0040 | 0.797 | 0.430 | 0.833 | 0.453 |
| branch_f1_semantic_r1__iter_0024 | 0.793 | 0.417 | 0.810 | 0.427 |
| branch_f1_semantic_r1__iter_0040 | 0.803 | 0.430 | 0.830 | 0.440 |
| branch_f1_sparse_r0__iter_0024 | 0.800 | 0.433 | 0.830 | 0.447 |
| branch_f1_sparse_r0__iter_0040 | 0.810 | 0.427 | 0.800 | 0.520 |
| branch_f1_sparse_r1__iter_0024 | 0.810 | 0.430 | 0.837 | 0.393 |
| branch_f1_sparse_r1__iter_0040 | 0.827 | 0.403 | 0.837 | 0.420 |
| distance__iter_0032 | 0.783 | 0.427 | 0.780 | 0.430 |
| distance_seed1__iter_0032 | 0.807 | 0.430 | 0.827 | 0.503 |
| distance_seed2__iter_0032 | 0.827 | 0.430 | 0.853 | 0.457 |
| distance_seed3__iter_0032 | 0.810 | 0.430 | 0.843 | 0.460 |
| distance_seed4__iter_0032 | 0.823 | 0.427 | 0.857 | 0.457 |
| semantic__iter_0032 | 0.817 | 0.430 | 0.813 | 0.467 |
| semantic_seed1__iter_0032 | 0.787 | 0.430 | 0.820 | 0.423 |
| semantic_seed2__iter_0032 | 0.833 | 0.423 | 0.847 | 0.437 |
| semantic_seed3__iter_0032 | 0.840 | 0.430 | 0.860 | 0.483 |
| semantic_seed4__iter_0032 | 0.820 | 0.430 | 0.833 | 0.417 |


### Local-neighbourhood similarity (CKNNA)

*Source: `results/representation_analysis_shriaan_20261127T185025Z_9736269/analysis_cknna/summary.csv`*

| layer | kind | n_pairs | linear_cka | cknna_k10 | mutual_knn_k10 | cknna_k5 | cknna_k20 |
|---|---|---|---|---|---|---|---|
| 19 | controlled_cross_reward | 4 | 0.936 | 0.966 | 0.521 | 0.966 | 0.966 |
| 19 | controlled_same_reward | 4 | 0.910 | 0.944 | 0.527 | 0.944 | 0.945 |
| 19 | main_cross_reward | 25 | 0.823 | 0.890 | 0.462 | 0.892 | 0.890 |
| 19 | main_same_reward | 20 | 0.812 | 0.886 | 0.456 | 0.886 | 0.887 |
| 24 | controlled_cross_reward | 4 | 0.924 | 0.977 | 0.424 | 0.978 | 0.978 |
| 24 | controlled_same_reward | 4 | 0.925 | 0.977 | 0.430 | 0.978 | 0.978 |
| 24 | main_cross_reward | 25 | 0.823 | 0.947 | 0.360 | 0.947 | 0.948 |
| 24 | main_same_reward | 20 | 0.802 | 0.942 | 0.354 | 0.941 | 0.942 |
| 28 | controlled_cross_reward | 4 | 0.881 | 0.965 | 0.350 | 0.966 | 0.967 |
| 28 | controlled_same_reward | 4 | 0.882 | 0.963 | 0.352 | 0.961 | 0.967 |
| 28 | main_cross_reward | 25 | 0.768 | 0.928 | 0.296 | 0.927 | 0.931 |
| 28 | main_same_reward | 20 | 0.745 | 0.923 | 0.290 | 0.921 | 0.925 |


### Shift-or-same tests, 10 independent runs

*Source: `results/representation_analysis_shriaan_20261127T185025Z_9736269/analysis_reward_axis/summary.md`*

#### Shift or same solution? (full view, 10 models)

Same-reward vs cross-reward pairs; p = exact run-level permutation (252 relabelings).

| test | same reward | cross reward | gap | p |
|---|---|---|---|---|
| 1 same top action | 0.870 | 0.871 | -0.001 | 0.571 |
| 1 action distributions (-JS) | -0.075 | -0.074 | -0.001 | 0.571 |
| 2 CKA layer 13 | 0.972 | 0.973 | -0.001 | 0.651 |
| 2 CKA layer 19 | 0.812 | 0.823 | -0.010 | 0.595 |
| 2 CKA layer 24 | 0.802 | 0.823 | -0.021 | 1.000 |
| 2 CKA layer 28 | 0.745 | 0.768 | -0.023 | 0.984 |
| 4 training-update cosine | 0.396 | 0.446 | -0.049 | 0.587 |
| 5 CKA inside the decision subspace | 0.816 | 0.834 | -0.018 | 0.960 |
| 5 CKA outside the decision subspace | 0.779 | 0.801 | -0.022 | 1.000 |

Decision subspace = 12 pooled ridge directions predicting the 4 action preferences; it holds 13.2% of the layer-24 variance.


### Transfer of probes and readouts between models

*Source: `results/representation_analysis_shriaan_20261127T185025Z_9736269/analysis_transfer/summary.md`*

#### Representation-level transfer (full view, layer 24)

Reader A's probes / action readout applied to source B's states rotated into A's space; scores relative to A on its own states (1.0 = no loss).

| readout | same reward | cross reward | gap | p |
|---|---|---|---|---|
| all concepts (mean) | 0.933 | 0.938 | -0.005 | 0.944 |
| decision readout | 0.924 | 0.917 | +0.007 | 0.246 |
| concept: target_color | 0.876 | 0.891 | -0.015 | 0.952 |
| concept: target_type | 0.939 | 0.939 | -0.000 | 0.476 |
| concept: target_direction | 0.930 | 0.937 | -0.007 | 0.968 |
| concept: ready_distance_bucket | 0.933 | 0.939 | -0.006 | 0.873 |
| concept: route_blocked | 0.968 | 0.969 | -0.000 | 0.500 |
| concept: unique_optimal_action | 0.952 | 0.952 | -0.000 | 0.484 |


### Sparse autoencoder quality (both attempts failed their gate)

| SAE | seed / data | explained variance | median cosine | dead features | max feature frequency |  |
|---|---|---|---|---|---|---|
| runbook SAE | 0 | 0.980 | 0.991 | 0.777 | 0.378 |  |
| runbook SAE | 1 | 0.981 | 0.991 | 0.764 | 0.352 | selected |
| runbook SAE | 2 | 0.981 | 0.991 | 0.784 | 0.357 |  |
| runbook SAE | held-out family f1 | 0.745 | 0.901 | 0.908 | 0.671 |  |
| with AuxK | 0 | 0.981 | 0.992 | 0.901 | 0.504 |  |
| with AuxK | 1 | 0.982 | 0.992 | 0.901 | 0.340 | selected |
| with AuxK | 2 | 0.982 | 0.992 | 0.902 | 0.357 |  |
| with AuxK | held-out family f1 | 0.746 | 0.902 | 0.945 | 0.755 |  |

Feature replication from family f0 to f1: 9/100 (runbook SAE) and 11/100 (AuxK) by the main rule; 0/100 in both sampling copies for both.


<a id="d10"></a>

## D10. Partial view, 5 distance vs 5 semantic runs

*Source: `results/representation_analysis_partial5_20261202T163716Z_c630cca/report/REPORT.md`*

> **Read this first:** three labels in this auto-generated report are out of date. The text "3 distance + 3 semantic" / "3 seeds" is a leftover: these are 5 vs 5 runs. The classifier's p = 0.47 came from a permutation bug; the corrected value is 0.24 (next table). The one-line answer at the top predates the reward-axis tests below. The bootstrap interval of the CKA excess covers rooms only, not training runs. The check "invisible edits: expected 0" did not give exactly 0: for the untrained model the average is about 0.002, but the largest model-and-edit average is 0.143, as large as a visible recoloring. Batch-dependent rounding is the likely cause (we did not trace it), so ignore differences that small.

#### Partial-view representation analysis

3 distance + 3 semantic GRPO runs on the partial text view (4-step history), probed at the decision token.

**Answer: no reliable reward-specific mark** (CKA excess +0.0746 [+0.0679, +0.0809]; held-out-run classifier 0.58, p = 0.47).


#### Behavior (partial view)

250 held-out rooms (seeds 1000-1249), greedy, partial prompt with 4-step history.

| model | success | 95% CI | parse fail/step |
|---|---|---|---|
| base | 0.768 | 0.712-0.816 | 0.0007 |
| partial_distance_s0__iter_0008 | 0.780 | 0.725-0.827 | 0.0972 |
| partial_distance_s0__iter_0080 | 0.936 | 0.899-0.960 | 0.0408 |
| partial_distance_s1__iter_0008 | 0.840 | 0.789-0.880 | 0.0000 |
| partial_distance_s1__iter_0080 | 0.852 | 0.803-0.891 | 0.0952 |
| partial_distance_s2__iter_0008 | 0.820 | 0.768-0.863 | 0.0228 |
| partial_distance_s2__iter_0080 | 0.900 | 0.857-0.931 | 0.0440 |
| partial_distance_s3__iter_0008 | 0.864 | 0.816-0.901 | 0.0173 |
| partial_distance_s3__iter_0080 | 0.900 | 0.857-0.931 | 0.0578 |
| partial_distance_s4__iter_0008 | 0.680 | 0.620-0.735 | 0.0427 |
| partial_distance_s4__iter_0080 | 0.928 | 0.889-0.954 | 0.0143 |
| partial_semantic_s0__iter_0008 | 0.892 | 0.847-0.925 | 0.0045 |
| partial_semantic_s0__iter_0080 | 0.892 | 0.847-0.925 | 0.2332 |
| partial_semantic_s1__iter_0008 | 0.808 | 0.755-0.852 | 0.0384 |
| partial_semantic_s1__iter_0080 | 0.832 | 0.781-0.873 | 0.1183 |
| partial_semantic_s2__iter_0008 | 0.704 | 0.645-0.757 | 0.0253 |
| partial_semantic_s2__iter_0080 | 0.912 | 0.870-0.941 | 0.0407 |
| partial_semantic_s3__iter_0008 | 0.848 | 0.798-0.887 | 0.0046 |
| partial_semantic_s3__iter_0080 | 0.908 | 0.866-0.938 | 0.0578 |
| partial_semantic_s4__iter_0008 | 0.680 | 0.620-0.735 | 1.0700 |
| partial_semantic_s4__iter_0080 | 0.916 | 0.875-0.944 | 1.0000 |

- distance @ 80: mean success 0.903 (seeds: 0.94, 0.85, 0.90, 0.90, 0.93)

- semantic @ 80: mean success 0.892 (seeds: 0.89, 0.83, 0.91, 0.91, 0.92)


#### Global similarity (partial view)

Balanced final-test rows (480), final iteration 80, 3 distance + 3 semantic runs.

| layer | cross-reward CKA | same-reward CKA | excess dissimilarity | base vs trained CKA |
|---|---|---|---|---|
| 13 | 0.9872 | 0.9862 | -0.0010 | 0.9899 |
| 19 | 0.9062 | 0.9045 | -0.0017 | 0.7920 |
| 24 | 0.7663 | 0.8409 | +0.0747 | 0.6994 |
| 28 | 0.7500 | 0.8043 | +0.0543 | 0.6678 |

- layer-24 excess, family bootstrap: +0.0746 [+0.0679, +0.0809]
- self-CKA control: 1.000000


#### CKNNA (local neighbourhood alignment)

Huh et al. 2024. Balanced final-test rows. Only differences between kinds matter: CKNNA is high even for unrelated representations.

| layer | pairs | n | linear CKA | CKNNA k=10 | mutual k-NN k=10 |
|---|---|---|---|---|---|
| 19 | cross_reward | 25 | 0.906 | 0.953 | 0.619 |
| 19 | same_reward | 20 | 0.905 | 0.949 | 0.621 |
| 24 | cross_reward | 25 | 0.766 | 0.881 | 0.506 |
| 24 | same_reward | 20 | 0.841 | 0.924 | 0.510 |
| 28 | cross_reward | 25 | 0.750 | 0.874 | 0.451 |
| 28 | same_reward | 20 | 0.804 | 0.909 | 0.455 |


#### Held-out-run reward classifier (partial view)

3 distance + 3 semantic runs at iteration 80, layer 24, features h - h_base, leave-one-seed-out.

- run-balanced accuracy: **0.578** (chance 0.5); folds 0.80, 0.29, 0.98, 0.24, 0.57
- exact run-level permutation (120 assignments): p = 0.467 (smallest possible p = 0.008)
- raw activations: 0.537; stage control (iteration 8 vs final): 0.9866666666666667

Note: with 3 runs per reward the permutation test cannot go below p = 0.05.


#### Concept probes (partial view)

Logistic probes at layer 24 (train 1440 / val 480 / test 480), iteration 80.

| label | base | distance (3 seeds) | semantic (3 seeds) | per-seed distance - semantic | consistent sign |
|---|---|---|---|---|---|
| target_color | 0.653 | 0.695 | 0.678 | +0.040, +0.010, +0.047, -0.018, +0.007 | no |
| target_type | 0.867 | 0.869 | 0.858 | +0.013, +0.031, +0.023, -0.023, +0.011 | no |
| target_direction | 0.879 | 0.848 | 0.860 | -0.040, -0.010, -0.005, +0.002, -0.008 | no |
| ready_distance_bucket | 0.810 | 0.781 | 0.778 | -0.026, +0.003, +0.030, -0.002, +0.006 | no |
| route_blocked | 0.844 | 0.828 | 0.840 | -0.025, -0.020, +0.016, +0.003, -0.033 | no |
| unique_optimal_action | 0.870 | 0.871 | 0.872 | -0.005, +0.005, -0.016, +0.021, -0.007 | no |
| target_visible | 0.995 | 0.998 | 0.999 | +0.000, -0.003, +0.000, +0.000, -0.005 | no |


#### Controlled edits (partial view)

Activation change ||h_edit - h_orig|| / sqrt(3584), layer 24. Invisible edits leave the prompt identical, so their change is exactly 0 by construction (a check, not a finding).

| edit (visible only) | base | distance (3 seeds) | semantic (3 seeds) | distance - semantic, per seed |
|---|---|---|---|---|
| mission_swap | 0.663 | 1.004 | 1.061 | -0.107, +0.351, -0.238, +0.244, -0.532 |
| target_move | 0.890 | 1.154 | 1.221 | -0.157, +0.328, -0.324, +0.267, -0.449 |
| guaranteed_roadblock | 0.534 | 0.593 | 0.677 | -0.232, +0.212, -0.217, +0.114, -0.300 |
| harmless_distractor_move | 0.392 | 0.363 | 0.409 | -0.111, +0.067, -0.147, +0.045, -0.081 |
| distractor_recolor | 0.128 | 0.133 | 0.142 | -0.017, +0.022, -0.051, +0.024, -0.028 |

- invisible edits: max |change| = 0.1429348886013031 (expected 0)


#### Activation patching

Whole-residual patching of the last prompt token (200 pairs; 60/20/20 per type). Same-prompt control max |effect| = 0.0 (passes < 1e-4: True).

| model | pair type | layer | mean effect (log-odds toward source answer) | 95% CI | q (BH) | random-vector ctrl | unrelated-source ctrl |
|---|---|---|---|---|---|---|---|
| partial_distance_s0__iter_0080 | mission_swap | 24 (preregistered) | -0.007 | -0.042..+0.026 | 0.8160 | -0.08764764070510864 | 0.0040474474430084225 |
| partial_distance_s0__iter_0080 | mission_swap | 20 (validation) | +0.359 | +0.261..+0.454 | nan | 0.019674265384674074 | 0.05587652325630188 |
| partial_distance_s0__iter_0080 | roadblock | 24 (preregistered) | +0.017 | -0.019..+0.056 | 0.6458 | -0.04012452363967896 | 0.0098585844039917 |
| partial_distance_s0__iter_0080 | roadblock | 19 (validation) | +0.219 | +0.088..+0.363 | nan | 0.1789150834083557 | 0.1181490659713745 |
| partial_distance_s1__iter_0080 | mission_swap | 24 (preregistered) | +0.096 | +0.025..+0.160 | 0.0720 | -0.05967588424682617 | 0.03346412181854248 |
| partial_distance_s1__iter_0080 | mission_swap | 20 (validation) | +0.712 | +0.520..+0.908 | nan | 0.25287010669708254 | 0.3485863208770752 |
| partial_distance_s1__iter_0080 | roadblock | 24 (preregistered) | +0.050 | +0.009..+0.092 | 0.0864 | 0.07411365509033203 | 0.09365437030792237 |
| partial_distance_s1__iter_0080 | roadblock | 20 (validation) | +0.591 | +0.338..+0.870 | nan | 0.3707563400268555 | 0.6653210639953613 |
| partial_semantic_s0__iter_0080 | mission_swap | 24 (preregistered) | +0.025 | -0.011..+0.061 | 0.4454 | 0.05395891070365906 | 0.016971325874328612 |
| partial_semantic_s0__iter_0080 | mission_swap | 20 (validation) | +0.261 | +0.108..+0.445 | nan | 0.1207216203212738 | 0.04202471375465393 |
| partial_semantic_s0__iter_0080 | roadblock | 24 (preregistered) | -0.010 | -0.047..+0.025 | 0.8160 | -0.04698753654956818 | 0.02775910496711731 |
| partial_semantic_s0__iter_0080 | roadblock | 20 (validation) | +0.252 | +0.077..+0.446 | nan | 0.3283425360918045 | 0.35570176541805265 |
| partial_semantic_s1__iter_0080 | mission_swap | 24 (preregistered) | +0.058 | +0.025..+0.091 | 0.0168 | -0.03707566261291504 | 0.004411387443542481 |
| partial_semantic_s1__iter_0080 | mission_swap | 20 (validation) | +0.308 | +0.153..+0.467 | nan | 0.12391715049743653 | 0.183712375164032 |
| partial_semantic_s1__iter_0080 | roadblock | 24 (preregistered) | +0.005 | -0.032..+0.042 | 0.8160 | 0.018277955055236817 | 0.005807411670684814 |
| partial_semantic_s1__iter_0080 | roadblock | 24 (validation) | +0.005 | -0.032..+0.042 | nan | 0.018277955055236817 | 0.005807411670684814 |

Clean action accuracy: partial_distance_s0__iter_0080: 0.670, partial_distance_s1__iter_0080: 0.677, partial_semantic_s0__iter_0080: 0.590, partial_semantic_s1__iter_0080: 0.650


### Corrected classifier

*Source: `results/representation_analysis_partial5_20261202T163716Z_c630cca/analysis_classifier_fix/summary.md`*

#### Held-out-run reward classifier (partial view)

5 distance + 5 semantic runs at iteration 80, layer 24, features h - h_base, leave-one-seed-out.

- run-balanced accuracy: **0.578** (chance 0.5); folds 0.80, 0.29, 0.98, 0.24, 0.57
- exact run-level permutation (252 assignments): p = 0.238 (smallest possible p = 0.004)
- raw activations: 0.537; stage control (iteration 8 vs final): 0.9866666666666667

Note: with 5 runs per reward the permutation test cannot go below p = 0.004.


### Shift-or-same tests and the visibility axis

*Source: `results/representation_analysis_partial5_20261202T163716Z_c630cca/analysis_reward_axis/summary.md`*

#### Shift or same solution? (partial view, 10 models)

Same-reward vs cross-reward pairs; p = exact run-level permutation (252 relabelings).

| test | same reward | cross reward | gap | p |
|---|---|---|---|---|
| 1 same top action | 0.776 | 0.795 | -0.019 | 0.952 |
| 1 action distributions (-JS) | -0.133 | -0.121 | -0.012 | 0.960 |
| 2 CKA layer 13 | 0.986 | 0.987 | -0.001 | 0.857 |
| 2 CKA layer 19 | 0.905 | 0.906 | -0.002 | 0.476 |
| 2 CKA layer 24 | 0.841 | 0.766 | +0.075 | 0.016 |
| 2 CKA layer 28 | 0.804 | 0.750 | +0.054 | 0.032 |
| 3 CKA layer 24, iteration 8 | 0.917 | 0.927 | -0.010 | 1.000 |
| 4 training-update cosine | 0.488 | 0.470 | +0.018 | 0.222 |
| 5 CKA inside the decision subspace | 0.864 | 0.866 | -0.002 | 0.381 |
| 5 CKA outside the decision subspace | 0.832 | 0.755 | +0.077 | 0.016 |
| 6 CKA within target-visible states (n=348) | 0.866 | 0.865 | +0.000 | 0.365 |
| 6 CKA within target-out of view states (n=132) | 0.638 | 0.648 | -0.010 | 0.516 |

Share of layer-24 variance on the 'target visible vs out of view' axis: base 0.24; iteration 8 distance 0.26 / semantic 0.27; iteration 80 distance **0.55** / semantic **0.31** (Mann-Whitney p = 0.016).

Per model (iteration 80): distance_s0 0.63, distance_s1 0.35, distance_s2 0.66, distance_s3 0.60, distance_s4 0.50, semantic_s0 0.20, semantic_s1 0.32, semantic_s2 0.27, semantic_s3 0.47, semantic_s4 0.28

| removed from every model (layer 24) | gap | p |
|---|---|---|
| target visible vs out of view | +0.002 | 0.310 |
| largest principal component (control) | +0.160 | 0.016 |
| front cell holds a target (control) | +0.034 | 0.016 |
| route blocked (control) | +0.021 | 0.063 |

Decision subspace = 12 pooled ridge directions predicting the 4 action preferences; it holds 9.1% of the layer-24 variance.


### Transfer of probes and readouts between models

*Source: `results/representation_analysis_partial5_20261202T163716Z_c630cca/analysis_transfer/summary.md`*

#### Representation-level transfer (partial view, layer 24)

Reader A's probes / action readout applied to source B's states rotated into A's space; scores relative to A on its own states (1.0 = no loss).

| readout | same reward | cross reward | gap | p |
|---|---|---|---|---|
| all concepts (mean) | 0.959 | 0.955 | +0.004 | 0.071 |
| decision readout | 0.834 | 0.832 | +0.003 | 0.429 |
| concept: target_color | 0.899 | 0.897 | +0.002 | 0.357 |
| concept: target_type | 0.950 | 0.946 | +0.005 | 0.087 |
| concept: target_direction | 0.958 | 0.955 | +0.003 | 0.183 |
| concept: ready_distance_bucket | 0.963 | 0.961 | +0.002 | 0.302 |
| concept: route_blocked | 0.982 | 0.974 | +0.008 | 0.040 |
| concept: unique_optimal_action | 0.964 | 0.962 | +0.002 | 0.230 |
| concept: target_visible | 0.995 | 0.990 | +0.005 | 0.063 |


<a id="d11"></a>

## D11. Partial view, first analysis with 3 vs 3 runs (replaced by D10)

*Source: `results/representation_analysis_partial_20261201T185738Z_c630cca/report/REPORT.md`*

> **Read this first:** kept for completeness. It suggested an effect, which is why we trained two more seeds per reward. Use D10.

#### Partial-view representation analysis

3 distance + 3 semantic GRPO runs on the partial text view (4-step history), probed at the decision token.

**Answer: no reliable reward-specific mark** (CKA excess +0.1269 [+0.1147, +0.1383]; held-out-run classifier 0.80, p = 0.20).


#### Behavior (partial view)

250 held-out rooms (seeds 1000-1249), greedy, partial prompt with 4-step history.

| model | success | 95% CI | parse fail/step |
|---|---|---|---|
| base | 0.768 | 0.712-0.816 | 0.0007 |
| partial_distance_s0__iter_0008 | 0.776 | 0.720-0.823 | 0.0918 |
| partial_distance_s0__iter_0080 | 0.936 | 0.899-0.960 | 0.0415 |
| partial_distance_s1__iter_0008 | 0.832 | 0.781-0.873 | 0.0000 |
| partial_distance_s1__iter_0080 | 0.852 | 0.803-0.891 | 0.0941 |
| partial_distance_s2__iter_0008 | 0.808 | 0.755-0.852 | 0.0249 |
| partial_distance_s2__iter_0080 | 0.900 | 0.857-0.931 | 0.0437 |
| partial_semantic_s0__iter_0008 | 0.900 | 0.857-0.931 | 0.0059 |
| partial_semantic_s0__iter_0080 | 0.892 | 0.847-0.925 | 0.2381 |
| partial_semantic_s1__iter_0008 | 0.796 | 0.742-0.841 | 0.0337 |
| partial_semantic_s1__iter_0080 | 0.836 | 0.785-0.877 | 0.1162 |
| partial_semantic_s2__iter_0008 | 0.704 | 0.645-0.757 | 0.0255 |
| partial_semantic_s2__iter_0080 | 0.916 | 0.875-0.944 | 0.0374 |

- distance @ 80: mean success 0.896 (seeds: 0.94, 0.85, 0.90)

- semantic @ 80: mean success 0.881 (seeds: 0.89, 0.84, 0.92)


#### Global similarity (partial view)

Balanced final-test rows (480), final iteration 80, 3 distance + 3 semantic runs.

| layer | cross-reward CKA | same-reward CKA | excess dissimilarity | base vs trained CKA |
|---|---|---|---|---|
| 13 | 0.9855 | 0.9843 | -0.0012 | 0.9899 |
| 19 | 0.9156 | 0.9270 | +0.0114 | 0.7664 |
| 24 | 0.7265 | 0.8533 | +0.1268 | 0.7088 |
| 28 | 0.6876 | 0.8037 | +0.1161 | 0.6739 |

- layer-24 excess, family bootstrap: +0.1269 [+0.1147, +0.1383]
- self-CKA control: 1.000000


#### Held-out-run reward classifier (partial view)

3 distance + 3 semantic runs at iteration 80, layer 24, features h - h_base, leave-one-seed-out.

- run-balanced accuracy: **0.801** (chance 0.5); folds 0.92, 0.50, 0.98
- exact run-level permutation (20 assignments): p = 0.200 (smallest possible p = 0.050)
- raw activations: 0.801; stage control (iteration 8 vs final): 0.9170138888888889

Note: with 3 runs per reward the permutation test cannot go below p = 0.05.


#### Concept probes (partial view)

Logistic probes at layer 24 (train 1440 / val 480 / test 480), iteration 80.

| label | base | distance (3 seeds) | semantic (3 seeds) | per-seed distance - semantic | consistent sign |
|---|---|---|---|---|---|
| target_color | 0.653 | 0.689 | 0.656 | +0.040, +0.010, +0.047 | yes |
| target_type | 0.867 | 0.875 | 0.853 | +0.013, +0.031, +0.023 | yes |
| target_direction | 0.879 | 0.848 | 0.866 | -0.040, -0.010, -0.005 | yes |
| ready_distance_bucket | 0.810 | 0.784 | 0.782 | -0.026, +0.003, +0.030 | no |
| route_blocked | 0.844 | 0.828 | 0.838 | -0.025, -0.020, +0.016 | no |
| unique_optimal_action | 0.870 | 0.869 | 0.874 | -0.005, +0.005, -0.016 | no |
| target_visible | 0.995 | 0.998 | 0.999 | +0.000, -0.003, +0.000 | no |


#### Controlled edits (partial view)

Activation change ||h_edit - h_orig|| / sqrt(3584), layer 24. Invisible edits leave the prompt identical, so their change is exactly 0 by construction (a check, not a finding).

| edit (visible only) | base | distance (3 seeds) | semantic (3 seeds) | distance - semantic, per seed |
|---|---|---|---|---|
| mission_swap | 0.663 | 0.940 | 0.938 | -0.107, +0.351, -0.238 |
| target_move | 0.890 | 1.081 | 1.131 | -0.157, +0.328, -0.324 |
| guaranteed_roadblock | 0.534 | 0.583 | 0.662 | -0.232, +0.212, -0.217 |
| harmless_distractor_move | 0.392 | 0.344 | 0.408 | -0.111, +0.067, -0.147 |
| distractor_recolor | 0.128 | 0.128 | 0.143 | -0.017, +0.022, -0.051 |

- invisible edits: max |change| = 0.1429348886013031 (expected 0)


#### Activation patching

Whole-residual patching of the last prompt token (200 pairs; 60/20/20 per type). Same-prompt control max |effect| = 0.0 (passes < 1e-4: True).

| model | pair type | layer | mean effect (log-odds toward source answer) | 95% CI | q (BH) | random-vector ctrl | unrelated-source ctrl |
|---|---|---|---|---|---|---|---|
| partial_distance_s0__iter_0080 | mission_swap | 24 (preregistered) | -0.007 | -0.042..+0.026 | 0.8160 | -0.08764764070510864 | 0.0040474474430084225 |
| partial_distance_s0__iter_0080 | mission_swap | 20 (validation) | +0.359 | +0.261..+0.454 | nan | 0.019674265384674074 | 0.05587652325630188 |
| partial_distance_s0__iter_0080 | roadblock | 24 (preregistered) | +0.017 | -0.019..+0.056 | 0.6458 | -0.04012452363967896 | 0.0098585844039917 |
| partial_distance_s0__iter_0080 | roadblock | 19 (validation) | +0.219 | +0.088..+0.363 | nan | 0.1789150834083557 | 0.1181490659713745 |
| partial_distance_s1__iter_0080 | mission_swap | 24 (preregistered) | +0.096 | +0.025..+0.160 | 0.0720 | -0.05967588424682617 | 0.03346412181854248 |
| partial_distance_s1__iter_0080 | mission_swap | 20 (validation) | +0.712 | +0.520..+0.908 | nan | 0.25287010669708254 | 0.3485863208770752 |
| partial_distance_s1__iter_0080 | roadblock | 24 (preregistered) | +0.050 | +0.009..+0.092 | 0.0864 | 0.07411365509033203 | 0.09365437030792237 |
| partial_distance_s1__iter_0080 | roadblock | 20 (validation) | +0.591 | +0.338..+0.870 | nan | 0.3707563400268555 | 0.6653210639953613 |
| partial_semantic_s0__iter_0080 | mission_swap | 24 (preregistered) | +0.025 | -0.011..+0.061 | 0.4454 | 0.05395891070365906 | 0.016971325874328612 |
| partial_semantic_s0__iter_0080 | mission_swap | 20 (validation) | +0.261 | +0.108..+0.445 | nan | 0.1207216203212738 | 0.04202471375465393 |
| partial_semantic_s0__iter_0080 | roadblock | 24 (preregistered) | -0.010 | -0.047..+0.025 | 0.8160 | -0.04698753654956818 | 0.02775910496711731 |
| partial_semantic_s0__iter_0080 | roadblock | 20 (validation) | +0.252 | +0.077..+0.446 | nan | 0.3283425360918045 | 0.35570176541805265 |
| partial_semantic_s1__iter_0080 | mission_swap | 24 (preregistered) | +0.058 | +0.025..+0.091 | 0.0168 | -0.03707566261291504 | 0.004411387443542481 |
| partial_semantic_s1__iter_0080 | mission_swap | 20 (validation) | +0.308 | +0.153..+0.467 | nan | 0.12391715049743653 | 0.183712375164032 |
| partial_semantic_s1__iter_0080 | roadblock | 24 (preregistered) | +0.005 | -0.032..+0.042 | 0.8160 | 0.018277955055236817 | 0.005807411670684814 |
| partial_semantic_s1__iter_0080 | roadblock | 24 (validation) | +0.005 | -0.032..+0.042 | nan | 0.018277955055236817 | 0.005807411670684814 |

Clean action accuracy: partial_distance_s0__iter_0080: 0.670, partial_distance_s1__iter_0080: 0.677, partial_semantic_s0__iter_0080: 0.590, partial_semantic_s1__iter_0080: 0.650


<a id="d12"></a>

## D12. Over training: every checkpoint from iteration 1 to 80, both views

*Source: `results/representation_timecourse_20261203/analysis/summary.md`*

> **Read this first:** gap = same-reward CKA minus cross-reward CKA at layer 24. NN = share of runs whose nearest neighbour has the same reward (chance 4/9). drift = CKA to the base model. D / S = distance / semantic. In the full view, the rows from iteration 48 on have fewer semantic runs because some stopped early.

#### Representation comparisons over training

##### partial view

| iteration | runs | reward gap L24 (p) | gap L19 | NN same reward | drift D / S | to final D / S | visibility D / S | agree same / cross | success D / S |
|---|---|---|---|---|---|---|---|---|
| 1 | 5+5 | -0.002 (0.960) | -0.001 | 0.20 | 0.99 / 0.99 | 0.65 / 0.80 | 0.24 / 0.24 | 0.90 / 0.91 | 0.66 / 0.70 |
| 2 | 5+5 | -0.002 (0.913) | -0.002 | 0.10 | 0.98 / 0.97 | 0.67 / 0.81 | 0.24 / 0.24 | 0.81 / 0.80 | 0.67 / 0.66 |
| 4 | 5+5 | -0.005 (1.000) | -0.002 | 0.20 | 0.96 / 0.95 | 0.69 / 0.82 | 0.24 / 0.25 | 0.83 / 0.83 | 0.65 / 0.70 |
| 8 | 5+5 | -0.010 (1.000) | -0.003 | 0.10 | 0.93 / 0.93 | 0.72 / 0.83 | 0.26 / 0.27 | 0.82 / 0.82 | 0.74 / 0.72 |
| 12 | 5+5 | -0.008 (0.881) | -0.001 | 0.50 | 0.90 / 0.91 | 0.76 / 0.83 | 0.28 / 0.27 | 0.82 / 0.83 | 0.71 / 0.59 |
| 16 | 5+5 | -0.008 (0.825) | -0.003 | 0.40 | 0.86 / 0.88 | 0.80 / 0.85 | 0.30 / 0.29 | 0.78 / 0.80 | 0.76 / 0.61 |
| 24 | 5+5 | +0.012 (0.159) | -0.003 | 0.50 | 0.78 / 0.85 | 0.86 / 0.89 | 0.37 / 0.28 | 0.79 / 0.79 | 0.79 / 0.78 |
| 32 | 5+5 | +0.008 (0.278) | -0.008 | 0.20 | 0.73 / 0.81 | 0.85 / 0.89 | 0.42 / 0.30 | 0.77 / 0.78 | 0.81 / 0.77 |
| 48 | 5+5 | +0.065 (0.048) | -0.010 | 0.70 | 0.64 / 0.78 | 0.95 / 0.91 | 0.54 / 0.33 | 0.74 / 0.76 | 0.90 / 0.82 |
| 64 | 5+5 | +0.069 (0.032) | -0.002 | 0.60 | 0.63 / 0.75 | 0.97 / 0.92 | 0.56 / 0.33 | 0.76 / 0.78 | 0.89 / 0.85 |
| 80 | 5+5 | +0.075 (0.016) | -0.002 | 0.60 | 0.63 / 0.77 | 1.00 / 1.00 | 0.55 / 0.31 | 0.77 / 0.79 | 0.88 / 0.88 |

Phases (means over iterations in each bin):

- early (1-8): reward gap -0.005, NN same reward 0.15, drift D/S 0.96/0.96, visibility D/S 0.24/0.25
- middle (12-32): reward gap +0.001, NN same reward 0.40, drift D/S 0.82/0.86, visibility D/S 0.34/0.29
- late (48-80): reward gap +0.070, NN same reward 0.63, drift D/S 0.63/0.77, visibility D/S 0.55/0.32
- base model visibility share: 0.24

##### full view

| iteration | runs | reward gap L24 (p) | gap L19 | NN same reward | drift D / S | to final D / S | agree same / cross | success D / S |
|---|---|---|---|---|---|---|---|
| 1 | 5+5 | -0.002 (0.468) | -0.000 | 0.60 | 0.91 / 0.91 | 0.72 / 0.79 | 0.73 / 0.74 | 0.27 / 0.24 |
| 2 | 5+5 | -0.003 (0.587) | +0.002 | 0.40 | 0.88 / 0.90 | 0.72 / 0.81 | 0.72 / 0.74 | 0.33 / 0.24 |
| 4 | 5+5 | +0.002 (0.317) | +0.009 | 0.20 | 0.86 / 0.86 | 0.73 / 0.84 | 0.72 / 0.73 | 0.31 / 0.33 |
| 8 | 5+5 | -0.007 (0.889) | -0.002 | 0.10 | 0.84 / 0.84 | 0.76 / 0.87 | 0.71 / 0.72 | 0.55 / 0.53 |
| 12 | 5+5 | -0.009 (0.952) | -0.010 | 0.40 | 0.83 / 0.83 | 0.81 / 0.89 | 0.79 / 0.78 | 0.71 / 0.70 |
| 16 | 5+5 | -0.008 (0.833) | -0.005 | 0.20 | 0.77 / 0.81 | 0.86 / 0.90 | 0.82 / 0.80 | 0.72 / 0.74 |
| 24 | 5+5 | -0.013 (0.952) | -0.007 | 0.10 | 0.77 / 0.78 | 0.89 / 0.92 | 0.88 / 0.87 | 0.76 / 0.78 |
| 32 | 5+5 | -0.021 (1.000) | -0.010 | 0.30 | 0.73 / 0.75 | 0.90 / 0.93 | 0.87 / 0.88 | 0.79 / 0.82 |
| 48 | 5+4 | -0.014 (0.762) | -0.021 | 0.33 | 0.74 / 0.74 | 0.93 / 0.96 | 0.87 / 0.88 | 0.80 / 0.83 |
| 64 | 5+3 | -0.038 (1.000) | -0.004 | 0.25 | 0.69 / 0.75 | 0.94 / 0.98 | 0.78 / 0.83 | 0.84 / 0.87 |
| 80 | 5+2 | -0.024 (0.714) | +0.003 | 0.43 | 0.70 / 0.76 | 1.00 / 1.00 | 0.84 / 0.88 | 0.82 / 0.87 |

Phases (means over iterations in each bin):

- early (1-8): reward gap -0.002, NN same reward 0.33, drift D/S 0.87/0.88
- middle (12-32): reward gap -0.013, NN same reward 0.25, drift D/S 0.78/0.79
- late (48-80): reward gap -0.026, NN same reward 0.34, drift D/S 0.71/0.75



<a id="d13"></a>

## D13. Robustness of the partial-view effect, whole-episode behavior, weight space

*Source: `results/representation_conclusive_20261204/summary.md`*

#### Conclusive checks on the 5 vs 5 runs (no new training)

##### 1. Robustness of the visibility-axis effect (partial view)

| where | distance mean | semantic mean | difference | p (run-level) |
|---|---|---|---|---|
| layer 24, final-test states, iteration 80 | 0.551 | 0.309 | +0.241 | 0.016 |
| layer 24, train+val states, iteration 80 | 0.541 | 0.299 | +0.242 | 0.016 |
| layer 28, final-test states, iteration 80 | 0.576 | 0.353 | +0.223 | 0.032 |
| layer 28, train+val states, iteration 80 | 0.568 | 0.343 | +0.225 | 0.032 |
| layer 24, final-test states, iteration 48 | 0.535 | 0.325 | +0.210 | 0.040 |
| layer 24, final-test states, iteration 64 | 0.562 | 0.333 | +0.229 | 0.032 |

- leave-one-run-out: the axis share alone (train+val states) classifies the held-out run's reward correctly for **8/10** runs (distance_s0, distance_s1 WRONG, distance_s2, distance_s3, distance_s4, semantic_s0, semantic_s1, semantic_s2, semantic_s3 WRONG, semantic_s4)
- layer 28: CKA reward gap after removing the axis: +0.006 (p = 0.254); it was +0.054 (p = 0.032)

##### 2. Is it just 'distance runs changed more'? (partial view, layer 24)

Across 10 runs x 8 checkpoints (iterations 8-80): visibility share = a + b * drift + c * [distance reward].
- drift coefficient b = +0.984; reward coefficient c = **+0.042** (run-level permutation p = 0.032): the reward effect remains after accounting for how far each model moved from the base.
- matched drift: semantic runs end at drift 0.227 (1 - CKA to base) with visibility share 0.308; distance runs at their checkpoint with the same drift (iterations 24, 64, 16, 32, 24; drift 0.235) already have 0.392.


*Source: `results/representation_conclusive_20261204/ew/summary.md`*

#### Conclusive checks on the 5 vs 5 runs (no new training)

##### 3. Whole-episode behavior (250 held-out rooms per model, partial view, iteration 80)

| measure | distance (5 runs) | semantic (5 runs) | difference | p (run-level, two-sided) |
|---|---|---|---|---|
| success, target visible at start | 0.948 | 0.930 | +0.018 | 0.524 |
| success, target OUT of view at start | 0.829 | 0.829 | +0.000 | 1.000 |
| steps until the target is first seen (hidden start) | 1.712 | 1.625 | +0.086 | 0.770 |
| share of turns while the target is unseen | 0.975 | 0.952 | +0.022 | 0.365 |
| episode length when successful | 4.814 | 5.171 | -0.356 | 0.254 |

Rooms with the target out of view at the start: 95 of 250.

##### 4. Weight space: the LoRA updates themselves

dW = (alpha / r) * B A per module; inner products computed exactly through the rank-64 factors.

**partial view** (iteration 80): whole-model cosine of the updates, same reward 0.003 vs cross reward 0.043, gap -0.040 (p = 0.960).
- layers with a significant same-reward > cross-reward gap (p < 0.05, uncorrected, 28 layers): none
- update size ||dW||: distance 2.973 vs semantic 2.863 (difference +0.110, p = 0.389)
- per-layer gap (layer: gap): 0: -0.020, 1: -0.025, 2: -0.023, 3: -0.025, 4: -0.027, 5: -0.031, 6: -0.035, 7: -0.037, 8: -0.040, 9: -0.045, 10: -0.045, 11: -0.047, 12: -0.047, 13: -0.048, 14: -0.047, 15: -0.048, 16: -0.047, 17: -0.048, 18: -0.047, 19: -0.045, 20: -0.046, 21: -0.045, 22: -0.045, 23: -0.045, 24: -0.043, 25: -0.041, 26: -0.039, 27: -0.032

**full view** (iteration 32): whole-model cosine of the updates, same reward 0.002 vs cross reward 0.035, gap -0.032 (p = 0.913).
- layers with a significant same-reward > cross-reward gap (p < 0.05, uncorrected, 28 layers): none
- update size ||dW||: distance 2.583 vs semantic 2.254 (difference +0.329, p = 0.183)
- per-layer gap (layer: gap): 0: -0.022, 1: -0.024, 2: -0.029, 3: -0.029, 4: -0.030, 5: -0.032, 6: -0.035, 7: -0.035, 8: -0.035, 9: -0.038, 10: -0.038, 11: -0.039, 12: -0.039, 13: -0.039, 14: -0.039, 15: -0.039, 16: -0.039, 17: -0.038, 18: -0.035, 19: -0.031, 20: -0.031, 21: -0.030, 22: -0.029, 23: -0.028, 24: -0.025, 25: -0.024, 26: -0.023, 27: -0.021



<a id="d14"></a>

## D14. Mechanism checks

*Source: `results/representation_why_20261204/summary_amplify_levels.md`*

#### Why? Mechanism checks on the 5 vs 5 runs (no new training)

##### Why 1: is RL amplifying features the base model already has?

**partial view** (layer 24): share of the state-dependent change h - h_base inside the base model's top-k principal directions (a random k-dim subspace would hold k/3584):

| k | distance | semantic | random subspace |
|---|---|---|---|
| 8 | 0.407 | 0.351 | 0.002 |
| 32 | 0.580 | 0.519 | 0.009 |
| 128 | 0.719 | 0.685 | 0.036 |

Share of the change that is one constant shift (the same for every state): distance 0.54, semantic 0.54.

Visibility axis: cosine with the base model's own visibility axis: distance 0.48, semantic 0.73 (random directions: about 0.017). Visible-vs-unseen separation relative to the base model: distance x2.09, semantic x1.52.

**full view** (layer 24): share of the state-dependent change h - h_base inside the base model's top-k principal directions (a random k-dim subspace would hold k/3584):

| k | distance | semantic | random subspace |
|---|---|---|---|
| 8 | 0.407 | 0.328 | 0.002 |
| 32 | 0.608 | 0.543 | 0.009 |
| 128 | 0.756 | 0.715 | 0.036 |

Share of the change that is one constant shift (the same for every state): distance 0.59, semantic 0.63.

##### Why 3: weights -> activations -> decisions

Mean pairwise similarity of what training changed, for runs with different seeds and for runs with the same seed (same LoRA initialization and training rooms) but a different reward.

| view | level | different seeds | same seed, different reward |
|---|---|---|---|
| partial | weights (LoRA dW) | 0.003 | 0.205 |
| partial | activation change, layer 13 | 0.289 | 0.312 |
| partial | activation change, layer 19 | 0.533 | 0.531 |
| partial | activation change, layer 24 | 0.480 | 0.460 |
| partial | activation change, layer 28 | 0.510 | 0.498 |
| partial | action-preference change | 0.654 | 0.651 |
| partial | same top action | 0.783 | 0.814 |
| full | weights (LoRA dW) | 0.002 | 0.163 |
| full | activation change, layer 13 | 0.267 | 0.338 |
| full | activation change, layer 19 | 0.314 | 0.462 |
| full | activation change, layer 24 | 0.407 | 0.554 |
| full | activation change, layer 28 | 0.327 | 0.449 |
| full | action-preference change | 0.641 | 0.644 |
| full | same top action | 0.870 | 0.875 |


*Source: `results/representation_why_20261204/summary_signal.md`*

> **Read this first:** the 16 p-values are not corrected for multiple tests.

#### Why? Mechanism checks on the 5 vs 5 runs (no new training)

##### Why 2: does visibility explain more of the reward signal under the distance reward?

Training rollouts (every 4th iteration, 64 episodes each), replayed in MiniGrid. eta^2 = share of the variance explained by 'target in view or not'. p = exact run-level permutation (two-sided).

| phase | measure | distance (5) | semantic (5) | difference | p |
|---|---|---|---|---|---|
| all | visibility explains return-to-go (eta^2) | 0.017 | 0.033 | -0.016 | 0.175 |
| all | visibility explains the per-step reward (eta^2) | 0.044 | 0.053 | -0.009 | 0.341 |
| all | share of reward mass earned while the target is unseen | 0.082 | 0.010 | +0.073 | 0.008 |
| all | corr(advantage, share of the episode with the target in view) | 0.181 | 0.217 | -0.036 | 0.056 |
| early (1-8) | visibility explains return-to-go (eta^2) | 0.027 | 0.038 | -0.012 | 0.738 |
| early (1-8) | visibility explains the per-step reward (eta^2) | 0.017 | 0.028 | -0.012 | 0.159 |
| early (1-8) | share of reward mass earned while the target is unseen | 0.163 | 0.032 | +0.132 | 0.008 |
| early (1-8) | corr(advantage, share of the episode with the target in view) | 0.195 | 0.200 | -0.006 | 0.897 |
| middle (12-32) | visibility explains return-to-go (eta^2) | 0.023 | 0.061 | -0.038 | 0.040 |
| middle (12-32) | visibility explains the per-step reward (eta^2) | 0.041 | 0.058 | -0.016 | 0.183 |
| middle (12-32) | share of reward mass earned while the target is unseen | 0.072 | 0.010 | +0.062 | 0.008 |
| middle (12-32) | corr(advantage, share of the episode with the target in view) | 0.177 | 0.207 | -0.030 | 0.516 |
| late (36-80) | visibility explains return-to-go (eta^2) | 0.025 | 0.021 | +0.003 | 0.754 |
| late (36-80) | visibility explains the per-step reward (eta^2) | 0.051 | 0.058 | -0.006 | 0.675 |
| late (36-80) | share of reward mass earned while the target is unseen | 0.060 | 0.004 | +0.055 | 0.008 |
| late (36-80) | corr(advantage, share of the episode with the target in view) | 0.178 | 0.239 | -0.061 | 0.175 |

Steps with the target unseen: distance 0.20, semantic 0.21 of all training steps.



<a id="d15"></a>

## D15. Interventions: steering and stitching

*Source: `results/representation_analysis_steer_20261203/steer_partial_analyze/summary.md`*

#### Steering along the 'target visible vs out of view' axis (partial view, layer 24, every token)

alpha in units of the axis's own spread (sigma). Random = random direction, same size.

| direction | alpha | distance: top action changes | semantic: top action changes | distance KL | semantic KL | distance acc | semantic acc |
|---|---|---|---|---|---|---|---|
| random | -3.0 | 0.033 | 0.026 | 0.042 | 0.044 | 0.627 | 0.582 |
| random | -1.5 | 0.012 | 0.015 | 0.008 | 0.010 | 0.623 | 0.586 |
| random | +1.5 | 0.014 | 0.022 | 0.013 | 0.007 | 0.608 | 0.598 |
| random | +3.0 | 0.035 | 0.043 | 0.071 | 0.034 | 0.595 | 0.600 |
| visibility | -3.0 | 0.139 | 0.224 | 0.720 | 1.170 | 0.544 | 0.527 |
| visibility | -1.5 | 0.071 | 0.068 | 0.203 | 0.155 | 0.577 | 0.578 |
| visibility | +1.5 | 0.042 | 0.100 | 0.069 | 0.214 | 0.632 | 0.592 |
| visibility | +3.0 | 0.087 | 0.273 | 0.237 | 1.136 | 0.632 | 0.482 |

Clean accuracy vs optimal action: distance 0.613, semantic 0.594

Sensitivity to the visibility axis beyond random (top-action change rate, visibility - random, averaged over alphas): distance 0.061, semantic 0.139; difference -0.078, two-sided run-level permutation p = 0.190

Per model (visibility - random): distance_s0 +0.013, distance_s1 +0.096, distance_s2 +0.081, distance_s3 +0.033, distance_s4 +0.082, semantic_s0 +0.073, semantic_s1 +0.073, semantic_s2 +0.197, semantic_s3 +0.052, semantic_s4 +0.302


### Stitching, partial view

*Source: `results/representation_analysis_stitch_20261203b/stitch_partial_analyze/summary.md`*

> **Read this first:** this test has no power. The "transfer" rates mostly count pairs whose answers already agreed before the swap; see the table after it.

#### Cross-model stitching

Donor's decision-point state (prompt B) -> rotation + scale -> recipient reading prompt A. Effect = change in log-odds toward B's answer; transfer = recipient's top action becomes B's answer.

| layer | self | same reward | cross reward | same, unmapped | cross, unmapped |
|---|---|---|---|---|---|
| 19 | 0.124 (+0.19) | 0.125 (+0.17) | 0.124 (+0.17) | - | - |
| 24 | 0.123 (+0.04) | 0.124 (+0.03) | 0.124 (+0.04) | 0.124 (+0.02) | 0.124 (+0.02) |

Cells: transfer rate (mean log-odds effect).

- layer 19: transfer relative to self-swap: same reward 1.002, cross reward 0.999, gap +0.003, run-level permutation p = 0.119 (252 relabelings)
- layer 24: transfer relative to self-swap: same reward 1.004, cross reward 1.001, gap +0.003, run-level permutation p = 0.063 (252 relabelings)

Map quality on held-out balanced states (R^2): layer 19: mapped 0.833 vs unmapped -0.979, layer 24: mapped 0.731 vs unmapped -1.639

Only swaps where the model's answer did *not* already match the donor's:

| condition | layer | swaps | answer became the donor's | rate |
|---|---|---|---|---|
| cross_reward | 19 | 8765 | 13 | 0.0015 |
| cross_reward | 24 | 8765 | 5 | 0.0006 |
| cross_reward_unmapped | 24 | 8765 | 7 | 0.0008 |
| same_reward | 19 | 7012 | 14 | 0.0020 |
| same_reward | 24 | 7012 | 5 | 0.0007 |
| same_reward_unmapped | 24 | 7012 | 5 | 0.0007 |
| self | 19 | 1753 | 3 | 0.0017 |
| self | 24 | 1753 | 1 | 0.0006 |


### Stitching, full view

*Source: `results/representation_analysis_stitch_20261203b/stitch_full_analyze/summary.md`*

> **Read this first:** this test has no power. The "transfer" rates mostly count pairs whose answers already agreed before the swap; see the table after it.

#### Cross-model stitching

Donor's decision-point state (prompt B) -> rotation + scale -> recipient reading prompt A. Effect = change in log-odds toward B's answer; transfer = recipient's top action becomes B's answer.

| layer | self | same reward | cross reward | same, unmapped | cross, unmapped |
|---|---|---|---|---|---|
| 19 | 0.068 (+0.14) | 0.067 (+0.12) | 0.067 (+0.12) | - | - |
| 24 | 0.066 (+0.06) | 0.066 (+0.07) | 0.066 (+0.07) | 0.066 (+0.07) | 0.066 (+0.07) |

Cells: transfer rate (mean log-odds effect).

- layer 19: transfer relative to self-swap: same reward 0.990, cross reward 0.991, gap -0.000, run-level permutation p = 0.603 (252 relabelings)
- layer 24: transfer relative to self-swap: same reward 1.008, cross reward 1.011, gap -0.003, run-level permutation p = 0.810 (252 relabelings)

Map quality on held-out balanced states (R^2): layer 19: mapped 0.662 vs unmapped -2.501, layer 24: mapped 0.614 vs unmapped -6.662

Only swaps where the model's answer did *not* already match the donor's:

| condition | layer | swaps | answer became the donor's | rate |
|---|---|---|---|---|
| cross_reward | 19 | 9340 | 11 | 0.0012 |
| cross_reward | 24 | 9340 | 6 | 0.0006 |
| cross_reward_unmapped | 24 | 9340 | 1 | 0.0001 |
| same_reward | 19 | 7472 | 6 | 0.0008 |
| same_reward | 24 | 7472 | 3 | 0.0004 |
| same_reward_unmapped | 24 | 7472 | 0 | 0.0000 |
| self | 19 | 1868 | 3 | 0.0016 |
| self | 24 | 1868 | 0 | 0.0000 |


<a id="d16"></a>

## D16. Replayed games, hint removal, known-vs-used

*Source: `results/games_20261206/findings.md`*

> **Read this first:** "failures ended by malformed output" is the mean over runs (66%). Pooling all failed games gives 70%, the number quoted in the README and report. The spread over runs is large (0–100%).

#### What the replayed games show

| | full, untrained | full, after RL | partial, untrained | partial, after RL |
|---|---|---|---|---|
| success, all 250 rooms | 15% | 81% [79%, 83%] | 77% | 90% [87%, 92%] |
| success, route open (92 rooms, 5-11 actions) | 7% | 72% [68%, 77%] | 65% | 89% [85%, 93%] |
| success, route blocked (16 rooms, 5-11 actions) | 0% | 5% [2%, 8%] | 25% | 41% [31%, 51%] |
| successful games that are exactly optimal | 82% | 86% [84%, 89%] | 40% | 81% [74%, 88%] |
| failures ended by malformed output | 0% | 2% [-0%, 5%] | 2% | 66% [38%, 94%] |
| failures ending in an exact loop | 100% | 97% [95%, 99%] | 66% | 26% [3%, 49%] |

A memoryless greedy policy that fails must end in a loop, so in the full view (no history) that row is near 100% by design.

- full view: two trained models get the same result (solve or fail) in 93% of rooms (69% if independent); all 10 solve 68% of rooms, none solve 12%. Blocked rooms, distance - semantic success: +0.05 (p = 0.12).
- partial view: two trained models get the same result (solve or fail) in 92% of rooms (82% if independent); all 10 solve 73% of rooms, none solve 2%. Blocked rooms, distance - semantic success: -0.02 (p = 0.89).
- full view, training games after iteration 32: 7% of solvable rooms are blocked; groups of 8 with both successes and failures: 5% of open rooms, 11% of blocked rooms.
- partial view, training games after iteration 32: 7% of solvable rooms are blocked; groups of 8 with both successes and failures: 14% of open rooms, 49% of blocked rooms.


### Per model: success in open and blocked rooms, optimality, how failures end (250 rooms)

*solved optimally*: share of won games that used the fewest possible actions. Blocked rooms here are every solvable blocked room, not only those matched by distance.

| view | run | iteration | success | open rooms | blocked rooms | n blocked | solved optimally | failures ended by invalid output | first action optimal |
|---|---|---|---|---|---|---|---|---|---|
| full | base | 0 | 0.15 | 0.17 | 0.00 | 16 | 0.82 | 0.00 | 0.65 |
| full | branch_f0_distance_r0 | 12 | 0.63 | 0.68 | 0.00 | 16 | 0.89 | 0.00 | 0.78 |
| full | branch_f0_distance_r0 | 16 | 0.80 | 0.87 | 0.00 | 16 | 0.86 | 0.00 | 0.87 |
| full | branch_f0_distance_r0 | 24 | 0.76 | 0.82 | 0.12 | 16 | 0.83 | 0.00 | 0.84 |
| full | branch_f0_distance_r0 | 32 | 0.80 | 0.87 | 0.12 | 16 | 0.84 | 0.00 | 0.83 |
| full | branch_f0_distance_r0 | 40 | 0.82 | 0.88 | 0.06 | 16 | 0.87 | 0.00 | 0.88 |
| full | branch_f0_distance_r1 | 12 | 0.62 | 0.67 | 0.06 | 16 | 0.85 | 0.00 | 0.76 |
| full | branch_f0_distance_r1 | 16 | 0.61 | 0.67 | 0.00 | 16 | 0.88 | 0.00 | 0.77 |
| full | branch_f0_distance_r1 | 24 | 0.63 | 0.68 | 0.06 | 16 | 0.91 | 0.00 | 0.78 |
| full | branch_f0_distance_r1 | 32 | 0.83 | 0.90 | 0.06 | 16 | 0.87 | 0.00 | 0.88 |
| full | branch_f0_distance_r1 | 40 | 0.84 | 0.90 | 0.06 | 16 | 0.90 | 0.00 | 0.89 |
| full | branch_f0_semantic_r0 | 12 | 0.66 | 0.72 | 0.00 | 16 | 0.86 | 0.00 | 0.77 |
| full | branch_f0_semantic_r0 | 16 | 0.80 | 0.87 | 0.06 | 16 | 0.89 | 0.00 | 0.87 |
| full | branch_f0_semantic_r0 | 24 | 0.84 | 0.91 | 0.12 | 16 | 0.87 | 0.00 | 0.89 |
| full | branch_f0_semantic_r0 | 32 | 0.81 | 0.87 | 0.06 | 16 | 0.88 | 0.10 | 0.86 |
| full | branch_f0_semantic_r0 | 40 | 0.78 | 0.84 | 0.06 | 16 | 0.88 | 0.14 | 0.85 |
| full | branch_f0_semantic_r1 | 12 | 0.64 | 0.69 | 0.00 | 16 | 0.85 | 0.00 | 0.76 |
| full | branch_f0_semantic_r1 | 16 | 0.74 | 0.80 | 0.00 | 16 | 0.85 | 0.00 | 0.80 |
| full | branch_f0_semantic_r1 | 24 | 0.76 | 0.83 | 0.00 | 16 | 0.85 | 0.14 | 0.85 |
| full | branch_f0_semantic_r1 | 32 | 0.83 | 0.90 | 0.06 | 16 | 0.88 | 0.02 | 0.88 |
| full | branch_f0_semantic_r1 | 40 | 0.82 | 0.89 | 0.06 | 16 | 0.88 | 0.09 | 0.87 |
| full | branch_f0_sparse_r0 | 12 | 0.64 | 0.69 | 0.00 | 16 | 0.86 | 0.00 | 0.77 |
| full | branch_f0_sparse_r0 | 16 | 0.76 | 0.82 | 0.00 | 16 | 0.87 | 0.00 | 0.86 |
| full | branch_f0_sparse_r0 | 24 | 0.78 | 0.84 | 0.00 | 16 | 0.89 | 0.02 | 0.88 |
| full | branch_f0_sparse_r0 | 32 | 0.85 | 0.92 | 0.06 | 16 | 0.88 | 0.00 | 0.89 |
| full | branch_f0_sparse_r0 | 40 | 0.85 | 0.91 | 0.19 | 16 | 0.85 | 0.00 | 0.87 |
| full | branch_f0_sparse_r1 | 12 | 0.63 | 0.69 | 0.00 | 16 | 0.85 | 0.00 | 0.76 |
| full | branch_f0_sparse_r1 | 16 | 0.76 | 0.83 | 0.06 | 16 | 0.80 | 0.00 | 0.81 |
| full | branch_f0_sparse_r1 | 24 | 0.88 | 0.93 | 0.25 | 16 | 0.82 | 0.00 | 0.86 |
| full | branch_f0_sparse_r1 | 32 | 0.84 | 0.91 | 0.06 | 16 | 0.89 | 0.00 | 0.89 |
| full | branch_f0_sparse_r1 | 40 | 0.84 | 0.91 | 0.06 | 16 | 0.87 | 0.03 | 0.88 |
| full | branch_f1_distance_r0 | 12 | 0.85 | 0.91 | 0.19 | 16 | 0.82 | 0.00 | 0.85 |
| full | branch_f1_distance_r0 | 16 | 0.85 | 0.92 | 0.06 | 16 | 0.84 | 0.00 | 0.86 |
| full | branch_f1_distance_r0 | 24 | 0.57 | 0.62 | 0.00 | 16 | 0.85 | 0.39 | 0.78 |
| full | branch_f1_distance_r0 | 32 | 0.81 | 0.87 | 0.06 | 16 | 0.88 | 0.00 | 0.88 |
| full | branch_f1_distance_r0 | 40 | 0.82 | 0.89 | 0.06 | 16 | 0.86 | 0.00 | 0.87 |
| full | branch_f1_distance_r1 | 12 | 0.81 | 0.88 | 0.00 | 16 | 0.85 | 0.00 | 0.85 |
| full | branch_f1_distance_r1 | 16 | 0.82 | 0.89 | 0.06 | 16 | 0.89 | 0.00 | 0.88 |
| full | branch_f1_distance_r1 | 24 | 0.84 | 0.91 | 0.06 | 16 | 0.88 | 0.00 | 0.88 |
| full | branch_f1_distance_r1 | 32 | 0.83 | 0.90 | 0.06 | 16 | 0.86 | 0.05 | 0.87 |
| full | branch_f1_distance_r1 | 40 | 0.82 | 0.89 | 0.06 | 16 | 0.86 | 0.00 | 0.88 |
| full | branch_f1_semantic_r0 | 12 | 0.80 | 0.87 | 0.00 | 16 | 0.86 | 0.00 | 0.87 |
| full | branch_f1_semantic_r0 | 16 | 0.81 | 0.88 | 0.06 | 16 | 0.89 | 0.02 | 0.86 |
| full | branch_f1_semantic_r0 | 24 | 0.85 | 0.92 | 0.12 | 16 | 0.89 | 0.00 | 0.88 |
| full | branch_f1_semantic_r0 | 32 | 0.84 | 0.90 | 0.19 | 16 | 0.86 | 0.00 | 0.87 |
| full | branch_f1_semantic_r0 | 40 | 0.87 | 0.93 | 0.25 | 16 | 0.83 | 0.00 | 0.88 |
| full | branch_f1_semantic_r1 | 12 | 0.80 | 0.87 | 0.00 | 16 | 0.86 | 0.02 | 0.87 |
| full | branch_f1_semantic_r1 | 16 | 0.82 | 0.88 | 0.06 | 16 | 0.89 | 0.02 | 0.88 |
| full | branch_f1_semantic_r1 | 24 | 0.69 | 0.75 | 0.06 | 16 | 0.89 | 0.58 | 0.84 |
| full | branch_f1_semantic_r1 | 32 | 0.84 | 0.91 | 0.06 | 16 | 0.85 | 0.00 | 0.88 |
| full | branch_f1_semantic_r1 | 40 | 0.83 | 0.90 | 0.06 | 16 | 0.84 | 0.00 | 0.85 |
| full | branch_f1_sparse_r0 | 12 | 0.82 | 0.89 | 0.06 | 16 | 0.84 | 0.00 | 0.86 |
| full | branch_f1_sparse_r0 | 16 | 0.83 | 0.90 | 0.06 | 16 | 0.86 | 0.00 | 0.87 |
| full | branch_f1_sparse_r0 | 24 | 0.80 | 0.87 | 0.06 | 16 | 0.88 | 0.04 | 0.88 |
| full | branch_f1_sparse_r0 | 32 | 0.79 | 0.85 | 0.12 | 16 | 0.87 | 0.04 | 0.86 |
| full | branch_f1_sparse_r0 | 40 | 0.84 | 0.90 | 0.19 | 16 | 0.81 | 0.10 | 0.85 |
| full | branch_f1_sparse_r1 | 12 | 0.80 | 0.87 | 0.06 | 16 | 0.84 | 0.08 | 0.85 |
| full | branch_f1_sparse_r1 | 16 | 0.77 | 0.83 | 0.12 | 16 | 0.85 | 0.19 | 0.85 |
| full | branch_f1_sparse_r1 | 24 | 0.83 | 0.90 | 0.12 | 16 | 0.82 | 0.00 | 0.86 |
| full | branch_f1_sparse_r1 | 32 | 0.79 | 0.85 | 0.06 | 16 | 0.88 | 0.00 | 0.88 |
| full | branch_f1_sparse_r1 | 40 | 0.82 | 0.89 | 0.06 | 16 | 0.87 | 0.05 | 0.88 |
| full | distance | 32 | 0.79 | 0.86 | 0.06 | 16 | 0.82 | 0.00 | 0.81 |
| full | distance_seed1 | 32 | 0.76 | 0.83 | 0.06 | 16 | 0.93 | 0.00 | 0.90 |
| full | distance_seed2 | 32 | 0.84 | 0.90 | 0.12 | 16 | 0.86 | 0.05 | 0.88 |
| full | distance_seed3 | 32 | 0.80 | 0.87 | 0.06 | 16 | 0.84 | 0.08 | 0.86 |
| full | distance_seed4 | 32 | 0.80 | 0.87 | 0.06 | 16 | 0.87 | 0.00 | 0.88 |
| full | semantic | 32 | 0.84 | 0.91 | 0.00 | 16 | 0.83 | 0.00 | 0.83 |
| full | semantic_seed1 | 32 | 0.76 | 0.83 | 0.00 | 16 | 0.85 | 0.02 | 0.85 |
| full | semantic_seed2 | 32 | 0.85 | 0.92 | 0.06 | 16 | 0.87 | 0.00 | 0.88 |
| full | semantic_seed3 | 32 | 0.83 | 0.90 | 0.00 | 16 | 0.88 | 0.07 | 0.88 |
| full | semantic_seed4 | 32 | 0.81 | 0.88 | 0.06 | 16 | 0.88 | 0.00 | 0.88 |
| full | warm_f0 | 4 | 0.32 | 0.35 | 0.00 | 16 | 0.88 | 0.00 | 0.66 |
| full | warm_f0 | 8 | 0.52 | 0.57 | 0.00 | 16 | 0.82 | 0.00 | 0.72 |
| full | warm_f1 | 4 | 0.73 | 0.79 | 0.06 | 16 | 0.75 | 0.00 | 0.80 |
| full | warm_f1 | 8 | 0.76 | 0.83 | 0.06 | 16 | 0.84 | 0.00 | 0.84 |
| partial | base | 0 | 0.77 | 0.82 | 0.25 | 16 | 0.40 | 0.02 | 0.60 |
| partial | partial_distance_s0 | 8 | 0.78 | 0.84 | 0.12 | 16 | 0.58 | 0.85 | 0.64 |
| partial | partial_distance_s0 | 80 | 0.94 | 0.98 | 0.56 | 16 | 0.82 | 0.88 | 0.84 |
| partial | partial_distance_s1 | 8 | 0.84 | 0.90 | 0.12 | 16 | 0.54 | 0.00 | 0.77 |
| partial | partial_distance_s1 | 80 | 0.85 | 0.91 | 0.19 | 16 | 0.89 | 1.00 | 0.85 |
| partial | partial_distance_s2 | 8 | 0.82 | 0.87 | 0.25 | 16 | 0.56 | 0.38 | 0.63 |
| partial | partial_distance_s2 | 80 | 0.90 | 0.96 | 0.31 | 16 | 0.86 | 0.64 | 0.86 |
| partial | partial_distance_s3 | 8 | 0.86 | 0.92 | 0.25 | 16 | 0.62 | 0.35 | 0.76 |
| partial | partial_distance_s3 | 80 | 0.90 | 0.95 | 0.38 | 16 | 0.87 | 0.92 | 0.86 |
| partial | partial_distance_s4 | 8 | 0.68 | 0.73 | 0.06 | 16 | 0.51 | 0.40 | 0.58 |
| partial | partial_distance_s4 | 80 | 0.93 | 0.97 | 0.56 | 16 | 0.80 | 0.28 | 0.83 |
| partial | partial_semantic_s0 | 8 | 0.89 | 0.94 | 0.38 | 16 | 0.56 | 0.15 | 0.70 |
| partial | partial_semantic_s0 | 80 | 0.89 | 0.94 | 0.44 | 16 | 0.56 | 0.07 | 0.66 |
| partial | partial_semantic_s1 | 8 | 0.81 | 0.87 | 0.12 | 16 | 0.58 | 0.19 | 0.72 |
| partial | partial_semantic_s1 | 80 | 0.83 | 0.89 | 0.19 | 16 | 0.86 | 1.00 | 0.79 |
| partial | partial_semantic_s2 | 8 | 0.70 | 0.76 | 0.12 | 16 | 0.68 | 0.19 | 0.72 |
| partial | partial_semantic_s2 | 80 | 0.91 | 0.96 | 0.50 | 16 | 0.82 | 0.86 | 0.85 |
| partial | partial_semantic_s3 | 8 | 0.85 | 0.91 | 0.19 | 16 | 0.61 | 0.11 | 0.78 |
| partial | partial_semantic_s3 | 80 | 0.91 | 0.95 | 0.50 | 16 | 0.83 | 0.91 | 0.84 |
| partial | partial_semantic_s4 | 8 | 0.68 | 0.73 | 0.06 | 16 | 0.56 | 1.00 | 0.65 |
| partial | partial_semantic_s4 | 80 | 0.92 | 0.96 | 0.50 | 16 | 0.79 | 0.00 | 0.85 |

*Source: `results/hint_ablation_20261206/hints_full/findings.md`*

| prompt | model | first action optimal | reaches the target | when facing the target: PICKUP / MOVE_FORWARD | success |
|---|---|---|---|---|---|
| normal | untrained | 0.65 | 0.42 | 0.01 / 0.97 (n=3126) | 0.152 |
| normal | after RL | 0.87 | 0.82 | 0.99 / 0.01 (n=3471) | 0.809 |
| no_offsets | untrained | 0.46 | 0.17 | 0.01 / 0.99 (n=1205) | 0.064 |
| no_offsets | after RL | 0.48 | 0.29 | 1.00 / 0.00 (n=1276) | 0.288 |
| no_front | untrained | 0.63 | 0.42 | 0.00 / 0.89 (n=4458) | 0.004 |
| no_front | after RL | 0.86 | 0.76 | 0.00 / 1.00 (n=86333) | 0.004 |
| coords_only | untrained | 0.38 | 0.07 | 0.00 / 0.98 (n=621) | 0.000 |
| coords_only | after RL | 0.40 | 0.07 | 0.00 / 1.00 (n=7590) | 0.001 |

*Source: `results/know_vs_do_20261206/summary.md`*

##### Obstacles: is 'the route is blocked' in the representation, and does the policy act on it?

**full view**: 960 held-out states, 196 blocked; in 101 of those the straight-line action is wrong.

| | untrained | after RL (10 runs) |
|---|---|---|
| policy: right action, route open (similar distances) | 0.58 | 0.74 [0.71, 0.77] |
| policy: right action, straight line is wrong | 0.27 | 0.29 [0.23, 0.35] |
| policy: takes the straight-line action anyway | 0.68 | 0.66 [0.60, 0.72] |
| layer 13: 'blocked' readable, AUC at equal distance | 0.87 | 0.88 [0.87, 0.88] |
| layer 19: 'blocked' readable, AUC at equal distance | 0.86 | 0.90 [0.89, 0.91] |
| layer 24: 'blocked' readable, AUC at equal distance | 0.89 | 0.89 [0.89, 0.90] |
| layer 28: 'blocked' readable, AUC at equal distance | 0.90 | 0.89 [0.88, 0.90] |
| word patterns in the prompt (TF-IDF), same test | 0.80 | |

**partial view**: 960 held-out states, 196 blocked; in 101 of those the straight-line action is wrong.

| | untrained | after RL (10 runs) |
|---|---|---|
| policy: right action, route open (similar distances) | 0.41 | 0.63 [0.60, 0.66] |
| policy: right action, straight line is wrong | 0.13 | 0.16 [0.12, 0.20] |
| policy: takes the straight-line action anyway | 0.83 | 0.80 [0.76, 0.83] |
| layer 13: 'blocked' readable, AUC at equal distance | 0.83 | 0.83 [0.82, 0.83] |
| layer 19: 'blocked' readable, AUC at equal distance | 0.89 | 0.88 [0.88, 0.89] |
| layer 24: 'blocked' readable, AUC at equal distance | 0.89 | 0.87 [0.86, 0.89] |
| layer 28: 'blocked' readable, AUC at equal distance | 0.89 | 0.87 [0.85, 0.88] |
| word patterns in the prompt (TF-IDF), same test | 0.78 | |

##### Hints: is the answer in the representation without them? (full view)

Balanced accuracy of probes fitted and tested within one wording (5-fold over 300 rooms); chance is 0.25.

| concept | layer | model | all hints | coordinates only |
|---|---|---|---|---|
| target_direction | 19 | untrained | 0.53 | 0.31 |
| target_direction | 19 | after RL | 0.60 [0.57, 0.63] | 0.29 [0.27, 0.31] |
| target_direction | 24 | untrained | 0.69 | 0.38 |
| target_direction | 24 | after RL | 0.65 [0.63, 0.68] | 0.29 [0.28, 0.30] |
| unique_optimal_action | 19 | untrained | 0.61 | 0.34 |
| unique_optimal_action | 19 | after RL | 0.67 [0.64, 0.70] | 0.31 [0.29, 0.33] |
| unique_optimal_action | 24 | untrained | 0.72 | 0.37 |
| unique_optimal_action | 24 | after RL | 0.76 [0.75, 0.78] | 0.32 [0.31, 0.34] |



<a id="d17"></a>

## D17. Probe geometry: all tests

*drift* = cosine of a trained model's probe direction with the untrained model's. *overlap* = squared overlap of two concepts' probe subspaces. *angles* = cosine between two axes of one concept. p = exact run-level permutation, two-sided; corrected p = max-statistic correction within each family and layer. *split-half cos* = probes refitted on two disjoint halves of the rooms; below 1 even for an unchanged model, so the noise-corrected column divides it out.


### full view, iteration 32, 5 vs 5: layer 24

*Source: `results/probe_geometry_7b_fine/main/tests.json`*

| concept | guessing | untrained | old probe on trained models | refitted probe | split-half cos, untrained | split-half cos, trained | split-half cos, untrained to trained | **noise-corrected cos to untrained** | ... distance runs | ... semantic runs | cos between same-reward runs | cos between cross-reward runs | raw cos to untrained | p (same > cross) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dist | 0.000 | 0.708 | 0.496 | 0.710 | 0.354 | 0.449 | 0.183 | 0.459 | 0.454 | 0.464 | 0.329 | 0.345 | 0.309 | 0.651 |
| target_dir | 0.599 | 0.905 | 0.804 | 0.893 | 0.190 | 0.232 | 0.092 | 0.440 | 0.412 | 0.468 | 0.188 | 0.205 | 0.194 | 0.881 |
| front_match | 0.678 | 1.000 | 0.972 | 1.000 | 0.382 | 0.388 | 0.136 | 0.354 | 0.375 | 0.334 | 0.107 | 0.108 | 0.115 | 0.437 |
| n_targets | 0.739 | 0.878 | 0.796 | 0.885 | 0.171 | 0.235 | 0.125 | 0.623 | 0.607 | 0.638 | 0.320 | 0.329 | 0.348 | 0.579 |
| opt_action | 0.494 | 0.950 | 0.906 | 0.949 | 0.468 | 0.513 | 0.232 | 0.474 | 0.468 | 0.481 | 0.152 | 0.157 | 0.159 | 0.524 |
| facing | 0.511 | 0.997 | 0.731 | 0.992 | 0.457 | 0.500 | 0.236 | 0.495 | 0.472 | 0.517 | 0.227 | 0.240 | 0.239 | 0.706 |
| target_closer | 0.624 | 0.917 | 0.863 | 0.919 | 0.309 | 0.390 | 0.177 | 0.514 | 0.488 | 0.541 | 0.293 | 0.316 | 0.291 | 0.905 |
| target_type | 0.527 | 0.789 | 0.642 | 0.787 | 0.175 | 0.117 | 0.084 | 0.586 | 0.564 | 0.609 | 0.222 | 0.245 | 0.258 | 0.897 |
| target_color | 0.473 | 0.492 | 0.473 | 0.516 | 0.026 | 0.071 | 0.035 | 0.805 | 0.713 | 0.897 | 0.266 | 0.283 | 0.287 | 0.730 |

<details><summary>drift: 9 reward comparisons, smallest p = 0.548, smallest corrected p = 0.960</summary>

| comparison | distance | semantic | difference | p | corrected p |
|---|---|---|---|---|---|
| dist | 0.311 | 0.306 | 0.005 | 1.000 | 1.000 |
| target_dir | 0.187 | 0.201 | -0.015 | 0.595 | 0.968 |
| front_match | 0.124 | 0.106 | 0.018 | 0.548 | 0.960 |
| n_targets | 0.336 | 0.359 | -0.022 | 0.730 | 1.000 |
| opt_action | 0.161 | 0.157 | 0.004 | 0.976 | 1.000 |
| facing | 0.233 | 0.245 | -0.012 | 0.794 | 1.000 |
| target_closer | 0.290 | 0.291 | -0.001 | 0.976 | 1.000 |
| target_type | 0.265 | 0.251 | 0.014 | 0.762 | 1.000 |
| target_color | 0.281 | 0.293 | -0.012 | 0.810 | 1.000 |

</details>

<details><summary>overlap: 36 reward comparisons, smallest p = 0.087, smallest corrected p = 0.794</summary>

| comparison | distance | semantic | difference | p | corrected p |
|---|---|---|---|---|---|
| dist~target_dir | 0.018 | 0.027 | -0.009 | 0.151 | 0.984 |
| dist~front_match | 0.006 | 0.003 | 0.003 | 0.278 | 1.000 |
| dist~n_targets | 0.045 | 0.037 | 0.008 | 0.175 | 1.000 |
| dist~opt_action | 0.037 | 0.019 | 0.017 | 0.262 | 1.000 |
| dist~facing | 0.001 | 0.001 | -0.001 | 0.460 | 1.000 |
| dist~target_closer | 0.167 | 0.160 | 0.008 | 0.778 | 1.000 |
| dist~target_type | 0.002 | 0.002 | 0.000 | 0.944 | 1.000 |
| dist~target_color | 0.008 | 0.004 | 0.004 | 0.111 | 0.905 |
| target_dir~front_match | 0.002 | 0.001 | 0.001 | 0.468 | 1.000 |
| target_dir~n_targets | 0.002 | 0.002 | 0.000 | 1.000 | 1.000 |
| target_dir~opt_action | 0.060 | 0.066 | -0.005 | 0.667 | 1.000 |
| target_dir~facing | 0.002 | 0.002 | -0.000 | 0.508 | 1.000 |
| target_dir~target_closer | 0.008 | 0.007 | 0.001 | 0.802 | 1.000 |
| target_dir~target_type | 0.001 | 0.001 | -0.000 | 0.444 | 1.000 |
| target_dir~target_color | 0.003 | 0.004 | -0.001 | 0.278 | 1.000 |
| front_match~n_targets | 0.001 | 0.001 | -0.000 | 0.524 | 1.000 |
| front_match~opt_action | 0.098 | 0.101 | -0.004 | 0.857 | 1.000 |
| front_match~facing | 0.002 | 0.002 | -0.001 | 0.786 | 1.000 |
| front_match~target_closer | 0.007 | 0.003 | 0.003 | 0.341 | 1.000 |
| front_match~target_type | 0.001 | 0.001 | 0.000 | 0.635 | 1.000 |
| front_match~target_color | 0.001 | 0.001 | -0.000 | 0.294 | 1.000 |
| n_targets~opt_action | 0.003 | 0.001 | 0.001 | 0.317 | 1.000 |
| n_targets~facing | 0.002 | 0.002 | -0.000 | 0.706 | 1.000 |
| n_targets~target_closer | 0.029 | 0.025 | 0.004 | 0.413 | 1.000 |
| n_targets~target_type | 0.002 | 0.001 | 0.000 | 0.516 | 1.000 |
| n_targets~target_color | 0.020 | 0.013 | 0.008 | 0.238 | 1.000 |
| opt_action~facing | 0.002 | 0.003 | -0.001 | 0.341 | 1.000 |
| opt_action~target_closer | 0.029 | 0.009 | 0.019 | 0.095 | 0.960 |
| opt_action~target_type | 0.003 | 0.004 | -0.000 | 0.841 | 1.000 |
| opt_action~target_color | 0.006 | 0.003 | 0.003 | 0.095 | 0.794 |
| facing~target_closer | 0.001 | 0.001 | -0.000 | 0.532 | 1.000 |
| facing~target_type | 0.001 | 0.001 | 0.000 | 0.532 | 1.000 |
| facing~target_color | 0.002 | 0.004 | -0.002 | 0.127 | 0.952 |
| target_closer~target_type | 0.003 | 0.001 | 0.002 | 0.476 | 1.000 |
| target_closer~target_color | 0.007 | 0.003 | 0.004 | 0.214 | 1.000 |
| target_type~target_color | 0.011 | 0.004 | 0.007 | 0.087 | 0.984 |

</details>

<details><summary>angles: 54 reward comparisons, smallest p = 0.040, smallest corrected p = 0.603</summary>

| comparison | distance | semantic | difference | p | corrected p |
|---|---|---|---|---|---|
| target_dir: ahead\|behind vs left\|right | 0.010 | -0.002 | 0.012 | 0.421 | 1.000 |
| target_dir: ahead\|left vs behind\|right | 0.024 | 0.036 | -0.012 | 0.857 | 1.000 |
| target_dir: ahead\|right vs behind\|left | 0.043 | 0.055 | -0.012 | 0.476 | 1.000 |
| opt_action: TURN_LEFT\|TURN_RIGHT vs MOVE_FORWARD\|PICKUP | 0.016 | 0.015 | 0.001 | 0.921 | 1.000 |
| opt_action: TURN_LEFT\|MOVE_FORWARD vs TURN_RIGHT\|PICKUP | 0.005 | 0.004 | 0.001 | 0.810 | 1.000 |
| opt_action: TURN_LEFT\|PICKUP vs TURN_RIGHT\|MOVE_FORWARD | 0.018 | -0.005 | 0.023 | 0.040 | 0.603 |
| facing: east\|south vs west\|north | 0.200 | 0.143 | 0.056 | 0.048 | 0.690 |
| facing: east\|west vs south\|north | 0.065 | 0.051 | 0.014 | 0.500 | 1.000 |
| facing: east\|north vs south\|west | -0.137 | -0.105 | -0.032 | 0.151 | 1.000 |
| target_color: red\|green vs blue\|purple | 0.141 | 0.108 | 0.034 | 0.437 | 1.000 |
| target_color: red\|green vs blue\|yellow | 0.064 | 0.070 | -0.006 | 0.905 | 1.000 |
| target_color: red\|green vs blue\|grey | 0.054 | 0.054 | -0.000 | 1.000 | 1.000 |
| target_color: red\|green vs purple\|yellow | 0.048 | 0.057 | -0.009 | 0.881 | 1.000 |
| target_color: red\|green vs purple\|grey | 0.038 | 0.029 | 0.010 | 0.794 | 1.000 |
| target_color: red\|green vs yellow\|grey | -0.022 | -0.046 | 0.025 | 0.175 | 1.000 |
| target_color: red\|blue vs green\|purple | 0.175 | 0.204 | -0.029 | 0.627 | 1.000 |
| target_color: red\|blue vs green\|yellow | 0.072 | 0.090 | -0.018 | 0.889 | 1.000 |
| target_color: red\|blue vs green\|grey | 0.125 | 0.085 | 0.040 | 0.516 | 1.000 |
| target_color: red\|blue vs purple\|yellow | -0.042 | -0.045 | 0.004 | 1.000 | 1.000 |
| target_color: red\|blue vs purple\|grey | 0.016 | -0.048 | 0.064 | 0.476 | 1.000 |
| target_color: red\|blue vs yellow\|grey | -0.013 | 0.022 | -0.035 | 0.119 | 1.000 |
| target_color: red\|purple vs green\|blue | -0.046 | -0.023 | -0.024 | 0.349 | 1.000 |
| target_color: red\|purple vs green\|yellow | -0.014 | 0.018 | -0.032 | 0.302 | 1.000 |
| target_color: red\|purple vs green\|grey | 0.122 | 0.133 | -0.011 | 0.786 | 1.000 |
| target_color: red\|purple vs blue\|yellow | 0.030 | 0.057 | -0.027 | 0.159 | 1.000 |
| target_color: red\|purple vs blue\|grey | 0.132 | 0.104 | 0.028 | 0.706 | 1.000 |
| target_color: red\|purple vs yellow\|grey | 0.076 | 0.069 | 0.007 | 0.817 | 1.000 |
| target_color: red\|yellow vs green\|blue | -0.025 | -0.057 | 0.033 | 0.325 | 1.000 |
| target_color: red\|yellow vs green\|purple | -0.022 | -0.007 | -0.015 | 0.738 | 1.000 |
| target_color: red\|yellow vs green\|grey | 0.042 | 0.009 | 0.033 | 0.627 | 1.000 |
| target_color: red\|yellow vs blue\|purple | 0.040 | 0.078 | -0.037 | 0.175 | 1.000 |
| target_color: red\|yellow vs blue\|grey | 0.046 | 0.072 | -0.026 | 0.278 | 1.000 |
| target_color: red\|yellow vs purple\|grey | 0.079 | 0.014 | 0.065 | 0.778 | 1.000 |
| target_color: red\|grey vs green\|blue | -0.022 | -0.044 | 0.022 | 0.492 | 1.000 |
| target_color: red\|grey vs green\|purple | 0.123 | 0.044 | 0.080 | 0.254 | 1.000 |
| target_color: red\|grey vs green\|yellow | 0.047 | 0.040 | 0.007 | 0.873 | 1.000 |
| target_color: red\|grey vs blue\|purple | 0.218 | 0.205 | 0.013 | 0.849 | 1.000 |
| target_color: red\|grey vs blue\|yellow | 0.058 | 0.081 | -0.022 | 0.397 | 1.000 |
| target_color: red\|grey vs purple\|yellow | 0.006 | -0.023 | 0.029 | 0.690 | 1.000 |
| target_color: green\|blue vs purple\|yellow | -0.023 | -0.059 | 0.036 | 0.484 | 1.000 |
| target_color: green\|blue vs purple\|grey | 0.008 | 0.004 | 0.004 | 0.817 | 1.000 |
| target_color: green\|blue vs yellow\|grey | 0.041 | 0.066 | -0.024 | 0.603 | 1.000 |
| target_color: green\|purple vs blue\|yellow | -0.038 | -0.020 | -0.018 | 0.397 | 1.000 |
| target_color: green\|purple vs blue\|grey | 0.028 | -0.031 | 0.059 | 0.500 | 1.000 |
| target_color: green\|purple vs yellow\|grey | 0.053 | 0.068 | -0.015 | 0.643 | 1.000 |
| target_color: green\|yellow vs blue\|purple | -0.065 | -0.013 | -0.052 | 0.468 | 1.000 |
| target_color: green\|yellow vs blue\|grey | 0.053 | 0.026 | 0.027 | 0.317 | 1.000 |
| target_color: green\|yellow vs purple\|grey | 0.091 | 0.015 | 0.076 | 0.087 | 1.000 |
| target_color: green\|grey vs blue\|purple | 0.089 | 0.082 | 0.007 | 0.881 | 1.000 |
| target_color: green\|grey vs blue\|yellow | 0.023 | -0.006 | 0.029 | 0.151 | 1.000 |
| target_color: green\|grey vs purple\|yellow | -0.024 | -0.074 | 0.050 | 0.437 | 1.000 |
| target_color: blue\|purple vs yellow\|grey | 0.077 | 0.019 | 0.058 | 0.103 | 0.976 |
| target_color: blue\|yellow vs purple\|grey | 0.054 | 0.014 | 0.041 | 0.143 | 0.992 |
| target_color: blue\|grey vs purple\|yellow | -0.004 | 0.016 | -0.019 | 0.651 | 1.000 |

</details>


### full view, iteration 32, 5 vs 5: layer 28

*Source: `results/probe_geometry_7b_fine/main/tests.json`*

| concept | guessing | untrained | old probe on trained models | refitted probe | split-half cos, untrained | split-half cos, trained | split-half cos, untrained to trained | **noise-corrected cos to untrained** | ... distance runs | ... semantic runs | cos between same-reward runs | cos between cross-reward runs | raw cos to untrained | p (same > cross) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dist | 0.000 | 0.708 | 0.499 | 0.704 | 0.375 | 0.462 | 0.166 | 0.398 | 0.386 | 0.411 | 0.284 | 0.299 | 0.275 | 0.627 |
| target_dir | 0.599 | 0.898 | 0.802 | 0.888 | 0.194 | 0.237 | 0.077 | 0.360 | 0.344 | 0.375 | 0.160 | 0.166 | 0.174 | 0.563 |
| front_match | 0.678 | 1.000 | 0.951 | 1.000 | 0.401 | 0.448 | 0.131 | 0.312 | 0.316 | 0.309 | 0.088 | 0.084 | 0.093 | 0.302 |
| n_targets | 0.739 | 0.871 | 0.744 | 0.881 | 0.073 | 0.099 | 0.051 | 0.594 | 0.596 | 0.591 | 0.258 | 0.266 | 0.282 | 0.556 |
| opt_action | 0.494 | 0.951 | 0.891 | 0.947 | 0.263 | 0.297 | 0.096 | 0.347 | 0.349 | 0.344 | 0.126 | 0.127 | 0.125 | 0.437 |
| facing | 0.511 | 0.995 | 0.686 | 0.986 | 0.570 | 0.615 | 0.253 | 0.427 | 0.417 | 0.436 | 0.212 | 0.223 | 0.223 | 0.603 |
| target_closer | 0.624 | 0.902 | 0.838 | 0.917 | 0.350 | 0.410 | 0.165 | 0.436 | 0.424 | 0.449 | 0.224 | 0.237 | 0.249 | 0.627 |
| target_type | 0.527 | 0.767 | 0.639 | 0.772 | 0.171 | 0.126 | 0.073 | 0.499 | 0.499 | 0.498 | 0.196 | 0.209 | 0.202 | 0.635 |
| target_color | 0.473 | 0.551 | 0.508 | 0.589 | 0.108 | 0.196 | 0.108 | 0.746 | 0.720 | 0.773 | 0.270 | 0.280 | 0.279 | 0.548 |

<details><summary>drift: 9 reward comparisons, smallest p = 0.587, smallest corrected p = 0.968</summary>

| comparison | distance | semantic | difference | p | corrected p |
|---|---|---|---|---|---|
| dist | 0.270 | 0.280 | -0.010 | 0.897 | 1.000 |
| target_dir | 0.173 | 0.174 | -0.001 | 0.976 | 1.000 |
| front_match | 0.100 | 0.086 | 0.014 | 0.651 | 0.968 |
| n_targets | 0.289 | 0.275 | 0.014 | 0.825 | 1.000 |
| opt_action | 0.133 | 0.117 | 0.016 | 0.794 | 0.984 |
| facing | 0.222 | 0.224 | -0.002 | 0.968 | 1.000 |
| target_closer | 0.251 | 0.248 | 0.003 | 0.992 | 1.000 |
| target_type | 0.191 | 0.214 | -0.023 | 0.587 | 0.968 |
| target_color | 0.274 | 0.284 | -0.010 | 0.857 | 1.000 |

</details>

<details><summary>overlap: 36 reward comparisons, smallest p = 0.175, smallest corrected p = 0.992</summary>

| comparison | distance | semantic | difference | p | corrected p |
|---|---|---|---|---|---|
| dist~target_dir | 0.021 | 0.030 | -0.009 | 0.190 | 0.992 |
| dist~front_match | 0.006 | 0.003 | 0.003 | 0.175 | 0.992 |
| dist~n_targets | 0.039 | 0.040 | -0.002 | 0.849 | 1.000 |
| dist~opt_action | 0.034 | 0.026 | 0.009 | 0.683 | 1.000 |
| dist~facing | 0.001 | 0.001 | -0.000 | 0.317 | 1.000 |
| dist~target_closer | 0.147 | 0.155 | -0.008 | 0.810 | 1.000 |
| dist~target_type | 0.001 | 0.002 | -0.001 | 0.833 | 1.000 |
| dist~target_color | 0.006 | 0.005 | 0.001 | 0.849 | 1.000 |
| target_dir~front_match | 0.002 | 0.001 | 0.000 | 0.532 | 1.000 |
| target_dir~n_targets | 0.002 | 0.002 | 0.000 | 0.587 | 1.000 |
| target_dir~opt_action | 0.072 | 0.073 | -0.001 | 0.960 | 1.000 |
| target_dir~facing | 0.002 | 0.003 | -0.000 | 0.516 | 1.000 |
| target_dir~target_closer | 0.011 | 0.009 | 0.002 | 0.500 | 1.000 |
| target_dir~target_type | 0.001 | 0.001 | -0.000 | 0.556 | 1.000 |
| target_dir~target_color | 0.004 | 0.004 | 0.000 | 0.960 | 1.000 |
| front_match~n_targets | 0.001 | 0.001 | -0.000 | 0.706 | 1.000 |
| front_match~opt_action | 0.157 | 0.112 | 0.045 | 0.262 | 1.000 |
| front_match~facing | 0.002 | 0.002 | -0.000 | 0.865 | 1.000 |
| front_match~target_closer | 0.007 | 0.004 | 0.003 | 0.429 | 1.000 |
| front_match~target_type | 0.001 | 0.001 | 0.000 | 0.508 | 1.000 |
| front_match~target_color | 0.001 | 0.001 | 0.000 | 0.532 | 1.000 |
| n_targets~opt_action | 0.002 | 0.002 | -0.000 | 0.833 | 1.000 |
| n_targets~facing | 0.002 | 0.003 | -0.000 | 0.389 | 1.000 |
| n_targets~target_closer | 0.022 | 0.027 | -0.005 | 0.444 | 1.000 |
| n_targets~target_type | 0.002 | 0.002 | 0.000 | 0.865 | 1.000 |
| n_targets~target_color | 0.012 | 0.012 | -0.000 | 0.881 | 1.000 |
| opt_action~facing | 0.002 | 0.002 | 0.000 | 1.000 | 1.000 |
| opt_action~target_closer | 0.028 | 0.009 | 0.018 | 0.397 | 1.000 |
| opt_action~target_type | 0.004 | 0.004 | -0.000 | 0.849 | 1.000 |
| opt_action~target_color | 0.003 | 0.003 | -0.000 | 0.548 | 1.000 |
| facing~target_closer | 0.001 | 0.001 | 0.000 | 0.865 | 1.000 |
| facing~target_type | 0.001 | 0.001 | 0.001 | 0.397 | 1.000 |
| facing~target_color | 0.003 | 0.003 | -0.000 | 0.881 | 1.000 |
| target_closer~target_type | 0.003 | 0.001 | 0.002 | 0.452 | 1.000 |
| target_closer~target_color | 0.004 | 0.004 | 0.000 | 0.960 | 1.000 |
| target_type~target_color | 0.007 | 0.003 | 0.003 | 0.254 | 1.000 |

</details>

<details><summary>angles: 54 reward comparisons, smallest p = 0.071, smallest corrected p = 0.897</summary>

| comparison | distance | semantic | difference | p | corrected p |
|---|---|---|---|---|---|
| target_dir: ahead\|behind vs left\|right | 0.005 | -0.006 | 0.011 | 0.635 | 1.000 |
| target_dir: ahead\|left vs behind\|right | 0.028 | 0.049 | -0.021 | 0.841 | 1.000 |
| target_dir: ahead\|right vs behind\|left | 0.029 | 0.044 | -0.014 | 0.222 | 1.000 |
| opt_action: TURN_LEFT\|TURN_RIGHT vs MOVE_FORWARD\|PICKUP | -0.001 | -0.002 | 0.002 | 0.802 | 1.000 |
| opt_action: TURN_LEFT\|MOVE_FORWARD vs TURN_RIGHT\|PICKUP | -0.007 | -0.003 | -0.003 | 0.770 | 1.000 |
| opt_action: TURN_LEFT\|PICKUP vs TURN_RIGHT\|MOVE_FORWARD | 0.005 | 0.004 | 0.000 | 0.984 | 1.000 |
| facing: east\|south vs west\|north | 0.185 | 0.150 | 0.035 | 0.071 | 0.897 |
| facing: east\|west vs south\|north | 0.073 | 0.055 | 0.019 | 0.381 | 1.000 |
| facing: east\|north vs south\|west | -0.121 | -0.100 | -0.020 | 0.294 | 1.000 |
| target_color: red\|green vs blue\|purple | 0.151 | 0.140 | 0.011 | 0.802 | 1.000 |
| target_color: red\|green vs blue\|yellow | -0.000 | 0.005 | -0.006 | 0.825 | 1.000 |
| target_color: red\|green vs blue\|grey | 0.037 | 0.068 | -0.031 | 0.325 | 1.000 |
| target_color: red\|green vs purple\|yellow | -0.024 | -0.026 | 0.003 | 0.937 | 1.000 |
| target_color: red\|green vs purple\|grey | -0.028 | -0.040 | 0.012 | 0.810 | 1.000 |
| target_color: red\|green vs yellow\|grey | -0.011 | -0.018 | 0.006 | 0.714 | 1.000 |
| target_color: red\|blue vs green\|purple | 0.043 | 0.143 | -0.100 | 0.135 | 1.000 |
| target_color: red\|blue vs green\|yellow | -0.051 | 0.029 | -0.080 | 0.167 | 1.000 |
| target_color: red\|blue vs green\|grey | 0.013 | -0.007 | 0.020 | 0.524 | 1.000 |
| target_color: red\|blue vs purple\|yellow | 0.002 | -0.022 | 0.023 | 0.714 | 1.000 |
| target_color: red\|blue vs purple\|grey | 0.047 | -0.066 | 0.113 | 0.159 | 1.000 |
| target_color: red\|blue vs yellow\|grey | -0.003 | 0.006 | -0.008 | 0.746 | 1.000 |
| target_color: red\|purple vs green\|blue | -0.104 | -0.109 | 0.005 | 0.929 | 1.000 |
| target_color: red\|purple vs green\|yellow | -0.038 | 0.010 | -0.048 | 0.302 | 1.000 |
| target_color: red\|purple vs green\|grey | -0.005 | 0.021 | -0.026 | 0.571 | 1.000 |
| target_color: red\|purple vs blue\|yellow | 0.049 | 0.039 | 0.010 | 0.762 | 1.000 |
| target_color: red\|purple vs blue\|grey | 0.106 | 0.164 | -0.058 | 0.246 | 1.000 |
| target_color: red\|purple vs yellow\|grey | 0.062 | 0.059 | 0.002 | 1.000 | 1.000 |
| target_color: red\|yellow vs green\|blue | -0.094 | -0.029 | -0.065 | 0.119 | 0.976 |
| target_color: red\|yellow vs green\|purple | -0.006 | 0.003 | -0.010 | 0.833 | 1.000 |
| target_color: red\|yellow vs green\|grey | 0.031 | 0.035 | -0.003 | 0.841 | 1.000 |
| target_color: red\|yellow vs blue\|purple | 0.129 | 0.057 | 0.072 | 0.143 | 1.000 |
| target_color: red\|yellow vs blue\|grey | 0.122 | 0.080 | 0.043 | 0.238 | 1.000 |
| target_color: red\|yellow vs purple\|grey | 0.043 | 0.016 | 0.027 | 0.413 | 1.000 |
| target_color: red\|grey vs green\|blue | -0.043 | -0.080 | 0.038 | 0.429 | 1.000 |
| target_color: red\|grey vs green\|purple | 0.089 | 0.069 | 0.020 | 0.548 | 1.000 |
| target_color: red\|grey vs green\|yellow | 0.042 | 0.070 | -0.028 | 0.143 | 1.000 |
| target_color: red\|grey vs blue\|purple | 0.192 | 0.171 | 0.021 | 0.548 | 1.000 |
| target_color: red\|grey vs blue\|yellow | 0.077 | 0.081 | -0.004 | 0.841 | 1.000 |
| target_color: red\|grey vs purple\|yellow | 0.033 | -0.010 | 0.042 | 0.508 | 1.000 |
| target_color: green\|blue vs purple\|yellow | -0.006 | 0.024 | -0.030 | 0.421 | 1.000 |
| target_color: green\|blue vs purple\|grey | 0.024 | -0.000 | 0.024 | 0.349 | 1.000 |
| target_color: green\|blue vs yellow\|grey | 0.039 | 0.009 | 0.030 | 0.302 | 1.000 |
| target_color: green\|purple vs blue\|yellow | 0.020 | 0.017 | 0.003 | 0.889 | 1.000 |
| target_color: green\|purple vs blue\|grey | 0.026 | -0.009 | 0.035 | 0.825 | 1.000 |
| target_color: green\|purple vs yellow\|grey | 0.056 | 0.051 | 0.005 | 0.857 | 1.000 |
| target_color: green\|yellow vs blue\|purple | 0.005 | 0.014 | -0.009 | 0.913 | 1.000 |
| target_color: green\|yellow vs blue\|grey | 0.095 | 0.077 | 0.018 | 0.452 | 1.000 |
| target_color: green\|yellow vs purple\|grey | 0.065 | 0.067 | -0.002 | 0.929 | 1.000 |
| target_color: green\|grey vs blue\|purple | 0.004 | 0.030 | -0.026 | 0.437 | 1.000 |
| target_color: green\|grey vs blue\|yellow | 0.077 | 0.085 | -0.008 | 0.643 | 1.000 |
| target_color: green\|grey vs purple\|yellow | 0.052 | 0.043 | 0.009 | 0.817 | 1.000 |
| target_color: blue\|purple vs yellow\|grey | 0.031 | 0.043 | -0.012 | 0.786 | 1.000 |
| target_color: blue\|yellow vs purple\|grey | 0.028 | 0.034 | -0.006 | 0.857 | 1.000 |
| target_color: blue\|grey vs purple\|yellow | 0.040 | 0.051 | -0.011 | 0.802 | 1.000 |

</details>


### full view, 4x shaping, iteration 32, 3 vs 3: layer 24

*Source: `results/probe_geometry_7b/strong/tests.json`*

| concept | guessing | untrained | old probe on trained models | refitted probe | split-half cos, untrained | split-half cos, trained | split-half cos, untrained to trained | **noise-corrected cos to untrained** | ... distance runs | ... semantic runs | cos between same-reward runs | cos between cross-reward runs | raw cos to untrained | p (same > cross) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dist | 0.000 | 0.708 | 0.508 | 0.718 | 0.354 | 0.446 | 0.157 | 0.394 | 0.433 | 0.355 | 0.362 | 0.387 | 0.252 | 0.700 |
| target_dir | 0.599 | 0.905 | 0.782 | 0.890 | 0.190 | 0.233 | 0.066 | 0.311 | 0.339 | 0.284 | 0.212 | 0.232 | 0.150 | 0.900 |
| front_match | 0.678 | 1.000 | 0.981 | 1.000 | 0.382 | 0.359 | 0.122 | 0.329 | 0.371 | 0.287 | 0.130 | 0.147 | 0.098 | 0.900 |
| n_targets | 0.739 | 0.878 | 0.763 | 0.884 | 0.171 | 0.231 | 0.115 | 0.579 | 0.642 | 0.516 | 0.385 | 0.397 | 0.300 | 0.600 |
| opt_action | 0.494 | 0.950 | 0.908 | 0.950 | 0.468 | 0.522 | 0.201 | 0.406 | 0.454 | 0.357 | 0.193 | 0.207 | 0.134 | 0.900 |
| facing | 0.511 | 0.997 | 0.673 | 0.993 | 0.457 | 0.496 | 0.193 | 0.405 | 0.447 | 0.364 | 0.293 | 0.313 | 0.204 | 1.000 |
| target_closer | 0.624 | 0.917 | 0.864 | 0.919 | 0.309 | 0.376 | 0.143 | 0.420 | 0.468 | 0.372 | 0.282 | 0.296 | 0.219 | 0.700 |
| target_type | 0.527 | 0.789 | 0.590 | 0.778 | 0.175 | 0.116 | 0.062 | 0.434 | 0.490 | 0.379 | 0.242 | 0.248 | 0.180 | 0.700 |
| target_color | 0.473 | 0.492 | 0.473 | 0.525 | 0.026 | 0.064 | 0.022 | 0.572 | 0.725 | 0.420 | 0.305 | 0.314 | 0.210 | 0.800 |

<details><summary>drift: 9 reward comparisons, smallest p = 0.100, smallest corrected p = 0.500</summary>

| comparison | distance | semantic | difference | p | corrected p |
|---|---|---|---|---|---|
| dist | 0.280 | 0.223 | 0.057 | 0.400 | 0.700 |
| target_dir | 0.158 | 0.142 | 0.016 | 0.800 | 1.000 |
| front_match | 0.107 | 0.089 | 0.019 | 0.500 | 0.900 |
| n_targets | 0.328 | 0.273 | 0.055 | 0.500 | 0.800 |
| opt_action | 0.154 | 0.114 | 0.039 | 0.500 | 0.700 |
| facing | 0.223 | 0.184 | 0.040 | 0.400 | 0.700 |
| target_closer | 0.260 | 0.178 | 0.082 | 0.100 | 0.600 |
| target_type | 0.224 | 0.137 | 0.087 | 0.100 | 0.500 |
| target_color | 0.246 | 0.174 | 0.072 | 0.100 | 0.500 |

</details>

<details><summary>overlap: 36 reward comparisons, smallest p = 0.100, smallest corrected p = 0.400</summary>

| comparison | distance | semantic | difference | p | corrected p |
|---|---|---|---|---|---|
| dist~target_dir | 0.023 | 0.011 | 0.011 | 0.100 | 0.400 |
| dist~front_match | 0.002 | 0.003 | -0.000 | 1.000 | 1.000 |
| dist~n_targets | 0.043 | 0.047 | -0.004 | 0.800 | 1.000 |
| dist~opt_action | 0.013 | 0.018 | -0.004 | 1.000 | 1.000 |
| dist~facing | 0.001 | 0.001 | -0.001 | 0.600 | 1.000 |
| dist~target_closer | 0.166 | 0.103 | 0.063 | 0.100 | 0.500 |
| dist~target_type | 0.002 | 0.002 | 0.000 | 1.000 | 1.000 |
| dist~target_color | 0.007 | 0.004 | 0.003 | 1.000 | 1.000 |
| target_dir~front_match | 0.002 | 0.002 | -0.000 | 0.900 | 1.000 |
| target_dir~n_targets | 0.002 | 0.001 | 0.001 | 0.200 | 1.000 |
| target_dir~opt_action | 0.077 | 0.051 | 0.026 | 0.100 | 1.000 |
| target_dir~facing | 0.003 | 0.004 | -0.001 | 0.700 | 1.000 |
| target_dir~target_closer | 0.008 | 0.008 | -0.001 | 0.900 | 1.000 |
| target_dir~target_type | 0.001 | 0.001 | -0.000 | 1.000 | 1.000 |
| target_dir~target_color | 0.003 | 0.002 | 0.001 | 0.400 | 1.000 |
| front_match~n_targets | 0.001 | 0.001 | 0.000 | 1.000 | 1.000 |
| front_match~opt_action | 0.185 | 0.136 | 0.049 | 0.400 | 1.000 |
| front_match~facing | 0.002 | 0.002 | 0.000 | 0.900 | 1.000 |
| front_match~target_closer | 0.002 | 0.003 | -0.001 | 0.800 | 1.000 |
| front_match~target_type | 0.001 | 0.001 | 0.000 | 0.800 | 1.000 |
| front_match~target_color | 0.001 | 0.001 | 0.000 | 1.000 | 1.000 |
| n_targets~opt_action | 0.002 | 0.003 | -0.001 | 0.600 | 1.000 |
| n_targets~facing | 0.002 | 0.003 | -0.001 | 0.200 | 1.000 |
| n_targets~target_closer | 0.030 | 0.030 | 0.000 | 1.000 | 1.000 |
| n_targets~target_type | 0.002 | 0.002 | -0.000 | 1.000 | 1.000 |
| n_targets~target_color | 0.008 | 0.015 | -0.007 | 0.100 | 1.000 |
| opt_action~facing | 0.002 | 0.003 | -0.002 | 0.300 | 1.000 |
| opt_action~target_closer | 0.007 | 0.004 | 0.003 | 0.400 | 1.000 |
| opt_action~target_type | 0.005 | 0.004 | 0.001 | 0.900 | 1.000 |
| opt_action~target_color | 0.003 | 0.003 | -0.001 | 0.700 | 1.000 |
| facing~target_closer | 0.001 | 0.002 | -0.001 | 0.400 | 1.000 |
| facing~target_type | 0.001 | 0.001 | -0.000 | 0.800 | 1.000 |
| facing~target_color | 0.003 | 0.003 | 0.000 | 0.900 | 1.000 |
| target_closer~target_type | 0.002 | 0.001 | 0.001 | 0.600 | 1.000 |
| target_closer~target_color | 0.007 | 0.003 | 0.004 | 0.400 | 1.000 |
| target_type~target_color | 0.004 | 0.003 | 0.001 | 0.600 | 1.000 |

</details>

<details><summary>angles: 54 reward comparisons, smallest p = 0.100, smallest corrected p = 0.800</summary>

| comparison | distance | semantic | difference | p | corrected p |
|---|---|---|---|---|---|
| target_dir: ahead\|behind vs left\|right | 0.028 | 0.013 | 0.015 | 0.600 | 1.000 |
| target_dir: ahead\|left vs behind\|right | 0.009 | -0.013 | 0.022 | 0.800 | 1.000 |
| target_dir: ahead\|right vs behind\|left | 0.043 | 0.048 | -0.005 | 0.800 | 1.000 |
| opt_action: TURN_LEFT\|TURN_RIGHT vs MOVE_FORWARD\|PICKUP | 0.014 | 0.014 | 0.000 | 1.000 | 1.000 |
| opt_action: TURN_LEFT\|MOVE_FORWARD vs TURN_RIGHT\|PICKUP | -0.023 | 0.005 | -0.028 | 0.200 | 1.000 |
| opt_action: TURN_LEFT\|PICKUP vs TURN_RIGHT\|MOVE_FORWARD | -0.008 | 0.001 | -0.009 | 0.500 | 1.000 |
| facing: east\|south vs west\|north | 0.160 | 0.150 | 0.010 | 0.800 | 1.000 |
| facing: east\|west vs south\|north | 0.035 | 0.033 | 0.002 | 1.000 | 1.000 |
| facing: east\|north vs south\|west | -0.088 | -0.085 | -0.003 | 0.700 | 1.000 |
| target_color: red\|green vs blue\|purple | 0.133 | 0.054 | 0.079 | 0.200 | 1.000 |
| target_color: red\|green vs blue\|yellow | 0.089 | 0.070 | 0.019 | 0.900 | 1.000 |
| target_color: red\|green vs blue\|grey | 0.022 | -0.006 | 0.028 | 0.400 | 1.000 |
| target_color: red\|green vs purple\|yellow | 0.059 | 0.050 | 0.009 | 0.900 | 1.000 |
| target_color: red\|green vs purple\|grey | 0.022 | 0.040 | -0.018 | 0.800 | 1.000 |
| target_color: red\|green vs yellow\|grey | -0.010 | -0.015 | 0.005 | 0.900 | 1.000 |
| target_color: red\|blue vs green\|purple | 0.182 | 0.075 | 0.107 | 0.200 | 1.000 |
| target_color: red\|blue vs green\|yellow | 0.140 | 0.104 | 0.036 | 0.500 | 1.000 |
| target_color: red\|blue vs green\|grey | 0.048 | 0.015 | 0.033 | 0.400 | 1.000 |
| target_color: red\|blue vs purple\|yellow | -0.069 | -0.010 | -0.059 | 0.100 | 1.000 |
| target_color: red\|blue vs purple\|grey | -0.013 | -0.010 | -0.003 | 1.000 | 1.000 |
| target_color: red\|blue vs yellow\|grey | 0.019 | -0.005 | 0.023 | 0.800 | 1.000 |
| target_color: red\|purple vs green\|blue | -0.006 | -0.024 | 0.018 | 0.400 | 1.000 |
| target_color: red\|purple vs green\|yellow | 0.053 | 0.000 | 0.053 | 0.200 | 1.000 |
| target_color: red\|purple vs green\|grey | 0.035 | 0.070 | -0.035 | 0.600 | 1.000 |
| target_color: red\|purple vs blue\|yellow | 0.084 | 0.074 | 0.011 | 0.600 | 1.000 |
| target_color: red\|purple vs blue\|grey | 0.072 | 0.079 | -0.007 | 0.500 | 1.000 |
| target_color: red\|purple vs yellow\|grey | 0.014 | 0.097 | -0.083 | 0.100 | 0.800 |
| target_color: red\|yellow vs green\|blue | -0.018 | -0.036 | 0.018 | 0.600 | 1.000 |
| target_color: red\|yellow vs green\|purple | 0.001 | 0.032 | -0.031 | 0.700 | 1.000 |
| target_color: red\|yellow vs green\|grey | 0.031 | 0.043 | -0.012 | 0.800 | 1.000 |
| target_color: red\|yellow vs blue\|purple | 0.130 | 0.073 | 0.057 | 0.100 | 1.000 |
| target_color: red\|yellow vs blue\|grey | 0.061 | 0.069 | -0.008 | 0.900 | 1.000 |
| target_color: red\|yellow vs purple\|grey | 0.074 | 0.116 | -0.042 | 0.600 | 1.000 |
| target_color: red\|grey vs green\|blue | -0.002 | -0.034 | 0.032 | 0.300 | 1.000 |
| target_color: red\|grey vs green\|purple | 0.099 | 0.080 | 0.018 | 0.600 | 1.000 |
| target_color: red\|grey vs green\|yellow | 0.136 | 0.073 | 0.063 | 0.500 | 1.000 |
| target_color: red\|grey vs blue\|purple | 0.151 | 0.137 | 0.014 | 0.800 | 1.000 |
| target_color: red\|grey vs blue\|yellow | 0.080 | 0.148 | -0.068 | 0.500 | 1.000 |
| target_color: red\|grey vs purple\|yellow | 0.025 | 0.022 | 0.003 | 1.000 | 1.000 |
| target_color: green\|blue vs purple\|yellow | -0.018 | -0.015 | -0.003 | 0.900 | 1.000 |
| target_color: green\|blue vs purple\|grey | 0.005 | -0.022 | 0.027 | 0.100 | 1.000 |
| target_color: green\|blue vs yellow\|grey | 0.032 | -0.006 | 0.037 | 0.100 | 1.000 |
| target_color: green\|purple vs blue\|yellow | -0.015 | -0.001 | -0.014 | 0.700 | 1.000 |
| target_color: green\|purple vs blue\|grey | 0.022 | 0.036 | -0.014 | 0.800 | 1.000 |
| target_color: green\|purple vs yellow\|grey | 0.023 | 0.044 | -0.021 | 0.300 | 1.000 |
| target_color: green\|yellow vs blue\|purple | -0.074 | -0.083 | 0.009 | 0.900 | 1.000 |
| target_color: green\|yellow vs blue\|grey | 0.018 | 0.025 | -0.007 | 1.000 | 1.000 |
| target_color: green\|yellow vs purple\|grey | 0.115 | 0.072 | 0.043 | 0.800 | 1.000 |
| target_color: green\|grey vs blue\|purple | -0.006 | 0.064 | -0.070 | 0.100 | 1.000 |
| target_color: green\|grey vs blue\|yellow | -0.003 | 0.037 | -0.040 | 0.100 | 1.000 |
| target_color: green\|grey vs purple\|yellow | 0.017 | -0.021 | 0.038 | 0.500 | 1.000 |
| target_color: blue\|purple vs yellow\|grey | 0.012 | 0.104 | -0.092 | 0.100 | 1.000 |
| target_color: blue\|yellow vs purple\|grey | 0.014 | 0.092 | -0.078 | 0.500 | 1.000 |
| target_color: blue\|grey vs purple\|yellow | -0.001 | -0.006 | 0.006 | 1.000 | 1.000 |

</details>


### full view, 4x shaping, iteration 32, 3 vs 3: layer 28

*Source: `results/probe_geometry_7b/strong/tests.json`*

| concept | guessing | untrained | old probe on trained models | refitted probe | split-half cos, untrained | split-half cos, trained | split-half cos, untrained to trained | **noise-corrected cos to untrained** | ... distance runs | ... semantic runs | cos between same-reward runs | cos between cross-reward runs | raw cos to untrained | p (same > cross) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dist | 0.000 | 0.708 | 0.495 | 0.719 | 0.375 | 0.455 | 0.131 | 0.315 | 0.346 | 0.285 | 0.332 | 0.372 | 0.209 | 1.000 |
| target_dir | 0.599 | 0.898 | 0.764 | 0.889 | 0.194 | 0.223 | 0.048 | 0.231 | 0.272 | 0.190 | 0.193 | 0.215 | 0.122 | 0.900 |
| front_match | 0.678 | 1.000 | 0.917 | 1.000 | 0.401 | 0.413 | 0.106 | 0.261 | 0.291 | 0.231 | 0.110 | 0.137 | 0.080 | 1.000 |
| n_targets | 0.739 | 0.871 | 0.729 | 0.883 | 0.073 | 0.089 | 0.046 | 0.571 | 0.632 | 0.510 | 0.340 | 0.364 | 0.214 | 1.000 |
| opt_action | 0.494 | 0.951 | 0.883 | 0.948 | 0.263 | 0.302 | 0.077 | 0.272 | 0.327 | 0.217 | 0.161 | 0.189 | 0.104 | 1.000 |
| facing | 0.511 | 0.995 | 0.628 | 0.988 | 0.570 | 0.606 | 0.187 | 0.318 | 0.362 | 0.274 | 0.280 | 0.296 | 0.178 | 1.000 |
| target_closer | 0.624 | 0.902 | 0.811 | 0.916 | 0.350 | 0.395 | 0.121 | 0.324 | 0.363 | 0.285 | 0.271 | 0.288 | 0.180 | 0.800 |
| target_type | 0.527 | 0.767 | 0.608 | 0.765 | 0.171 | 0.130 | 0.055 | 0.369 | 0.429 | 0.309 | 0.257 | 0.270 | 0.153 | 0.800 |
| target_color | 0.473 | 0.551 | 0.506 | 0.606 | 0.108 | 0.165 | 0.085 | 0.621 | 0.704 | 0.538 | 0.304 | 0.317 | 0.202 | 0.900 |

<details><summary>drift: 9 reward comparisons, smallest p = 0.200, smallest corrected p = 0.600</summary>

| comparison | distance | semantic | difference | p | corrected p |
|---|---|---|---|---|---|
| dist | 0.233 | 0.184 | 0.048 | 0.500 | 0.600 |
| target_dir | 0.139 | 0.106 | 0.033 | 0.400 | 0.700 |
| front_match | 0.088 | 0.073 | 0.015 | 0.700 | 1.000 |
| n_targets | 0.232 | 0.196 | 0.036 | 0.500 | 0.800 |
| opt_action | 0.121 | 0.086 | 0.035 | 0.400 | 0.600 |
| facing | 0.200 | 0.155 | 0.046 | 0.500 | 0.600 |
| target_closer | 0.212 | 0.148 | 0.064 | 0.200 | 0.600 |
| target_type | 0.163 | 0.143 | 0.020 | 0.700 | 1.000 |
| target_color | 0.223 | 0.180 | 0.043 | 0.500 | 0.700 |

</details>

<details><summary>overlap: 36 reward comparisons, smallest p = 0.100, smallest corrected p = 0.500</summary>

| comparison | distance | semantic | difference | p | corrected p |
|---|---|---|---|---|---|
| dist~target_dir | 0.027 | 0.018 | 0.008 | 0.500 | 1.000 |
| dist~front_match | 0.002 | 0.003 | -0.000 | 1.000 | 1.000 |
| dist~n_targets | 0.053 | 0.032 | 0.021 | 0.200 | 1.000 |
| dist~opt_action | 0.015 | 0.018 | -0.003 | 1.000 | 1.000 |
| dist~facing | 0.001 | 0.001 | -0.000 | 0.500 | 1.000 |
| dist~target_closer | 0.186 | 0.114 | 0.072 | 0.100 | 0.500 |
| dist~target_type | 0.001 | 0.004 | -0.002 | 0.300 | 1.000 |
| dist~target_color | 0.007 | 0.006 | 0.001 | 0.900 | 1.000 |
| target_dir~front_match | 0.001 | 0.003 | -0.001 | 0.300 | 1.000 |
| target_dir~n_targets | 0.002 | 0.001 | 0.001 | 0.500 | 1.000 |
| target_dir~opt_action | 0.070 | 0.050 | 0.019 | 0.400 | 1.000 |
| target_dir~facing | 0.003 | 0.003 | -0.000 | 0.900 | 1.000 |
| target_dir~target_closer | 0.010 | 0.011 | -0.001 | 1.000 | 1.000 |
| target_dir~target_type | 0.001 | 0.001 | 0.001 | 0.400 | 1.000 |
| target_dir~target_color | 0.004 | 0.002 | 0.002 | 0.100 | 0.500 |
| front_match~n_targets | 0.001 | 0.001 | -0.000 | 0.700 | 1.000 |
| front_match~opt_action | 0.150 | 0.106 | 0.044 | 0.700 | 1.000 |
| front_match~facing | 0.002 | 0.002 | -0.000 | 1.000 | 1.000 |
| front_match~target_closer | 0.003 | 0.004 | -0.001 | 0.700 | 1.000 |
| front_match~target_type | 0.001 | 0.001 | -0.000 | 0.900 | 1.000 |
| front_match~target_color | 0.001 | 0.001 | 0.001 | 0.200 | 1.000 |
| n_targets~opt_action | 0.003 | 0.002 | 0.001 | 0.500 | 1.000 |
| n_targets~facing | 0.003 | 0.004 | -0.002 | 0.500 | 1.000 |
| n_targets~target_closer | 0.037 | 0.024 | 0.013 | 0.300 | 1.000 |
| n_targets~target_type | 0.003 | 0.001 | 0.002 | 0.200 | 1.000 |
| n_targets~target_color | 0.020 | 0.011 | 0.009 | 0.200 | 1.000 |
| opt_action~facing | 0.002 | 0.002 | -0.000 | 0.300 | 1.000 |
| opt_action~target_closer | 0.007 | 0.004 | 0.003 | 0.700 | 1.000 |
| opt_action~target_type | 0.004 | 0.008 | -0.004 | 0.700 | 1.000 |
| opt_action~target_color | 0.003 | 0.003 | -0.001 | 0.500 | 1.000 |
| facing~target_closer | 0.001 | 0.002 | -0.001 | 0.400 | 1.000 |
| facing~target_type | 0.001 | 0.001 | -0.001 | 0.700 | 1.000 |
| facing~target_color | 0.004 | 0.002 | 0.002 | 0.300 | 1.000 |
| target_closer~target_type | 0.001 | 0.001 | 0.000 | 1.000 | 1.000 |
| target_closer~target_color | 0.006 | 0.002 | 0.004 | 0.100 | 0.500 |
| target_type~target_color | 0.003 | 0.010 | -0.007 | 0.300 | 1.000 |

</details>

<details><summary>angles: 54 reward comparisons, smallest p = 0.100, smallest corrected p = 1.000</summary>

| comparison | distance | semantic | difference | p | corrected p |
|---|---|---|---|---|---|
| target_dir: ahead\|behind vs left\|right | 0.008 | 0.011 | -0.002 | 0.900 | 1.000 |
| target_dir: ahead\|left vs behind\|right | -0.003 | 0.013 | -0.016 | 0.800 | 1.000 |
| target_dir: ahead\|right vs behind\|left | 0.024 | 0.038 | -0.014 | 0.600 | 1.000 |
| opt_action: TURN_LEFT\|TURN_RIGHT vs MOVE_FORWARD\|PICKUP | 0.021 | -0.020 | 0.041 | 0.100 | 1.000 |
| opt_action: TURN_LEFT\|MOVE_FORWARD vs TURN_RIGHT\|PICKUP | -0.006 | -0.018 | 0.013 | 0.700 | 1.000 |
| opt_action: TURN_LEFT\|PICKUP vs TURN_RIGHT\|MOVE_FORWARD | 0.003 | 0.007 | -0.004 | 0.500 | 1.000 |
| facing: east\|south vs west\|north | 0.128 | 0.131 | -0.003 | 1.000 | 1.000 |
| facing: east\|west vs south\|north | 0.036 | 0.059 | -0.024 | 0.600 | 1.000 |
| facing: east\|north vs south\|west | -0.058 | -0.068 | 0.010 | 0.800 | 1.000 |
| target_color: red\|green vs blue\|purple | 0.154 | 0.090 | 0.064 | 0.100 | 1.000 |
| target_color: red\|green vs blue\|yellow | 0.039 | 0.062 | -0.024 | 0.900 | 1.000 |
| target_color: red\|green vs blue\|grey | 0.035 | 0.029 | 0.005 | 1.000 | 1.000 |
| target_color: red\|green vs purple\|yellow | -0.063 | 0.027 | -0.090 | 0.200 | 1.000 |
| target_color: red\|green vs purple\|grey | -0.094 | 0.032 | -0.126 | 0.100 | 1.000 |
| target_color: red\|green vs yellow\|grey | -0.039 | -0.013 | -0.026 | 0.200 | 1.000 |
| target_color: red\|blue vs green\|purple | 0.064 | 0.042 | 0.022 | 0.800 | 1.000 |
| target_color: red\|blue vs green\|yellow | -0.033 | 0.056 | -0.089 | 0.100 | 1.000 |
| target_color: red\|blue vs green\|grey | 0.016 | 0.002 | 0.013 | 0.500 | 1.000 |
| target_color: red\|blue vs purple\|yellow | -0.059 | 0.009 | -0.068 | 0.200 | 1.000 |
| target_color: red\|blue vs purple\|grey | -0.003 | 0.033 | -0.036 | 0.500 | 1.000 |
| target_color: red\|blue vs yellow\|grey | 0.036 | 0.017 | 0.019 | 0.500 | 1.000 |
| target_color: red\|purple vs green\|blue | -0.088 | -0.097 | 0.009 | 0.900 | 1.000 |
| target_color: red\|purple vs green\|yellow | -0.013 | -0.048 | 0.035 | 0.100 | 1.000 |
| target_color: red\|purple vs green\|grey | -0.023 | 0.027 | -0.050 | 0.300 | 1.000 |
| target_color: red\|purple vs blue\|yellow | 0.080 | 0.029 | 0.052 | 0.100 | 1.000 |
| target_color: red\|purple vs blue\|grey | 0.109 | 0.112 | -0.003 | 1.000 | 1.000 |
| target_color: red\|purple vs yellow\|grey | 0.031 | 0.090 | -0.058 | 0.300 | 1.000 |
| target_color: red\|yellow vs green\|blue | -0.071 | -0.044 | -0.027 | 0.500 | 1.000 |
| target_color: red\|yellow vs green\|purple | 0.033 | -0.004 | 0.038 | 0.400 | 1.000 |
| target_color: red\|yellow vs green\|grey | 0.010 | 0.055 | -0.044 | 0.300 | 1.000 |
| target_color: red\|yellow vs blue\|purple | 0.094 | 0.121 | -0.028 | 0.500 | 1.000 |
| target_color: red\|yellow vs blue\|grey | 0.103 | 0.112 | -0.009 | 0.800 | 1.000 |
| target_color: red\|yellow vs purple\|grey | 0.004 | 0.063 | -0.060 | 0.200 | 1.000 |
| target_color: red\|grey vs green\|blue | -0.035 | -0.056 | 0.021 | 0.200 | 1.000 |
| target_color: red\|grey vs green\|purple | 0.103 | 0.040 | 0.063 | 0.300 | 1.000 |
| target_color: red\|grey vs green\|yellow | 0.049 | 0.048 | 0.001 | 1.000 | 1.000 |
| target_color: red\|grey vs blue\|purple | 0.108 | 0.117 | -0.009 | 1.000 | 1.000 |
| target_color: red\|grey vs blue\|yellow | 0.088 | 0.082 | 0.006 | 0.900 | 1.000 |
| target_color: red\|grey vs purple\|yellow | -0.013 | 0.008 | -0.021 | 0.500 | 1.000 |
| target_color: green\|blue vs purple\|yellow | 0.010 | 0.014 | -0.004 | 0.900 | 1.000 |
| target_color: green\|blue vs purple\|grey | 0.044 | 0.027 | 0.017 | 0.600 | 1.000 |
| target_color: green\|blue vs yellow\|grey | 0.053 | 0.009 | 0.044 | 0.200 | 1.000 |
| target_color: green\|purple vs blue\|yellow | 0.039 | -0.120 | 0.159 | 0.200 | 1.000 |
| target_color: green\|purple vs blue\|grey | 0.067 | 0.040 | 0.028 | 0.700 | 1.000 |
| target_color: green\|purple vs yellow\|grey | 0.039 | 0.093 | -0.054 | 0.100 | 1.000 |
| target_color: green\|yellow vs blue\|purple | 0.009 | -0.081 | 0.091 | 0.200 | 1.000 |
| target_color: green\|yellow vs blue\|grey | 0.082 | 0.069 | 0.012 | 0.800 | 1.000 |
| target_color: green\|yellow vs purple\|grey | 0.045 | 0.125 | -0.080 | 0.300 | 1.000 |
| target_color: green\|grey vs blue\|purple | -0.025 | 0.035 | -0.060 | 0.200 | 1.000 |
| target_color: green\|grey vs blue\|yellow | 0.046 | 0.087 | -0.041 | 0.400 | 1.000 |
| target_color: green\|grey vs purple\|yellow | 0.069 | 0.043 | 0.026 | 0.400 | 1.000 |
| target_color: blue\|purple vs yellow\|grey | 0.028 | 0.083 | -0.055 | 0.400 | 1.000 |
| target_color: blue\|yellow vs purple\|grey | -0.006 | 0.170 | -0.176 | 0.100 | 1.000 |
| target_color: blue\|grey vs purple\|yellow | -0.007 | 0.016 | -0.023 | 0.700 | 1.000 |

</details>


### partial view, iteration 80, 5 vs 5: layer 24

*Source: `results/probe_geometry_7b_fine/partial/tests.json`*

| concept | guessing | untrained | old probe on trained models | refitted probe | split-half cos, untrained | split-half cos, trained | split-half cos, untrained to trained | **noise-corrected cos to untrained** | ... distance runs | ... semantic runs | cos between same-reward runs | cos between cross-reward runs | raw cos to untrained | p (same > cross) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dist | 0.000 | 0.786 | 0.448 | 0.797 | 0.314 | 0.311 | 0.110 | 0.353 | 0.330 | 0.375 | 0.239 | 0.225 | 0.195 | 0.127 |
| target_dir | 0.507 | 0.943 | 0.712 | 0.928 | 0.239 | 0.269 | 0.089 | 0.357 | 0.310 | 0.404 | 0.218 | 0.214 | 0.148 | 0.294 |
| front_match | 0.793 | 1.000 | 0.956 | 1.000 | 0.429 | 0.486 | 0.130 | 0.285 | 0.234 | 0.335 | 0.182 | 0.171 | 0.104 | 0.175 |
| n_targets | 0.634 | 0.893 | 0.738 | 0.896 | 0.391 | 0.401 | 0.209 | 0.529 | 0.502 | 0.556 | 0.304 | 0.295 | 0.281 | 0.190 |
| opt_action | 0.562 | 0.945 | 0.807 | 0.942 | 0.450 | 0.489 | 0.154 | 0.329 | 0.274 | 0.383 | 0.199 | 0.181 | 0.128 | 0.095 |
| facing | 0.501 | 0.992 | 0.685 | 0.971 | 0.588 | 0.583 | 0.331 | 0.564 | 0.533 | 0.595 | 0.344 | 0.337 | 0.304 | 0.230 |
| target_closer | 0.575 | 0.979 | 0.855 | 0.972 | 0.331 | 0.272 | 0.086 | 0.287 | 0.272 | 0.301 | 0.201 | 0.161 | 0.149 | 0.048 |
| target_type | 0.502 | 0.806 | 0.649 | 0.755 | 0.415 | 0.482 | 0.211 | 0.473 | 0.429 | 0.517 | 0.282 | 0.270 | 0.295 | 0.206 |
| target_color | 0.508 | 0.715 | 0.584 | 0.726 | 0.169 | 0.242 | 0.101 | 0.503 | 0.466 | 0.540 | 0.217 | 0.209 | 0.217 | 0.190 |
| target_visible | 0.724 | 1.000 | 0.907 | 0.999 | 0.279 | 0.314 | 0.065 | 0.217 | 0.182 | 0.252 | 0.111 | 0.091 | 0.066 | 0.016 |

<details><summary>drift: 10 reward comparisons, smallest p = 0.087, smallest corrected p = 0.333</summary>

| comparison | distance | semantic | difference | p | corrected p |
|---|---|---|---|---|---|
| dist | 0.170 | 0.219 | -0.049 | 0.183 | 0.587 |
| target_dir | 0.128 | 0.167 | -0.039 | 0.222 | 0.698 |
| front_match | 0.090 | 0.118 | -0.028 | 0.087 | 0.333 |
| n_targets | 0.263 | 0.300 | -0.038 | 0.214 | 0.738 |
| opt_action | 0.111 | 0.145 | -0.034 | 0.111 | 0.373 |
| facing | 0.283 | 0.324 | -0.041 | 0.246 | 0.690 |
| target_closer | 0.162 | 0.137 | 0.025 | 0.357 | 0.833 |
| target_type | 0.272 | 0.317 | -0.045 | 0.286 | 0.746 |
| target_color | 0.197 | 0.237 | -0.041 | 0.119 | 0.429 |
| target_visible | 0.053 | 0.078 | -0.025 | 0.119 | 0.444 |

</details>

<details><summary>overlap: 45 reward comparisons, smallest p = 0.008, smallest corrected p = 0.183</summary>

| comparison | distance | semantic | difference | p | corrected p |
|---|---|---|---|---|---|
| dist~target_dir | 0.024 | 0.023 | 0.001 | 0.698 | 1.000 |
| dist~front_match | 0.004 | 0.003 | 0.000 | 0.833 | 1.000 |
| dist~n_targets | 0.063 | 0.061 | 0.002 | 0.849 | 1.000 |
| dist~opt_action | 0.045 | 0.049 | -0.004 | 0.683 | 1.000 |
| dist~facing | 0.002 | 0.001 | 0.001 | 0.238 | 1.000 |
| dist~target_closer | 0.070 | 0.030 | 0.040 | 0.008 | 0.397 |
| dist~target_type | 0.003 | 0.002 | 0.001 | 0.698 | 1.000 |
| dist~target_color | 0.002 | 0.003 | -0.001 | 0.627 | 1.000 |
| dist~target_visible | 0.006 | 0.005 | 0.001 | 0.524 | 1.000 |
| target_dir~front_match | 0.003 | 0.002 | 0.002 | 0.024 | 0.492 |
| target_dir~n_targets | 0.007 | 0.006 | 0.001 | 0.381 | 1.000 |
| target_dir~opt_action | 0.061 | 0.060 | 0.001 | 0.905 | 1.000 |
| target_dir~facing | 0.002 | 0.002 | -0.001 | 0.183 | 1.000 |
| target_dir~target_closer | 0.027 | 0.006 | 0.021 | 0.032 | 0.706 |
| target_dir~target_type | 0.002 | 0.002 | -0.000 | 0.762 | 1.000 |
| target_dir~target_color | 0.004 | 0.003 | 0.001 | 0.675 | 1.000 |
| target_dir~target_visible | 0.004 | 0.004 | 0.001 | 0.619 | 1.000 |
| front_match~n_targets | 0.002 | 0.001 | 0.002 | 0.016 | 0.325 |
| front_match~opt_action | 0.259 | 0.211 | 0.048 | 0.429 | 1.000 |
| front_match~facing | 0.002 | 0.002 | 0.001 | 0.333 | 1.000 |
| front_match~target_closer | 0.007 | 0.005 | 0.002 | 0.405 | 1.000 |
| front_match~target_type | 0.001 | 0.001 | 0.000 | 0.722 | 1.000 |
| front_match~target_color | 0.002 | 0.001 | 0.000 | 0.365 | 1.000 |
| front_match~target_visible | 0.004 | 0.002 | 0.002 | 0.127 | 1.000 |
| n_targets~opt_action | 0.009 | 0.005 | 0.004 | 0.063 | 0.937 |
| n_targets~facing | 0.001 | 0.002 | -0.000 | 0.468 | 1.000 |
| n_targets~target_closer | 0.005 | 0.002 | 0.003 | 0.135 | 0.952 |
| n_targets~target_type | 0.001 | 0.002 | -0.001 | 0.032 | 0.532 |
| n_targets~target_color | 0.005 | 0.005 | -0.000 | 0.754 | 1.000 |
| n_targets~target_visible | 0.001 | 0.001 | 0.000 | 0.810 | 1.000 |
| opt_action~facing | 0.001 | 0.002 | -0.000 | 0.214 | 1.000 |
| opt_action~target_closer | 0.019 | 0.004 | 0.015 | 0.008 | 0.183 |
| opt_action~target_type | 0.003 | 0.004 | -0.001 | 0.294 | 1.000 |
| opt_action~target_color | 0.005 | 0.003 | 0.002 | 0.087 | 0.952 |
| opt_action~target_visible | 0.002 | 0.002 | -0.000 | 1.000 | 1.000 |
| facing~target_closer | 0.003 | 0.005 | -0.001 | 0.444 | 1.000 |
| facing~target_type | 0.001 | 0.001 | -0.001 | 0.040 | 0.603 |
| facing~target_color | 0.002 | 0.002 | -0.000 | 0.937 | 1.000 |
| facing~target_visible | 0.002 | 0.002 | -0.000 | 0.635 | 1.000 |
| target_closer~target_type | 0.001 | 0.002 | -0.001 | 0.397 | 1.000 |
| target_closer~target_color | 0.003 | 0.003 | 0.000 | 0.897 | 1.000 |
| target_closer~target_visible | 0.001 | 0.001 | 0.001 | 0.373 | 1.000 |
| target_type~target_color | 0.003 | 0.004 | -0.001 | 0.706 | 1.000 |
| target_type~target_visible | 0.000 | 0.001 | -0.001 | 0.460 | 1.000 |
| target_color~target_visible | 0.001 | 0.001 | -0.000 | 0.460 | 1.000 |

</details>

<details><summary>angles: 54 reward comparisons, smallest p = 0.063, smallest corrected p = 0.944</summary>

| comparison | distance | semantic | difference | p | corrected p |
|---|---|---|---|---|---|
| target_dir: ahead\|behind vs left\|right | 0.003 | 0.016 | -0.013 | 0.429 | 1.000 |
| target_dir: ahead\|left vs behind\|right | -0.013 | -0.003 | -0.010 | 0.508 | 1.000 |
| target_dir: ahead\|right vs behind\|left | -0.041 | -0.020 | -0.021 | 0.238 | 1.000 |
| opt_action: TURN_LEFT\|TURN_RIGHT vs MOVE_FORWARD\|PICKUP | 0.015 | 0.017 | -0.002 | 0.865 | 1.000 |
| opt_action: TURN_LEFT\|MOVE_FORWARD vs TURN_RIGHT\|PICKUP | 0.005 | 0.018 | -0.013 | 0.246 | 1.000 |
| opt_action: TURN_LEFT\|PICKUP vs TURN_RIGHT\|MOVE_FORWARD | 0.034 | 0.014 | 0.020 | 0.254 | 1.000 |
| facing: east\|south vs west\|north | 0.144 | 0.173 | -0.029 | 0.786 | 1.000 |
| facing: east\|west vs south\|north | -0.061 | -0.046 | -0.014 | 0.675 | 1.000 |
| facing: east\|north vs south\|west | -0.213 | -0.220 | 0.007 | 0.786 | 1.000 |
| target_color: red\|green vs blue\|purple | 0.030 | 0.043 | -0.013 | 0.421 | 1.000 |
| target_color: red\|green vs blue\|yellow | 0.040 | 0.031 | 0.009 | 0.595 | 1.000 |
| target_color: red\|green vs blue\|grey | 0.018 | 0.027 | -0.009 | 0.484 | 1.000 |
| target_color: red\|green vs purple\|yellow | 0.032 | -0.001 | 0.033 | 0.167 | 1.000 |
| target_color: red\|green vs purple\|grey | 0.002 | 0.002 | 0.000 | 0.992 | 1.000 |
| target_color: red\|green vs yellow\|grey | 0.009 | 0.021 | -0.013 | 0.532 | 1.000 |
| target_color: red\|blue vs green\|purple | -0.007 | 0.019 | -0.026 | 0.333 | 1.000 |
| target_color: red\|blue vs green\|yellow | 0.007 | 0.007 | 0.000 | 0.992 | 1.000 |
| target_color: red\|blue vs green\|grey | -0.030 | -0.038 | 0.009 | 0.500 | 1.000 |
| target_color: red\|blue vs purple\|yellow | 0.004 | -0.007 | 0.011 | 0.603 | 1.000 |
| target_color: red\|blue vs purple\|grey | -0.054 | -0.034 | -0.020 | 0.413 | 1.000 |
| target_color: red\|blue vs yellow\|grey | -0.038 | -0.029 | -0.009 | 0.619 | 1.000 |
| target_color: red\|purple vs green\|blue | -0.004 | -0.022 | 0.018 | 0.516 | 1.000 |
| target_color: red\|purple vs green\|yellow | 0.025 | 0.031 | -0.006 | 0.817 | 1.000 |
| target_color: red\|purple vs green\|grey | 0.028 | 0.034 | -0.005 | 0.770 | 1.000 |
| target_color: red\|purple vs blue\|yellow | 0.047 | 0.024 | 0.023 | 0.310 | 1.000 |
| target_color: red\|purple vs blue\|grey | 0.039 | 0.053 | -0.014 | 0.675 | 1.000 |
| target_color: red\|purple vs yellow\|grey | 0.011 | 0.027 | -0.015 | 0.516 | 1.000 |
| target_color: red\|yellow vs green\|blue | -0.046 | -0.033 | -0.013 | 0.746 | 1.000 |
| target_color: red\|yellow vs green\|purple | -0.007 | 0.012 | -0.020 | 0.381 | 1.000 |
| target_color: red\|yellow vs green\|grey | -0.009 | -0.006 | -0.003 | 0.849 | 1.000 |
| target_color: red\|yellow vs blue\|purple | 0.008 | 0.035 | -0.027 | 0.294 | 1.000 |
| target_color: red\|yellow vs blue\|grey | -0.000 | 0.017 | -0.017 | 0.540 | 1.000 |
| target_color: red\|yellow vs purple\|grey | 0.002 | 0.015 | -0.013 | 0.476 | 1.000 |
| target_color: red\|grey vs green\|blue | -0.051 | -0.058 | 0.007 | 0.556 | 1.000 |
| target_color: red\|grey vs green\|purple | 0.051 | 0.035 | 0.016 | 0.206 | 1.000 |
| target_color: red\|grey vs green\|yellow | 0.019 | 0.000 | 0.019 | 0.587 | 1.000 |
| target_color: red\|grey vs blue\|purple | 0.110 | 0.109 | 0.001 | 0.968 | 1.000 |
| target_color: red\|grey vs blue\|yellow | 0.067 | 0.068 | -0.001 | 1.000 | 1.000 |
| target_color: red\|grey vs purple\|yellow | -0.045 | -0.050 | 0.005 | 0.921 | 1.000 |
| target_color: green\|blue vs purple\|yellow | -0.020 | -0.022 | 0.002 | 0.944 | 1.000 |
| target_color: green\|blue vs purple\|grey | -0.056 | -0.048 | -0.008 | 0.722 | 1.000 |
| target_color: green\|blue vs yellow\|grey | -0.028 | -0.015 | -0.013 | 0.405 | 1.000 |
| target_color: green\|purple vs blue\|yellow | 0.019 | -0.020 | 0.040 | 0.063 | 0.944 |
| target_color: green\|purple vs blue\|grey | 0.051 | 0.052 | -0.001 | 0.976 | 1.000 |
| target_color: green\|purple vs yellow\|grey | 0.019 | 0.025 | -0.006 | 0.817 | 1.000 |
| target_color: green\|yellow vs blue\|purple | 0.022 | 0.017 | 0.004 | 0.841 | 1.000 |
| target_color: green\|yellow vs blue\|grey | 0.010 | -0.007 | 0.017 | 0.460 | 1.000 |
| target_color: green\|yellow vs purple\|grey | 0.002 | 0.011 | -0.009 | 0.595 | 1.000 |
| target_color: green\|grey vs blue\|purple | 0.082 | 0.060 | 0.022 | 0.524 | 1.000 |
| target_color: green\|grey vs blue\|yellow | 0.038 | 0.021 | 0.017 | 0.563 | 1.000 |
| target_color: green\|grey vs purple\|yellow | -0.045 | -0.022 | -0.023 | 0.468 | 1.000 |
| target_color: blue\|purple vs yellow\|grey | 0.047 | 0.068 | -0.021 | 0.429 | 1.000 |
| target_color: blue\|yellow vs purple\|grey | 0.045 | 0.058 | -0.014 | 0.722 | 1.000 |
| target_color: blue\|grey vs purple\|yellow | -0.069 | -0.066 | -0.003 | 0.960 | 1.000 |

</details>


### partial view, iteration 80, 5 vs 5: layer 28

*Source: `results/probe_geometry_7b_fine/partial/tests.json`*

| concept | guessing | untrained | old probe on trained models | refitted probe | split-half cos, untrained | split-half cos, trained | split-half cos, untrained to trained | **noise-corrected cos to untrained** | ... distance runs | ... semantic runs | cos between same-reward runs | cos between cross-reward runs | raw cos to untrained | p (same > cross) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dist | 0.000 | 0.787 | 0.333 | 0.790 | 0.300 | 0.302 | 0.085 | 0.283 | 0.237 | 0.329 | 0.213 | 0.208 | 0.164 | 0.262 |
| target_dir | 0.507 | 0.943 | 0.700 | 0.925 | 0.239 | 0.277 | 0.082 | 0.325 | 0.285 | 0.364 | 0.189 | 0.183 | 0.135 | 0.278 |
| front_match | 0.793 | 1.000 | 0.938 | 1.000 | 0.407 | 0.470 | 0.109 | 0.249 | 0.204 | 0.294 | 0.157 | 0.152 | 0.082 | 0.270 |
| n_targets | 0.634 | 0.893 | 0.702 | 0.890 | 0.384 | 0.397 | 0.174 | 0.446 | 0.431 | 0.462 | 0.271 | 0.265 | 0.238 | 0.270 |
| opt_action | 0.562 | 0.953 | 0.784 | 0.939 | 0.336 | 0.363 | 0.089 | 0.256 | 0.205 | 0.306 | 0.157 | 0.144 | 0.108 | 0.135 |
| facing | 0.501 | 0.997 | 0.722 | 0.985 | 0.739 | 0.712 | 0.439 | 0.605 | 0.574 | 0.635 | 0.350 | 0.349 | 0.326 | 0.381 |
| target_closer | 0.575 | 0.977 | 0.782 | 0.972 | 0.336 | 0.281 | 0.079 | 0.258 | 0.215 | 0.300 | 0.144 | 0.123 | 0.114 | 0.071 |
| target_type | 0.502 | 0.796 | 0.630 | 0.744 | 0.439 | 0.487 | 0.196 | 0.426 | 0.368 | 0.483 | 0.271 | 0.255 | 0.260 | 0.111 |
| target_color | 0.508 | 0.770 | 0.664 | 0.779 | 0.327 | 0.374 | 0.215 | 0.615 | 0.597 | 0.634 | 0.238 | 0.235 | 0.261 | 0.333 |
| target_visible | 0.724 | 1.000 | 0.818 | 0.999 | 0.273 | 0.295 | 0.047 | 0.164 | 0.116 | 0.213 | 0.103 | 0.080 | 0.062 | 0.024 |

<details><summary>drift: 10 reward comparisons, smallest p = 0.111, smallest corrected p = 0.302</summary>

| comparison | distance | semantic | difference | p | corrected p |
|---|---|---|---|---|---|
| dist | 0.135 | 0.193 | -0.058 | 0.135 | 0.397 |
| target_dir | 0.113 | 0.158 | -0.045 | 0.151 | 0.405 |
| front_match | 0.070 | 0.094 | -0.024 | 0.230 | 0.619 |
| n_targets | 0.222 | 0.255 | -0.033 | 0.389 | 0.825 |
| opt_action | 0.090 | 0.125 | -0.035 | 0.111 | 0.325 |
| facing | 0.310 | 0.343 | -0.033 | 0.389 | 0.825 |
| target_closer | 0.112 | 0.115 | -0.003 | 0.937 | 1.000 |
| target_type | 0.228 | 0.293 | -0.065 | 0.159 | 0.421 |
| target_color | 0.230 | 0.292 | -0.062 | 0.119 | 0.302 |
| target_visible | 0.051 | 0.074 | -0.022 | 0.270 | 0.738 |

</details>

<details><summary>overlap: 45 reward comparisons, smallest p = 0.016, smallest corrected p = 0.127</summary>

| comparison | distance | semantic | difference | p | corrected p |
|---|---|---|---|---|---|
| dist~target_dir | 0.024 | 0.024 | -0.000 | 0.944 | 1.000 |
| dist~front_match | 0.006 | 0.005 | 0.001 | 0.690 | 1.000 |
| dist~n_targets | 0.067 | 0.064 | 0.003 | 0.825 | 1.000 |
| dist~opt_action | 0.045 | 0.039 | 0.005 | 0.794 | 1.000 |
| dist~facing | 0.001 | 0.000 | 0.001 | 0.167 | 0.992 |
| dist~target_closer | 0.066 | 0.032 | 0.034 | 0.024 | 0.206 |
| dist~target_type | 0.004 | 0.005 | -0.001 | 0.706 | 1.000 |
| dist~target_color | 0.002 | 0.003 | -0.001 | 0.381 | 1.000 |
| dist~target_visible | 0.007 | 0.007 | 0.001 | 0.897 | 1.000 |
| target_dir~front_match | 0.004 | 0.003 | 0.001 | 0.421 | 1.000 |
| target_dir~n_targets | 0.007 | 0.007 | 0.000 | 0.921 | 1.000 |
| target_dir~opt_action | 0.051 | 0.064 | -0.012 | 0.508 | 1.000 |
| target_dir~facing | 0.001 | 0.001 | 0.000 | 0.849 | 1.000 |
| target_dir~target_closer | 0.022 | 0.005 | 0.017 | 0.016 | 0.270 |
| target_dir~target_type | 0.002 | 0.003 | -0.001 | 0.381 | 1.000 |
| target_dir~target_color | 0.005 | 0.008 | -0.003 | 0.143 | 0.992 |
| target_dir~target_visible | 0.006 | 0.012 | -0.006 | 0.770 | 1.000 |
| front_match~n_targets | 0.003 | 0.001 | 0.002 | 0.032 | 0.452 |
| front_match~opt_action | 0.299 | 0.259 | 0.040 | 0.690 | 1.000 |
| front_match~facing | 0.002 | 0.002 | 0.000 | 0.960 | 1.000 |
| front_match~target_closer | 0.007 | 0.007 | 0.001 | 0.881 | 1.000 |
| front_match~target_type | 0.001 | 0.001 | -0.000 | 1.000 | 1.000 |
| front_match~target_color | 0.002 | 0.002 | 0.000 | 0.794 | 1.000 |
| front_match~target_visible | 0.004 | 0.004 | 0.001 | 0.873 | 1.000 |
| n_targets~opt_action | 0.008 | 0.004 | 0.004 | 0.048 | 0.944 |
| n_targets~facing | 0.001 | 0.001 | -0.000 | 0.929 | 1.000 |
| n_targets~target_closer | 0.005 | 0.003 | 0.002 | 0.500 | 1.000 |
| n_targets~target_type | 0.001 | 0.002 | -0.001 | 0.325 | 1.000 |
| n_targets~target_color | 0.005 | 0.005 | -0.000 | 0.897 | 1.000 |
| n_targets~target_visible | 0.002 | 0.003 | -0.001 | 0.825 | 1.000 |
| opt_action~facing | 0.002 | 0.002 | -0.000 | 0.825 | 1.000 |
| opt_action~target_closer | 0.014 | 0.009 | 0.005 | 0.468 | 1.000 |
| opt_action~target_type | 0.002 | 0.003 | -0.001 | 0.500 | 1.000 |
| opt_action~target_color | 0.005 | 0.005 | -0.001 | 0.579 | 1.000 |
| opt_action~target_visible | 0.002 | 0.004 | -0.002 | 0.254 | 1.000 |
| facing~target_closer | 0.004 | 0.003 | 0.001 | 0.341 | 1.000 |
| facing~target_type | 0.001 | 0.001 | 0.000 | 0.810 | 1.000 |
| facing~target_color | 0.002 | 0.001 | 0.001 | 0.016 | 0.127 |
| facing~target_visible | 0.004 | 0.002 | 0.002 | 0.206 | 1.000 |
| target_closer~target_type | 0.001 | 0.001 | 0.000 | 0.976 | 1.000 |
| target_closer~target_color | 0.005 | 0.004 | 0.001 | 0.810 | 1.000 |
| target_closer~target_visible | 0.002 | 0.001 | 0.000 | 0.817 | 1.000 |
| target_type~target_color | 0.004 | 0.007 | -0.003 | 0.119 | 0.992 |
| target_type~target_visible | 0.000 | 0.001 | -0.001 | 0.341 | 1.000 |
| target_color~target_visible | 0.001 | 0.001 | -0.001 | 0.119 | 0.992 |

</details>

<details><summary>angles: 54 reward comparisons, smallest p = 0.040, smallest corrected p = 0.873</summary>

| comparison | distance | semantic | difference | p | corrected p |
|---|---|---|---|---|---|
| target_dir: ahead\|behind vs left\|right | 0.001 | 0.012 | -0.011 | 0.397 | 1.000 |
| target_dir: ahead\|left vs behind\|right | -0.010 | -0.000 | -0.010 | 0.302 | 1.000 |
| target_dir: ahead\|right vs behind\|left | -0.036 | -0.031 | -0.005 | 0.786 | 1.000 |
| opt_action: TURN_LEFT\|TURN_RIGHT vs MOVE_FORWARD\|PICKUP | 0.017 | 0.008 | 0.009 | 0.492 | 1.000 |
| opt_action: TURN_LEFT\|MOVE_FORWARD vs TURN_RIGHT\|PICKUP | 0.004 | 0.034 | -0.030 | 0.040 | 0.873 |
| opt_action: TURN_LEFT\|PICKUP vs TURN_RIGHT\|MOVE_FORWARD | 0.012 | 0.003 | 0.010 | 0.619 | 1.000 |
| facing: east\|south vs west\|north | 0.151 | 0.149 | 0.002 | 0.992 | 1.000 |
| facing: east\|west vs south\|north | -0.048 | -0.033 | -0.016 | 0.754 | 1.000 |
| facing: east\|north vs south\|west | -0.199 | -0.177 | -0.022 | 0.421 | 1.000 |
| target_color: red\|green vs blue\|purple | -0.004 | 0.009 | -0.013 | 0.524 | 1.000 |
| target_color: red\|green vs blue\|yellow | 0.012 | -0.014 | 0.026 | 0.429 | 1.000 |
| target_color: red\|green vs blue\|grey | 0.018 | 0.017 | 0.001 | 0.905 | 1.000 |
| target_color: red\|green vs purple\|yellow | 0.014 | 0.002 | 0.012 | 0.563 | 1.000 |
| target_color: red\|green vs purple\|grey | -0.015 | -0.003 | -0.013 | 0.389 | 1.000 |
| target_color: red\|green vs yellow\|grey | -0.007 | 0.017 | -0.024 | 0.246 | 1.000 |
| target_color: red\|blue vs green\|purple | -0.016 | -0.028 | 0.011 | 0.405 | 1.000 |
| target_color: red\|blue vs green\|yellow | 0.000 | -0.017 | 0.017 | 0.294 | 1.000 |
| target_color: red\|blue vs green\|grey | -0.044 | -0.039 | -0.004 | 0.825 | 1.000 |
| target_color: red\|blue vs purple\|yellow | 0.009 | 0.002 | 0.007 | 0.786 | 1.000 |
| target_color: red\|blue vs purple\|grey | -0.043 | -0.001 | -0.041 | 0.111 | 1.000 |
| target_color: red\|blue vs yellow\|grey | -0.037 | -0.027 | -0.011 | 0.833 | 1.000 |
| target_color: red\|purple vs green\|blue | -0.007 | -0.017 | 0.011 | 0.714 | 1.000 |
| target_color: red\|purple vs green\|yellow | 0.006 | -0.005 | 0.011 | 0.683 | 1.000 |
| target_color: red\|purple vs green\|grey | -0.007 | 0.013 | -0.020 | 0.476 | 1.000 |
| target_color: red\|purple vs blue\|yellow | 0.019 | -0.002 | 0.021 | 0.540 | 1.000 |
| target_color: red\|purple vs blue\|grey | 0.028 | 0.038 | -0.010 | 0.698 | 1.000 |
| target_color: red\|purple vs yellow\|grey | -0.018 | 0.006 | -0.023 | 0.286 | 1.000 |
| target_color: red\|yellow vs green\|blue | -0.022 | -0.027 | 0.005 | 0.730 | 1.000 |
| target_color: red\|yellow vs green\|purple | -0.001 | -0.018 | 0.017 | 0.405 | 1.000 |
| target_color: red\|yellow vs green\|grey | 0.007 | -0.006 | 0.013 | 0.357 | 1.000 |
| target_color: red\|yellow vs blue\|purple | 0.008 | 0.012 | -0.004 | 0.881 | 1.000 |
| target_color: red\|yellow vs blue\|grey | 0.015 | 0.015 | -0.000 | 0.992 | 1.000 |
| target_color: red\|yellow vs purple\|grey | -0.002 | 0.031 | -0.033 | 0.175 | 1.000 |
| target_color: red\|grey vs green\|blue | -0.033 | -0.044 | 0.012 | 0.508 | 1.000 |
| target_color: red\|grey vs green\|purple | 0.035 | 0.027 | 0.008 | 0.627 | 1.000 |
| target_color: red\|grey vs green\|yellow | -0.005 | -0.009 | 0.004 | 0.833 | 1.000 |
| target_color: red\|grey vs blue\|purple | 0.063 | 0.084 | -0.020 | 0.365 | 1.000 |
| target_color: red\|grey vs blue\|yellow | 0.047 | 0.028 | 0.018 | 0.587 | 1.000 |
| target_color: red\|grey vs purple\|yellow | -0.026 | -0.066 | 0.040 | 0.222 | 1.000 |
| target_color: green\|blue vs purple\|yellow | 0.002 | 0.002 | -0.000 | 1.000 | 1.000 |
| target_color: green\|blue vs purple\|grey | -0.024 | 0.001 | -0.025 | 0.254 | 1.000 |
| target_color: green\|blue vs yellow\|grey | -0.016 | -0.015 | -0.001 | 0.976 | 1.000 |
| target_color: green\|purple vs blue\|yellow | 0.023 | -0.008 | 0.031 | 0.087 | 0.976 |
| target_color: green\|purple vs blue\|grey | 0.039 | 0.053 | -0.015 | 0.492 | 1.000 |
| target_color: green\|purple vs yellow\|grey | -0.001 | 0.026 | -0.027 | 0.373 | 1.000 |
| target_color: green\|yellow vs blue\|purple | 0.015 | 0.010 | 0.005 | 0.595 | 1.000 |
| target_color: green\|yellow vs blue\|grey | -0.012 | -0.020 | 0.007 | 0.730 | 1.000 |
| target_color: green\|yellow vs purple\|grey | 0.008 | 0.031 | -0.023 | 0.421 | 1.000 |
| target_color: green\|grey vs blue\|purple | 0.049 | 0.047 | 0.002 | 0.960 | 1.000 |
| target_color: green\|grey vs blue\|yellow | 0.025 | 0.007 | 0.018 | 0.460 | 1.000 |
| target_color: green\|grey vs purple\|yellow | -0.021 | -0.025 | 0.004 | 0.897 | 1.000 |
| target_color: blue\|purple vs yellow\|grey | 0.034 | 0.036 | -0.002 | 0.952 | 1.000 |
| target_color: blue\|yellow vs purple\|grey | 0.047 | 0.031 | 0.015 | 0.103 | 0.976 |
| target_color: blue\|grey vs purple\|yellow | -0.041 | -0.055 | 0.015 | 0.722 | 1.000 |

</details>


<a id="d18"></a>

## D18. All-pairs CKA matrix: group means at every layer (89 full-view models)

*Source: `results/cka_matrix_7b_v2/full/groups_thr80.json`*

21 models at or above 80% success, 68 below. Pairs: 210 / 2278 / 1428. Mean (SD).

| layer | both ≥ 80% | both < 80% | one of each |
|---|---|---|---|
| 0 | – | – | – |
| 1 | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) |
| 2 | 0.997 (0.001) | 0.998 (0.001) | 0.997 (0.001) |
| 3 | 0.995 (0.003) | 0.997 (0.002) | 0.996 (0.003) |
| 4 | 0.995 (0.003) | 0.996 (0.001) | 0.995 (0.002) |
| 5 | 0.992 (0.006) | 0.996 (0.003) | 0.993 (0.006) |
| 6 | 0.989 (0.006) | 0.992 (0.004) | 0.990 (0.006) |
| 7 | 0.993 (0.004) | 0.995 (0.003) | 0.993 (0.004) |
| 8 | 0.992 (0.004) | 0.995 (0.003) | 0.993 (0.004) |
| 9 | 0.991 (0.005) | 0.993 (0.003) | 0.992 (0.004) |
| 10 | 0.988 (0.006) | 0.992 (0.004) | 0.990 (0.005) |
| 11 | 0.985 (0.007) | 0.989 (0.005) | 0.986 (0.005) |
| 12 | 0.980 (0.007) | 0.984 (0.006) | 0.981 (0.006) |
| 13 | 0.978 (0.010) | 0.984 (0.006) | 0.981 (0.008) |
| 14 | 0.948 (0.023) | 0.953 (0.017) | 0.949 (0.020) |
| 15 | 0.906 (0.045) | 0.912 (0.035) | 0.905 (0.041) |
| 16 | 0.860 (0.059) | 0.864 (0.060) | 0.856 (0.059) |
| 17 | 0.761 (0.075) | 0.764 (0.089) | 0.741 (0.079) |
| 18 | 0.824 (0.059) | 0.783 (0.088) | 0.760 (0.065) |
| 19 | 0.861 (0.083) | 0.850 (0.069) | 0.746 (0.119) |
| 20 | 0.873 (0.064) | 0.855 (0.066) | 0.785 (0.093) |
| 21 | 0.872 (0.055) | 0.854 (0.070) | 0.788 (0.082) |
| 22 | 0.864 (0.054) | 0.839 (0.069) | 0.784 (0.078) |
| 23 | 0.850 (0.054) | 0.824 (0.071) | 0.771 (0.072) |
| 24 | 0.835 (0.058) | 0.812 (0.072) | 0.759 (0.073) |
| 25 | 0.833 (0.060) | 0.807 (0.074) | 0.753 (0.077) |
| 26 | 0.820 (0.063) | 0.789 (0.077) | 0.736 (0.079) |
| 27 | 0.803 (0.065) | 0.759 (0.080) | 0.707 (0.082) |
| 28 | 0.758 (0.079) | 0.729 (0.090) | 0.666 (0.087) |


<a id="d19"></a>

## D19. Tabular Q-learning study (Sandra)

From branch `sandra`, commit `1387776`. These are that branch's published summaries; its raw training logs are in Sandra's local archive, so we have not recomputed them.

<details><summary>Learning: every condition and checkpoint (means over 10 rooms x 10 seeds) (80 rows)</summary>

*Source: `origin/sandra:artifacts/learning/aggregate_learning.csv`*

| gamma | reward | interactions | success_mean | success_room_sd | success_mean_seed_sd | success_seed_mean_sd | sparse_reward_mean | sparse_reward_room_sd | sparse_reward_mean_seed_sd | sparse_reward_seed_mean_sd | discounted_return_mean | discounted_return_room_sd | discounted_return_mean_seed_sd | discounted_return_seed_mean_sd | episode_return_mean | episode_return_room_sd | episode_return_mean_seed_sd | episode_return_seed_mean_sd | length_mean | length_room_sd | length_mean_seed_sd | length_seed_mean_sd | successful_length_mean | successful_length_room_sd | successful_length_mean_seed_sd | successful_length_seed_mean_sd | full_matches_mean | full_matches_room_sd | full_matches_mean_seed_sd | full_matches_seed_mean_sd | partial_matches_mean | partial_matches_room_sd | partial_matches_mean_seed_sd | partial_matches_seed_mean_sd | additional_full_mean | additional_full_room_sd | additional_full_mean_seed_sd | additional_full_seed_mean_sd | additional_partial_mean | additional_partial_room_sd | additional_partial_mean_seed_sd | additional_partial_seed_mean_sd | wrong_pickups_mean | wrong_pickups_room_sd | wrong_pickups_mean_seed_sd | wrong_pickups_seed_mean_sd | wrong_drops_mean | wrong_drops_room_sd | wrong_drops_mean_seed_sd | wrong_drops_seed_mean_sd | reward_optimal_mean | reward_optimal_room_sd | reward_optimal_mean_seed_sd | reward_optimal_seed_mean_sd | shaped_gap_mean | shaped_gap_room_sd | shaped_gap_mean_seed_sd | shaped_gap_seed_mean_sd | task_regret_mean | task_regret_room_sd | task_regret_mean_seed_sd | task_regret_seed_mean_sd | q_states_mean | q_states_room_sd | q_states_mean_seed_sd | q_states_seed_mean_sd | training_seconds_mean | training_seconds_room_sd | training_seconds_mean_seed_sd | training_seconds_seed_mean_sd | completed_episodes_mean | completed_episodes_room_sd | completed_episodes_mean_seed_sd | completed_episodes_seed_mean_sd | incomplete_episode_actions_mean | incomplete_episode_actions_room_sd | incomplete_episode_actions_mean_seed_sd | incomplete_episode_actions_seed_mean_sd | cumulative_train_regret_mean | cumulative_train_regret_room_sd | cumulative_train_regret_mean_seed_sd | cumulative_train_regret_seed_mean_sd | average_train_regret_mean | average_train_regret_room_sd | average_train_regret_mean_seed_sd | average_train_regret_seed_mean_sd | cumulative_original_regret_mean | cumulative_original_regret_room_sd | cumulative_original_regret_mean_seed_sd | cumulative_original_regret_seed_mean_sd | average_original_regret_mean | average_original_regret_room_sd | average_original_regret_mean_seed_sd | average_original_regret_seed_mean_sd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | sparse | 0 | 0.194 | 0.157 | 0.058 | 0.017 | 0.109 | 0.111 | 0.036 | 0.011 | 0.109 | 0.111 | 0.036 | 0.011 | 0.109 | 0.111 | 0.036 | 0.011 | 44.133 | 5.233 | 1.679 | 0.517 | 28.746 | 6.914 | 5.184 | 1.913 | 0.422 | 0.267 | 0.079 | 0.040 | 0.078 | 0.206 | 0.018 | 0.014 | 0.021 | 0.033 | 0.014 | 0.009 | 0.062 | 0.158 | 0.013 | 0.010 | 0.884 | 0.486 | 0.171 | 0.087 | 0.713 | 0.407 | 0.158 | 0.078 | 0.005 | 0.015 | 0.004 | 0.003 | 0.794 | 0.081 | 0.036 | 0.011 | 0.794 | 0.081 | 0.036 | 0.011 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |  |  |  | 0.000 | 0.000 | 0.000 | 0.000 |  |  |  |  |
| 1 | sparse | 10000 | 0.542 | 0.464 | 0.072 | 0.045 | 0.466 | 0.437 | 0.067 | 0.041 | 0.466 | 0.437 | 0.067 | 0.041 | 0.466 | 0.437 | 0.067 | 0.041 | 26.566 | 21.274 | 3.291 | 1.977 | 18.326 | 13.668 | 4.840 | 1.758 | 0.598 | 0.414 | 0.078 | 0.045 | 0.068 | 0.178 | 0.020 | 0.013 | 0.000 | 0.001 | 0.001 | 0.001 | 0.056 | 0.140 | 0.016 | 0.010 | 0.607 | 0.647 | 0.187 | 0.061 | 0.500 | 0.536 | 0.170 | 0.055 | 0.180 | 0.322 | 0.132 | 0.042 | 0.436 | 0.403 | 0.067 | 0.041 | 0.436 | 0.403 | 0.067 | 0.041 | 4806.000 | 991.230 | 140.356 | 58.990 | 0.030 | 0.007 | 0.005 | 0.002 | 230.600 | 34.852 | 3.716 | 1.861 | 22.270 | 5.044 | 13.545 | 2.676 | 179.752 | 5.468 | 0.526 | 0.201 | 0.791 | 0.084 | 0.012 | 0.005 | 179.752 | 5.468 | 0.526 | 0.201 | 0.791 | 0.084 | 0.012 | 0.005 |
| 1 | sparse | 25000 | 0.667 | 0.434 | 0.078 | 0.041 | 0.567 | 0.412 | 0.068 | 0.033 | 0.567 | 0.412 | 0.068 | 0.033 | 0.567 | 0.412 | 0.068 | 0.033 | 21.743 | 20.098 | 3.312 | 1.604 | 16.820 | 14.889 | 3.810 | 2.086 | 0.702 | 0.401 | 0.068 | 0.035 | 0.078 | 0.202 | 0.018 | 0.013 | 0.000 | 0.001 | 0.001 | 0.001 | 0.062 | 0.155 | 0.015 | 0.010 | 0.432 | 0.575 | 0.173 | 0.061 | 0.362 | 0.478 | 0.157 | 0.052 | 0.210 | 0.311 | 0.187 | 0.057 | 0.335 | 0.376 | 0.068 | 0.033 | 0.335 | 0.376 | 0.068 | 0.033 | 8957.640 | 2330.524 | 220.814 | 93.264 | 0.073 | 0.017 | 0.008 | 0.003 | 594.390 | 113.744 | 8.646 | 2.829 | 21.420 | 4.081 | 14.550 | 3.589 | 448.534 | 12.637 | 1.062 | 0.269 | 0.773 | 0.105 | 0.011 | 0.003 | 448.534 | 12.637 | 1.062 | 0.269 | 0.773 | 0.105 | 0.011 | 0.003 |
| 1 | sparse | 50000 | 0.721 | 0.450 | 0.015 | 0.010 | 0.620 | 0.411 | 0.027 | 0.008 | 0.620 | 0.411 | 0.027 | 0.008 | 0.620 | 0.411 | 0.027 | 0.008 | 19.194 | 19.951 | 1.407 | 0.425 | 14.789 | 13.155 | 2.838 | 1.589 | 0.746 | 0.409 | 0.022 | 0.011 | 0.061 | 0.166 | 0.020 | 0.016 | 0 | 0.000 | 0.000 | 0.000 | 0.049 | 0.129 | 0.016 | 0.012 | 0.357 | 0.596 | 0.064 | 0.054 | 0.295 | 0.492 | 0.054 | 0.044 | 0.170 | 0.306 | 0.158 | 0.067 | 0.283 | 0.379 | 0.027 | 0.008 | 0.283 | 0.379 | 0.027 | 0.008 | 13759.030 | 4158.218 | 327.737 | 152.992 | 0.146 | 0.032 | 0.011 | 0.005 | 1287.020 | 367.046 | 15.286 | 6.727 | 19.310 | 3.770 | 12.608 | 3.472 | 888.324 | 22.004 | 1.871 | 0.823 | 0.727 | 0.149 | 0.009 | 0.004 | 888.324 | 22.004 | 1.871 | 0.823 | 0.727 | 0.149 | 0.009 | 0.004 |
| 1 | sparse | 100000 | 0.826 | 0.346 | 0.087 | 0.054 | 0.685 | 0.337 | 0.069 | 0.034 | 0.685 | 0.337 | 0.069 | 0.034 | 0.685 | 0.337 | 0.069 | 0.034 | 16.177 | 16.540 | 3.277 | 1.590 | 13.613 | 12.193 | 2.993 | 0.977 | 0.838 | 0.322 | 0.082 | 0.049 | 0.062 | 0.191 | 0.028 | 0.026 | 0 | 0.000 | 0.000 | 0.000 | 0.048 | 0.150 | 0.022 | 0.020 | 0.236 | 0.483 | 0.133 | 0.094 | 0.189 | 0.382 | 0.110 | 0.076 | 0.160 | 0.306 | 0.148 | 0.070 | 0.217 | 0.305 | 0.069 | 0.034 | 0.217 | 0.305 | 0.069 | 0.034 | 19858.680 | 7081.575 | 548.003 | 146.912 | 0.294 | 0.065 | 0.016 | 0.006 | 3396.870 | 1837.197 | 92.459 | 30.628 | 14.800 | 6.472 | 11.413 | 4.509 | 1705.548 | 64.778 | 8.570 | 2.837 | 0.603 | 0.227 | 0.016 | 0.005 | 1705.548 | 64.778 | 8.570 | 2.837 | 0.603 | 0.227 | 0.016 | 0.005 |
| 1 | sparse | 200000 | 0.991 | 0.029 | 0.029 | 0.029 | 0.775 | 0.215 | 0.046 | 0.016 | 0.775 | 0.215 | 0.046 | 0.016 | 0.775 | 0.215 | 0.046 | 0.016 | 12.207 | 11.563 | 2.426 | 0.929 | 12.080 | 11.208 | 2.415 | 1.122 | 0.991 | 0.029 | 0.029 | 0.029 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.035 | 0.094 | 0.065 | 0.048 | 0.035 | 0.094 | 0.063 | 0.047 | 0.200 | 0.309 | 0.181 | 0.082 | 0.128 | 0.181 | 0.046 | 0.016 | 0.128 | 0.181 | 0.046 | 0.016 | 23900.550 | 10229.903 | 1190.767 | 436.726 | 0.593 | 0.131 | 0.023 | 0.008 | 13457.380 | 10859.632 | 1076.085 | 426.123 | 6.160 | 5.304 | 4.409 | 2.233 | 2881.155 | 368.984 | 92.914 | 33.786 | 0.355 | 0.247 | 0.035 | 0.012 | 2881.155 | 368.984 | 92.914 | 33.786 | 0.355 | 0.247 | 0.035 | 0.012 |
| 1 | sparse | 500000 | 1 | 0.000 | 0.000 | 0.000 | 0.784 | 0.202 | 0.041 | 0.019 | 0.784 | 0.202 | 0.041 | 0.019 | 0.784 | 0.202 | 0.041 | 0.019 | 11.740 | 11.017 | 2.238 | 1.050 | 11.740 | 11.017 | 2.238 | 1.050 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.030 | 0.095 | 0.048 | 0.048 | 0.030 | 0.095 | 0.048 | 0.048 | 0.250 | 0.321 | 0.226 | 0.118 | 0.118 | 0.168 | 0.041 | 0.019 | 0.118 | 0.168 | 0.041 | 0.019 | 24633.870 | 11255.660 | 1505.469 | 646.729 | 1.464 | 0.314 | 0.039 | 0.020 | 59686.660 | 49659.012 | 6811.493 | 2856.064 | 6.340 | 5.504 | 5.233 | 2.293 | 5100.334 | 1600.636 | 599.465 | 240.199 | 0.189 | 0.197 | 0.041 | 0.018 | 5100.334 | 1600.636 | 599.465 | 240.199 | 0.189 | 0.197 | 0.041 | 0.018 |
| 1 | sparse | 1000000 | 1 | 0.000 | 0.000 | 0.000 | 0.789 | 0.201 | 0.040 | 0.020 | 0.789 | 0.201 | 0.040 | 0.020 | 0.789 | 0.201 | 0.040 | 0.020 | 11.470 | 10.935 | 2.175 | 1.103 | 11.470 | 10.935 | 2.175 | 1.103 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.053 | 0.138 | 0.098 | 0.070 | 0.053 | 0.138 | 0.098 | 0.070 | 0.300 | 0.350 | 0.233 | 0.094 | 0.113 | 0.166 | 0.040 | 0.020 | 0.113 | 0.166 | 0.040 | 0.020 | 25339.780 | 12269.214 | 1704.209 | 727.062 | 2.911 | 0.621 | 0.057 | 0.022 | 138991.320 | 114748.031 | 15887.515 | 6298.970 | 4.720 | 3.664 | 3.596 | 1.685 | 8610.123 | 3751.559 | 1421.384 | 539.165 | 0.155 | 0.184 | 0.040 | 0.019 | 8610.123 | 3751.559 | 1421.384 | 539.165 | 0.155 | 0.184 | 0.040 | 0.019 |
| 1 | distance | 0 | 0.194 | 0.157 | 0.058 | 0.017 | 0.109 | 0.111 | 0.036 | 0.011 | 0.187 | 0.109 | 0.089 | 0.029 | 0.187 | 0.109 | 0.089 | 0.029 | 44.133 | 5.233 | 1.679 | 0.517 | 28.746 | 6.914 | 5.184 | 1.913 | 0.422 | 0.267 | 0.079 | 0.040 | 0.078 | 0.206 | 0.018 | 0.014 | 0.021 | 0.033 | 0.014 | 0.009 | 0.062 | 0.158 | 0.013 | 0.010 | 0.884 | 0.486 | 0.171 | 0.087 | 0.713 | 0.407 | 0.158 | 0.078 | 0.005 | 0.015 | 0.004 | 0.003 | 1.216 | 0.113 | 0.089 | 0.029 | 0.794 | 0.081 | 0.036 | 0.011 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |  |  |  | 0.000 | 0.000 | 0.000 | 0.000 |  |  |  |  |
| 1 | distance | 10000 | 0.772 | 0.268 | 0.068 | 0.030 | 0.642 | 0.310 | 0.068 | 0.023 | 1.081 | 0.374 | 0.084 | 0.030 | 1.081 | 0.374 | 0.084 | 0.030 | 18.270 | 15.450 | 3.335 | 1.127 | 12.265 | 9.436 | 2.796 | 0.955 | 0.944 | 0.114 | 0.046 | 0.019 | 0.036 | 0.096 | 0.018 | 0.012 | 0.011 | 0.014 | 0.016 | 0.010 | 0.031 | 0.080 | 0.015 | 0.010 | 0.356 | 0.408 | 0.243 | 0.118 | 0.297 | 0.342 | 0.222 | 0.112 | 0.318 | 0.333 | 0.204 | 0.095 | 0.322 | 0.338 | 0.084 | 0.030 | 0.261 | 0.274 | 0.068 | 0.023 | 4916.360 | 989.624 | 159.304 | 45.760 | 0.038 | 0.008 | 0.005 | 0.002 | 232.830 | 35.824 | 4.343 | 1.533 | 22.570 | 4.464 | 14.813 | 4.981 | 276.010 | 54.496 | 4.441 | 1.294 | 1.185 | 0.113 | 0.030 | 0.007 | 179.443 | 5.375 | 0.579 | 0.165 | 0.783 | 0.086 | 0.014 | 0.004 |
| 1 | distance | 25000 | 0.833 | 0.253 | 0.067 | 0.033 | 0.699 | 0.308 | 0.065 | 0.033 | 1.163 | 0.362 | 0.079 | 0.040 | 1.163 | 0.362 | 0.079 | 0.040 | 15.476 | 15.446 | 3.217 | 1.612 | 11.960 | 10.459 | 2.504 | 1.243 | 0.995 | 0.023 | 0.025 | 0.015 | 0.027 | 0.072 | 0.014 | 0.010 | 0.011 | 0.023 | 0.011 | 0.008 | 0.023 | 0.062 | 0.013 | 0.008 | 0.385 | 0.653 | 0.160 | 0.091 | 0.325 | 0.569 | 0.134 | 0.081 | 0.381 | 0.376 | 0.261 | 0.110 | 0.240 | 0.330 | 0.079 | 0.040 | 0.204 | 0.276 | 0.065 | 0.033 | 9484.420 | 2353.830 | 215.314 | 67.705 | 0.092 | 0.019 | 0.008 | 0.002 | 612.020 | 124.672 | 8.879 | 2.584 | 22.760 | 3.364 | 13.989 | 3.796 | 671.585 | 126.113 | 7.773 | 3.139 | 1.107 | 0.129 | 0.022 | 0.007 | 445.872 | 12.191 | 1.138 | 0.468 | 0.749 | 0.112 | 0.010 | 0.003 |
| 1 | distance | 50000 | 0.838 | 0.291 | 0.073 | 0.052 | 0.716 | 0.310 | 0.070 | 0.042 | 1.199 | 0.341 | 0.076 | 0.044 | 1.199 | 0.341 | 0.076 | 0.044 | 14.573 | 15.311 | 3.442 | 1.990 | 11.655 | 11.278 | 2.346 | 1.103 | 1.003 | 0.007 | 0.007 | 0.006 | 0.008 | 0.022 | 0.007 | 0.005 | 0.005 | 0.013 | 0.007 | 0.004 | 0.008 | 0.022 | 0.007 | 0.005 | 0.246 | 0.447 | 0.103 | 0.062 | 0.132 | 0.265 | 0.062 | 0.027 | 0.275 | 0.317 | 0.258 | 0.097 | 0.204 | 0.316 | 0.076 | 0.044 | 0.186 | 0.284 | 0.070 | 0.042 | 15429.860 | 4479.767 | 312.812 | 130.489 | 0.184 | 0.038 | 0.010 | 0.002 | 1375.370 | 408.498 | 18.709 | 8.086 | 17.780 | 2.869 | 13.608 | 2.296 | 1265.387 | 214.421 | 11.595 | 5.320 | 0.956 | 0.179 | 0.017 | 0.008 | 875.095 | 21.659 | 2.473 | 1.164 | 0.675 | 0.148 | 0.010 | 0.004 |
| 1 | distance | 100000 | 0.920 | 0.253 | 0.042 | 0.042 | 0.799 | 0.239 | 0.044 | 0.029 | 1.299 | 0.239 | 0.044 | 0.029 | 1.299 | 0.239 | 0.044 | 0.029 | 10.500 | 11.669 | 2.162 | 1.379 | 7.860 | 4.325 | 0.911 | 0.551 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.100 | 0.316 | 0.000 | 0.000 | 0.020 | 0.063 | 0.042 | 0.042 | 0.240 | 0.310 | 0.249 | 0.107 | 0.104 | 0.222 | 0.044 | 0.029 | 0.104 | 0.222 | 0.044 | 0.029 | 22862.320 | 7984.803 | 536.048 | 259.614 | 0.365 | 0.080 | 0.015 | 0.004 | 3899.160 | 1995.967 | 111.426 | 37.978 | 14.500 | 6.883 | 11.697 | 3.833 | 2185.840 | 275.722 | 20.827 | 7.021 | 0.649 | 0.228 | 0.021 | 0.006 | 1637.795 | 60.192 | 10.455 | 3.306 | 0.496 | 0.182 | 0.015 | 0.004 |
| 1 | distance | 200000 | 1 | 0.000 | 0.000 | 0.000 | 0.857 | 0.086 | 0.022 | 0.009 | 1.357 | 0.086 | 0.022 | 0.009 | 1.357 | 0.086 | 0.022 | 0.009 | 7.780 | 4.664 | 1.224 | 0.494 | 7.780 | 4.664 | 1.224 | 0.494 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.080 | 0.253 | 0.042 | 0.042 | 0.080 | 0.253 | 0.042 | 0.042 | 0.300 | 0.327 | 0.272 | 0.105 | 0.046 | 0.055 | 0.022 | 0.009 | 0.046 | 0.055 | 0.022 | 0.009 | 25920.250 | 9977.142 | 671.599 | 325.175 | 0.711 | 0.155 | 0.020 | 0.009 | 15889.010 | 10592.147 | 979.291 | 247.889 | 3.360 | 2.281 | 2.301 | 0.695 | 3181.237 | 341.596 | 92.669 | 18.989 | 0.277 | 0.164 | 0.028 | 0.006 | 2589.467 | 267.126 | 88.090 | 17.898 | 0.230 | 0.140 | 0.024 | 0.005 |
| 1 | distance | 500000 | 1 | 0.000 | 0.000 | 0.000 | 0.879 | 0.058 | 0.015 | 0.003 | 1.379 | 0.058 | 0.015 | 0.003 | 1.379 | 0.058 | 0.015 | 0.003 | 6.610 | 3.154 | 0.833 | 0.160 | 6.610 | 3.154 | 0.833 | 0.160 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.002 | 0.006 | 0.006 | 0.006 | 0.002 | 0.006 | 0.006 | 0.006 | 0.380 | 0.319 | 0.331 | 0.114 | 0.024 | 0.024 | 0.015 | 0.003 | 0.024 | 0.024 | 0.015 | 0.003 | 26279.890 | 10314.869 | 714.028 | 277.332 | 1.712 | 0.365 | 0.036 | 0.016 | 69857.990 | 45498.061 | 6186.232 | 989.087 | 3.420 | 2.169 | 2.108 | 0.547 | 4499.557 | 746.442 | 561.251 | 82.365 | 0.093 | 0.056 | 0.021 | 0.006 | 3906.147 | 822.841 | 557.667 | 80.092 | 0.082 | 0.052 | 0.020 | 0.005 |
| 1 | distance | 1000000 | 1 | 0.000 | 0.000 | 0.000 | 0.884 | 0.055 | 0.015 | 0.003 | 1.384 | 0.055 | 0.015 | 0.003 | 1.384 | 0.055 | 0.015 | 0.003 | 6.330 | 2.988 | 0.801 | 0.189 | 6.330 | 2.988 | 0.801 | 0.189 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.008 | 0.026 | 0.013 | 0.013 | 0.008 | 0.026 | 0.013 | 0.013 | 0.470 | 0.350 | 0.323 | 0.125 | 0.019 | 0.019 | 0.015 | 0.003 | 0.019 | 0.019 | 0.015 | 0.003 | 26742.960 | 10760.027 | 794.777 | 254.912 | 3.366 | 0.707 | 0.064 | 0.022 | 162613.650 | 102570.959 | 13915.427 | 2160.430 | 3.180 | 2.009 | 2.726 | 0.977 | 6390.027 | 1478.587 | 1266.211 | 191.920 | 0.057 | 0.037 | 0.016 | 0.004 | 5794.290 | 1596.996 | 1261.560 | 189.198 | 0.053 | 0.035 | 0.016 | 0.004 |
| 1 | distance_strong | 0 | 0.194 | 0.157 | 0.058 | 0.017 | 0.109 | 0.111 | 0.036 | 0.011 | 0.421 | 0.519 | 0.272 | 0.094 | 0.421 | 0.519 | 0.272 | 0.094 | 44.133 | 5.233 | 1.679 | 0.517 | 28.746 | 6.914 | 5.184 | 1.913 | 0.422 | 0.267 | 0.079 | 0.040 | 0.078 | 0.206 | 0.018 | 0.014 | 0.021 | 0.033 | 0.014 | 0.009 | 0.062 | 0.158 | 0.013 | 0.010 | 0.884 | 0.486 | 0.171 | 0.087 | 0.713 | 0.407 | 0.158 | 0.078 | 0.005 | 0.015 | 0.004 | 0.003 | 2.481 | 0.539 | 0.272 | 0.094 | 0.794 | 0.081 | 0.036 | 0.011 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |  |  |  | 0.000 | 0.000 | 0.000 | 0.000 |  |  |  |  |
| 1 | distance_strong | 10000 | 0.772 | 0.268 | 0.068 | 0.030 | 0.642 | 0.310 | 0.068 | 0.023 | 2.400 | 0.570 | 0.140 | 0.052 | 2.400 | 0.570 | 0.140 | 0.052 | 18.271 | 15.448 | 3.341 | 1.128 | 12.266 | 9.434 | 2.808 | 0.955 | 0.944 | 0.114 | 0.046 | 0.019 | 0.036 | 0.096 | 0.018 | 0.012 | 0.011 | 0.014 | 0.016 | 0.010 | 0.031 | 0.080 | 0.015 | 0.010 | 0.356 | 0.408 | 0.243 | 0.118 | 0.297 | 0.342 | 0.222 | 0.112 | 0.331 | 0.337 | 0.204 | 0.093 | 0.503 | 0.535 | 0.140 | 0.052 | 0.261 | 0.274 | 0.068 | 0.023 | 4916.360 | 989.624 | 159.304 | 45.760 | 0.039 | 0.008 | 0.006 | 0.003 | 232.830 | 35.824 | 4.343 | 1.533 | 22.570 | 4.464 | 14.813 | 4.981 | 565.711 | 207.185 | 16.913 | 5.078 | 2.391 | 0.502 | 0.088 | 0.017 | 179.443 | 5.375 | 0.579 | 0.165 | 0.783 | 0.086 | 0.014 | 0.004 |
| 1 | distance_strong | 25000 | 0.833 | 0.253 | 0.067 | 0.033 | 0.700 | 0.309 | 0.065 | 0.033 | 2.556 | 0.528 | 0.122 | 0.063 | 2.556 | 0.528 | 0.122 | 0.063 | 15.416 | 15.493 | 3.197 | 1.616 | 11.900 | 10.505 | 2.484 | 1.252 | 0.995 | 0.023 | 0.025 | 0.015 | 0.027 | 0.072 | 0.014 | 0.010 | 0.011 | 0.023 | 0.011 | 0.008 | 0.023 | 0.062 | 0.013 | 0.008 | 0.385 | 0.653 | 0.160 | 0.091 | 0.325 | 0.569 | 0.134 | 0.081 | 0.421 | 0.382 | 0.266 | 0.112 | 0.347 | 0.497 | 0.122 | 0.063 | 0.202 | 0.277 | 0.065 | 0.033 | 9485.160 | 2355.140 | 220.364 | 67.726 | 0.097 | 0.021 | 0.012 | 0.005 | 611.740 | 124.295 | 8.689 | 3.075 | 22.530 | 3.149 | 13.873 | 3.544 | 1349.040 | 478.681 | 28.116 | 12.087 | 2.185 | 0.420 | 0.058 | 0.020 | 445.921 | 12.199 | 1.116 | 0.502 | 0.749 | 0.111 | 0.010 | 0.004 |
| 1 | distance_strong | 50000 | 0.847 | 0.277 | 0.077 | 0.057 | 0.726 | 0.301 | 0.071 | 0.047 | 2.657 | 0.439 | 0.099 | 0.060 | 2.657 | 0.439 | 0.099 | 0.060 | 14.076 | 14.900 | 3.471 | 2.253 | 11.426 | 11.291 | 2.349 | 1.288 | 1.003 | 0.007 | 0.007 | 0.005 | 0.008 | 0.022 | 0.007 | 0.005 | 0.005 | 0.013 | 0.006 | 0.004 | 0.008 | 0.022 | 0.007 | 0.005 | 0.231 | 0.429 | 0.103 | 0.067 | 0.127 | 0.264 | 0.063 | 0.027 | 0.284 | 0.334 | 0.232 | 0.078 | 0.246 | 0.414 | 0.099 | 0.060 | 0.177 | 0.275 | 0.071 | 0.047 | 15435.670 | 4475.091 | 319.007 | 147.349 | 0.190 | 0.042 | 0.016 | 0.006 | 1378.790 | 412.069 | 17.954 | 10.120 | 17.490 | 2.859 | 15.088 | 4.475 | 2434.917 | 805.753 | 39.985 | 16.139 | 1.796 | 0.382 | 0.040 | 0.017 | 874.881 | 21.436 | 2.304 | 1.006 | 0.673 | 0.149 | 0.009 | 0.005 |
| 1 | distance_strong | 100000 | 0.900 | 0.316 | 0.000 | 0.000 | 0.788 | 0.283 | 0.014 | 0.006 | 2.788 | 0.283 | 0.014 | 0.006 | 2.788 | 0.283 | 0.014 | 0.006 | 11.010 | 13.737 | 0.750 | 0.314 | 6.789 | 3.440 | 0.833 | 0.349 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.100 | 0.316 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.260 | 0.310 | 0.261 | 0.084 | 0.115 | 0.267 | 0.014 | 0.006 | 0.115 | 0.267 | 0.014 | 0.006 | 22974.610 | 7956.230 | 539.475 | 219.009 | 0.373 | 0.083 | 0.022 | 0.009 | 3917.120 | 2004.859 | 106.214 | 38.318 | 10.590 | 5.436 | 9.067 | 3.899 | 3832.998 | 1040.718 | 60.640 | 17.629 | 1.107 | 0.391 | 0.037 | 0.010 | 1637.057 | 60.771 | 10.402 | 3.131 | 0.495 | 0.184 | 0.015 | 0.004 |
| 1 | distance_strong | 200000 | 1 | 0.000 | 0.000 | 0.000 | 0.853 | 0.107 | 0.033 | 0.023 | 2.853 | 0.107 | 0.033 | 0.023 | 2.853 | 0.107 | 0.033 | 0.023 | 7.990 | 5.814 | 1.822 | 1.247 | 7.990 | 5.814 | 1.822 | 1.247 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.080 | 0.253 | 0.042 | 0.042 | 0.080 | 0.253 | 0.042 | 0.042 | 0.390 | 0.370 | 0.274 | 0.099 | 0.049 | 0.081 | 0.033 | 0.023 | 0.049 | 0.081 | 0.033 | 0.023 | 26061.690 | 9861.265 | 669.847 | 297.583 | 0.722 | 0.159 | 0.029 | 0.013 | 16004.380 | 10669.379 | 922.098 | 312.842 | 3.940 | 2.806 | 2.891 | 0.785 | 4964.316 | 1065.196 | 122.242 | 29.804 | 0.424 | 0.269 | 0.044 | 0.018 | 2587.156 | 295.456 | 86.794 | 27.047 | 0.234 | 0.157 | 0.027 | 0.011 |
| 1 | distance_strong | 500000 | 1 | 0.000 | 0.000 | 0.000 | 0.883 | 0.058 | 0.013 | 0.005 | 2.883 | 0.058 | 0.013 | 0.005 | 2.883 | 0.058 | 0.013 | 0.005 | 6.360 | 3.136 | 0.703 | 0.259 | 6.360 | 3.136 | 0.703 | 0.259 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.500 | 0.323 | 0.369 | 0.133 | 0.019 | 0.024 | 0.013 | 0.005 | 0.019 | 0.024 | 0.013 | 0.005 | 26460.140 | 10240.242 | 674.917 | 318.434 | 1.723 | 0.363 | 0.056 | 0.024 | 71460.810 | 45810.293 | 5721.164 | 1895.320 | 3.410 | 2.674 | 4.129 | 1.478 | 6177.516 | 1137.141 | 548.538 | 169.902 | 0.122 | 0.076 | 0.026 | 0.011 | 3792.612 | 921.310 | 528.128 | 176.908 | 0.081 | 0.058 | 0.021 | 0.008 |
| 1 | distance_strong | 1000000 | 1 | 0.000 | 0.000 | 0.000 | 0.889 | 0.055 | 0.011 | 0.003 | 2.889 | 0.055 | 0.011 | 0.003 | 2.889 | 0.055 | 0.011 | 0.003 | 6.040 | 2.981 | 0.595 | 0.184 | 6.040 | 2.981 | 0.595 | 0.184 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.004 | 0.012 | 0.009 | 0.009 | 0.004 | 0.012 | 0.009 | 0.009 | 0.650 | 0.360 | 0.290 | 0.085 | 0.014 | 0.019 | 0.011 | 0.003 | 0.014 | 0.019 | 0.011 | 0.003 | 26988.870 | 10767.159 | 736.256 | 350.013 | 3.396 | 0.699 | 0.088 | 0.049 | 167582.110 | 103243.102 | 11628.492 | 3687.850 | 3.200 | 2.532 | 2.515 | 0.918 | 7816.281 | 1640.795 | 1107.085 | 324.536 | 0.067 | 0.043 | 0.016 | 0.004 | 5421.030 | 1782.309 | 1084.561 | 331.065 | 0.050 | 0.037 | 0.014 | 0.004 |
| 1 | semantic | 0 | 0.194 | 0.157 | 0.058 | 0.017 | 0.109 | 0.111 | 0.036 | 0.011 | 0.093 | 0.243 | 0.065 | 0.026 | 0.093 | 0.243 | 0.065 | 0.026 | 44.133 | 5.233 | 1.679 | 0.517 | 28.746 | 6.914 | 5.184 | 1.913 | 0.422 | 0.267 | 0.079 | 0.040 | 0.078 | 0.206 | 0.018 | 0.014 | 0.021 | 0.033 | 0.014 | 0.009 | 0.062 | 0.158 | 0.013 | 0.010 | 0.884 | 0.486 | 0.171 | 0.087 | 0.713 | 0.407 | 0.158 | 0.078 | 0 | 0.000 | 0.000 | 0.000 | 1.273 | 0.151 | 0.065 | 0.026 | 0.794 | 0.081 | 0.036 | 0.011 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |  |  |  | 0.000 | 0.000 | 0.000 | 0.000 |  |  |  |  |
| 1 | semantic | 10000 | 0.627 | 0.426 | 0.097 | 0.035 | 0.543 | 0.409 | 0.090 | 0.033 | 0.729 | 0.547 | 0.118 | 0.044 | 0.729 | 0.547 | 0.118 | 0.044 | 22.861 | 19.941 | 4.363 | 1.620 | 16.696 | 14.557 | 4.650 | 2.516 | 0.699 | 0.413 | 0.076 | 0.029 | 0.154 | 0.448 | 0.012 | 0.008 | 0.005 | 0.011 | 0.012 | 0.007 | 0.111 | 0.314 | 0.004 | 0.004 | 0.274 | 0.376 | 0.125 | 0.030 | 0.212 | 0.294 | 0.105 | 0.025 | 0.060 | 0.190 | 0.052 | 0.052 | 0.638 | 0.470 | 0.118 | 0.044 | 0.360 | 0.373 | 0.090 | 0.033 | 4825.890 | 986.191 | 150.058 | 61.132 | 0.032 | 0.008 | 0.005 | 0.002 | 231.330 | 35.280 | 3.811 | 1.963 | 22.660 | 2.618 | 15.768 | 3.105 | 288.710 | 18.378 | 3.351 | 1.270 | 1.268 | 0.161 | 0.023 | 0.006 | 179.654 | 5.420 | 0.603 | 0.202 | 0.788 | 0.085 | 0.013 | 0.006 |
| 1 | semantic | 25000 | 0.731 | 0.395 | 0.070 | 0.038 | 0.631 | 0.390 | 0.058 | 0.029 | 0.868 | 0.484 | 0.081 | 0.039 | 0.868 | 0.484 | 0.081 | 0.039 | 18.625 | 19.101 | 2.785 | 1.352 | 14.805 | 14.599 | 2.535 | 2.057 | 0.789 | 0.365 | 0.065 | 0.048 | 0.182 | 0.549 | 0.031 | 0.030 | 0.004 | 0.013 | 0.008 | 0.008 | 0.107 | 0.314 | 0.003 | 0.003 | 0.156 | 0.282 | 0.070 | 0.038 | 0.126 | 0.234 | 0.057 | 0.030 | 0.045 | 0.125 | 0.067 | 0.048 | 0.498 | 0.430 | 0.081 | 0.039 | 0.272 | 0.355 | 0.058 | 0.029 | 8935.780 | 2300.206 | 212.640 | 67.955 | 0.078 | 0.018 | 0.009 | 0.004 | 600.690 | 117.444 | 7.247 | 2.899 | 21.420 | 4.474 | 14.572 | 5.597 | 720.006 | 49.920 | 5.784 | 2.844 | 1.228 | 0.186 | 0.016 | 0.006 | 447.732 | 12.321 | 1.074 | 0.329 | 0.764 | 0.108 | 0.009 | 0.003 |
| 1 | semantic | 50000 | 0.808 | 0.377 | 0.034 | 0.015 | 0.693 | 0.356 | 0.035 | 0.017 | 0.955 | 0.432 | 0.047 | 0.020 | 0.955 | 0.432 | 0.047 | 0.020 | 15.662 | 17.350 | 1.724 | 0.847 | 12.403 | 11.500 | 2.343 | 1.108 | 0.839 | 0.342 | 0.019 | 0.014 | 0.201 | 0.632 | 0.002 | 0.002 | 0.000 | 0.001 | 0.001 | 0.001 | 0.101 | 0.316 | 0.002 | 0.002 | 0.117 | 0.292 | 0.085 | 0.061 | 0.095 | 0.238 | 0.072 | 0.056 | 0.022 | 0.042 | 0.070 | 0.042 | 0.412 | 0.412 | 0.047 | 0.020 | 0.210 | 0.325 | 0.035 | 0.017 | 13691.780 | 4132.367 | 301.900 | 121.157 | 0.157 | 0.034 | 0.013 | 0.005 | 1318.000 | 381.512 | 15.069 | 4.098 | 20.020 | 3.681 | 14.960 | 7.062 | 1431.154 | 127.280 | 9.070 | 4.235 | 1.140 | 0.230 | 0.014 | 0.006 | 884.319 | 21.475 | 1.831 | 0.463 | 0.709 | 0.151 | 0.008 | 0.003 |
| 1 | semantic | 100000 | 0.988 | 0.028 | 0.040 | 0.028 | 0.785 | 0.192 | 0.050 | 0.013 | 1.104 | 0.183 | 0.064 | 0.019 | 1.104 | 0.183 | 0.064 | 0.019 | 11.619 | 10.296 | 2.594 | 0.628 | 11.462 | 10.005 | 2.332 | 0.666 | 0.998 | 0.045 | 0.069 | 0.045 | 0.200 | 0.632 | 0.000 | 0.000 | 0.010 | 0.032 | 0.032 | 0.032 | 0.100 | 0.316 | 0.000 | 0.000 | 0.008 | 0.023 | 0.025 | 0.023 | 0.007 | 0.020 | 0.022 | 0.020 | 0.020 | 0.042 | 0.063 | 0.042 | 0.262 | 0.198 | 0.064 | 0.019 | 0.117 | 0.158 | 0.050 | 0.013 | 19294.920 | 6870.746 | 501.283 | 179.640 | 0.314 | 0.068 | 0.017 | 0.008 | 3578.510 | 1862.412 | 90.776 | 31.331 | 12.500 | 5.624 | 10.985 | 3.367 | 2875.038 | 530.703 | 23.293 | 10.957 | 0.919 | 0.296 | 0.020 | 0.009 | 1681.742 | 63.376 | 8.168 | 3.320 | 0.563 | 0.219 | 0.014 | 0.006 |
| 1 | semantic | 200000 | 1 | 0.000 | 0.000 | 0.000 | 0.792 | 0.174 | 0.039 | 0.016 | 1.142 | 0.195 | 0.039 | 0.016 | 1.142 | 0.195 | 0.039 | 0.016 | 11.350 | 9.473 | 2.148 | 0.864 | 11.350 | 9.473 | 2.148 | 0.864 | 1.100 | 0.316 | 0.000 | 0.000 | 0.200 | 0.632 | 0.000 | 0.000 | 0.100 | 0.316 | 0.000 | 0.000 | 0.100 | 0.316 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.080 | 0.148 | 0.132 | 0.063 | 0.225 | 0.196 | 0.039 | 0.016 | 0.111 | 0.142 | 0.039 | 0.016 | 22004.450 | 8664.668 | 706.761 | 283.982 | 0.629 | 0.134 | 0.026 | 0.010 | 12795.480 | 6446.414 | 1046.951 | 295.475 | 5.600 | 4.630 | 3.865 | 1.541 | 5611.509 | 2424.107 | 173.871 | 62.249 | 0.532 | 0.276 | 0.038 | 0.013 | 2810.648 | 306.003 | 86.398 | 27.049 | 0.309 | 0.213 | 0.030 | 0.010 |
| 1 | semantic | 500000 | 1 | 0.000 | 0.000 | 0.000 | 0.803 | 0.164 | 0.037 | 0.014 | 1.149 | 0.195 | 0.035 | 0.015 | 1.149 | 0.195 | 0.035 | 0.015 | 10.710 | 8.949 | 2.038 | 0.784 | 10.710 | 8.949 | 2.038 | 0.784 | 1.100 | 0.316 | 0.000 | 0.000 | 0.160 | 0.506 | 0.052 | 0.052 | 0.100 | 0.316 | 0.000 | 0.000 | 0.100 | 0.316 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.120 | 0.257 | 0.122 | 0.079 | 0.217 | 0.198 | 0.035 | 0.015 | 0.099 | 0.131 | 0.037 | 0.014 | 22157.410 | 8811.517 | 731.079 | 293.835 | 1.551 | 0.319 | 0.035 | 0.015 | 53908.440 | 28269.155 | 6062.596 | 1710.053 | 5.550 | 4.719 | 3.489 | 1.669 | 13877.925 | 11953.998 | 888.727 | 394.339 | 0.312 | 0.222 | 0.040 | 0.014 | 4998.113 | 1593.153 | 525.251 | 141.533 | 0.164 | 0.165 | 0.035 | 0.012 |
| 1 | semantic | 1000000 | 1 | 0.000 | 0.000 | 0.000 | 0.814 | 0.154 | 0.036 | 0.014 | 1.163 | 0.186 | 0.038 | 0.014 | 1.163 | 0.186 | 0.038 | 0.014 | 10.150 | 8.411 | 1.962 | 0.735 | 10.150 | 8.411 | 1.962 | 0.735 | 1.110 | 0.314 | 0.032 | 0.032 | 0.160 | 0.506 | 0.052 | 0.052 | 0.110 | 0.314 | 0.032 | 0.032 | 0.100 | 0.316 | 0.000 | 0.000 | 0.013 | 0.041 | 0.016 | 0.016 | 0.013 | 0.041 | 0.016 | 0.016 | 0.140 | 0.295 | 0.115 | 0.070 | 0.204 | 0.191 | 0.038 | 0.014 | 0.089 | 0.122 | 0.036 | 0.014 | 22443.190 | 9013.902 | 762.592 | 281.297 | 3.104 | 0.631 | 0.068 | 0.028 | 124646.410 | 66401.626 | 13372.637 | 3924.020 | 5.300 | 4.741 | 3.468 | 1.027 | 27651.605 | 28293.611 | 2034.030 | 873.552 | 0.264 | 0.208 | 0.035 | 0.014 | 8460.974 | 3818.504 | 1175.873 | 310.724 | 0.132 | 0.148 | 0.033 | 0.013 |
| 1 | semantic_strong | 0 | 0.194 | 0.157 | 0.058 | 0.017 | 0.109 | 0.111 | 0.036 | 0.011 | 0.047 | 0.658 | 0.178 | 0.083 | 0.047 | 0.658 | 0.178 | 0.083 | 44.133 | 5.233 | 1.679 | 0.517 | 28.746 | 6.914 | 5.184 | 1.913 | 0.422 | 0.267 | 0.079 | 0.040 | 0.078 | 0.206 | 0.018 | 0.014 | 0.021 | 0.033 | 0.014 | 0.009 | 0.062 | 0.158 | 0.013 | 0.010 | 0.884 | 0.486 | 0.171 | 0.087 | 0.713 | 0.407 | 0.158 | 0.078 | 0 | 0.000 | 0.000 | 0.000 | 2.937 | 0.536 | 0.178 | 0.083 | 0.794 | 0.081 | 0.036 | 0.011 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |  |  |  | 0.000 | 0.000 | 0.000 | 0.000 |  |  |  |  |
| 1 | semantic_strong | 10000 | 0.627 | 0.426 | 0.097 | 0.035 | 0.543 | 0.409 | 0.089 | 0.033 | 1.285 | 0.971 | 0.211 | 0.079 | 1.285 | 0.971 | 0.211 | 0.079 | 22.850 | 19.951 | 4.332 | 1.617 | 16.684 | 14.567 | 4.624 | 2.509 | 0.699 | 0.413 | 0.075 | 0.029 | 0.154 | 0.448 | 0.012 | 0.008 | 0.005 | 0.011 | 0.011 | 0.007 | 0.111 | 0.314 | 0.004 | 0.004 | 0.274 | 0.376 | 0.125 | 0.030 | 0.212 | 0.294 | 0.105 | 0.025 | 0.060 | 0.190 | 0.052 | 0.052 | 1.698 | 0.974 | 0.211 | 0.079 | 0.360 | 0.373 | 0.089 | 0.033 | 4825.610 | 987.141 | 150.226 | 61.119 | 0.031 | 0.007 | 0.005 | 0.002 | 231.420 | 35.382 | 3.948 | 2.134 | 22.660 | 2.637 | 15.776 | 3.088 | 667.037 | 101.092 | 13.494 | 5.636 | 2.931 | 0.553 | 0.064 | 0.018 | 179.641 | 5.410 | 0.621 | 0.220 | 0.788 | 0.085 | 0.013 | 0.006 |
| 1 | semantic_strong | 25000 | 0.731 | 0.395 | 0.070 | 0.038 | 0.631 | 0.390 | 0.058 | 0.029 | 1.580 | 0.780 | 0.156 | 0.074 | 1.580 | 0.780 | 0.156 | 0.074 | 18.625 | 19.101 | 2.791 | 1.353 | 14.805 | 14.599 | 2.540 | 2.042 | 0.789 | 0.365 | 0.065 | 0.048 | 0.182 | 0.549 | 0.031 | 0.030 | 0.004 | 0.013 | 0.008 | 0.008 | 0.107 | 0.314 | 0.003 | 0.003 | 0.156 | 0.282 | 0.070 | 0.038 | 0.126 | 0.234 | 0.057 | 0.030 | 0.042 | 0.126 | 0.058 | 0.050 | 1.404 | 0.926 | 0.156 | 0.074 | 0.272 | 0.355 | 0.058 | 0.029 | 8947.930 | 2303.531 | 216.411 | 80.482 | 0.077 | 0.018 | 0.008 | 0.003 | 600.230 | 116.322 | 7.996 | 2.960 | 21.490 | 4.585 | 14.500 | 6.386 | 1670.844 | 273.248 | 24.343 | 11.813 | 2.849 | 0.580 | 0.045 | 0.020 | 447.758 | 12.390 | 1.160 | 0.394 | 0.765 | 0.107 | 0.010 | 0.003 |
| 1 | semantic_strong | 50000 | 0.807 | 0.377 | 0.034 | 0.015 | 0.694 | 0.357 | 0.033 | 0.015 | 1.741 | 0.677 | 0.083 | 0.039 | 1.741 | 0.677 | 0.083 | 0.039 | 15.630 | 17.399 | 1.639 | 0.740 | 12.331 | 11.553 | 2.330 | 1.084 | 0.839 | 0.342 | 0.020 | 0.014 | 0.201 | 0.632 | 0.002 | 0.002 | 0.001 | 0.002 | 0.001 | 0.001 | 0.101 | 0.316 | 0.002 | 0.002 | 0.118 | 0.292 | 0.086 | 0.065 | 0.097 | 0.238 | 0.075 | 0.059 | 0.020 | 0.042 | 0.063 | 0.042 | 1.243 | 0.944 | 0.083 | 0.039 | 0.209 | 0.326 | 0.033 | 0.015 | 13728.630 | 4121.034 | 315.984 | 137.931 | 0.154 | 0.035 | 0.010 | 0.003 | 1318.670 | 379.614 | 17.841 | 6.163 | 19.940 | 3.371 | 15.316 | 4.493 | 3361.322 | 692.242 | 35.927 | 16.877 | 2.657 | 0.637 | 0.038 | 0.017 | 884.240 | 21.453 | 2.161 | 0.728 | 0.708 | 0.151 | 0.009 | 0.003 |
| 1 | semantic_strong | 100000 | 0.988 | 0.028 | 0.040 | 0.028 | 0.776 | 0.186 | 0.049 | 0.016 | 2.160 | 0.456 | 0.095 | 0.047 | 2.160 | 0.456 | 0.095 | 0.047 | 12.109 | 9.964 | 2.524 | 0.782 | 11.952 | 9.672 | 2.262 | 0.751 | 1.088 | 0.322 | 0.038 | 0.027 | 0.200 | 0.632 | 0.000 | 0.000 | 0.100 | 0.316 | 0.000 | 0.000 | 0.100 | 0.316 | 0.000 | 0.000 | 0.008 | 0.023 | 0.025 | 0.023 | 0.007 | 0.020 | 0.022 | 0.020 | 0.020 | 0.042 | 0.063 | 0.042 | 0.824 | 0.778 | 0.095 | 0.047 | 0.126 | 0.155 | 0.049 | 0.016 | 19451.970 | 6832.638 | 503.080 | 270.232 | 0.310 | 0.070 | 0.013 | 0.003 | 3386.830 | 1338.528 | 108.017 | 44.550 | 12.430 | 5.748 | 11.312 | 3.943 | 6926.604 | 2432.222 | 156.035 | 85.494 | 2.204 | 0.740 | 0.043 | 0.017 | 1688.847 | 62.532 | 8.800 | 3.619 | 0.569 | 0.206 | 0.015 | 0.006 |
| 1 | semantic_strong | 200000 | 1 | 0.000 | 0.000 | 0.000 | 0.784 | 0.168 | 0.043 | 0.014 | 2.280 | 0.506 | 0.083 | 0.049 | 2.280 | 0.506 | 0.083 | 0.049 | 11.740 | 9.157 | 2.359 | 0.737 | 11.740 | 9.157 | 2.359 | 0.737 | 1.180 | 0.382 | 0.042 | 0.042 | 0.200 | 0.632 | 0.000 | 0.000 | 0.180 | 0.382 | 0.042 | 0.042 | 0.100 | 0.316 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.060 | 0.158 | 0.084 | 0.052 | 0.703 | 0.772 | 0.083 | 0.049 | 0.118 | 0.138 | 0.043 | 0.014 | 22252.230 | 8630.972 | 700.025 | 336.205 | 0.618 | 0.135 | 0.017 | 0.005 | 12137.310 | 5660.304 | 1027.285 | 520.198 | 5.120 | 4.075 | 4.046 | 1.874 | 15693.447 | 12627.687 | 1055.190 | 571.049 | 1.400 | 0.779 | 0.072 | 0.019 | 2842.380 | 312.592 | 85.228 | 41.437 | 0.317 | 0.207 | 0.030 | 0.012 |
| 1 | semantic_strong | 500000 | 1 | 0.000 | 0.000 | 0.000 | 0.790 | 0.167 | 0.038 | 0.012 | 2.298 | 0.527 | 0.069 | 0.044 | 2.298 | 0.527 | 0.069 | 0.044 | 11.430 | 9.107 | 2.082 | 0.652 | 11.430 | 9.107 | 2.082 | 0.652 | 1.190 | 0.401 | 0.032 | 0.032 | 0.200 | 0.632 | 0.000 | 0.000 | 0.190 | 0.401 | 0.032 | 0.032 | 0.100 | 0.316 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.100 | 0.283 | 0.063 | 0.000 | 0.686 | 0.783 | 0.069 | 0.044 | 0.113 | 0.136 | 0.038 | 0.012 | 22425.670 | 8754.097 | 741.758 | 358.479 | 1.527 | 0.324 | 0.028 | 0.008 | 50991.090 | 27266.998 | 5926.608 | 2711.204 | 5.640 | 4.685 | 3.448 | 1.544 | 46227.923 | 61542.390 | 5845.081 | 3126.876 | 0.913 | 0.766 | 0.081 | 0.037 | 5172.829 | 1652.018 | 509.174 | 204.946 | 0.174 | 0.165 | 0.038 | 0.012 |
| 1 | semantic_strong | 1000000 | 1 | 0.000 | 0.000 | 0.000 | 0.799 | 0.155 | 0.037 | 0.011 | 2.331 | 0.540 | 0.066 | 0.038 | 2.331 | 0.540 | 0.066 | 0.038 | 10.950 | 8.432 | 2.025 | 0.572 | 10.950 | 8.432 | 2.025 | 0.572 | 1.210 | 0.418 | 0.032 | 0.032 | 0.200 | 0.632 | 0.000 | 0.000 | 0.210 | 0.418 | 0.032 | 0.032 | 0.100 | 0.316 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.130 | 0.283 | 0.116 | 0.048 | 0.653 | 0.765 | 0.066 | 0.038 | 0.104 | 0.124 | 0.037 | 0.011 | 22739.990 | 8933.536 | 788.898 | 384.316 | 3.041 | 0.627 | 0.046 | 0.016 | 116490.600 | 64590.751 | 11760.105 | 4432.630 | 6.260 | 5.043 | 4.718 | 1.554 | 94750.268 | 143253.558 | 9878.569 | 4114.945 | 0.799 | 0.771 | 0.062 | 0.027 | 9003.897 | 3969.315 | 1057.188 | 356.487 | 0.144 | 0.151 | 0.034 | 0.012 |
| 19/20 | sparse | 0 | 0.194 | 0.157 | 0.058 | 0.017 | 0.109 | 0.111 | 0.036 | 0.011 | 0.054 | 0.077 | 0.021 | 0.008 | 0.109 | 0.111 | 0.036 | 0.011 | 44.133 | 5.233 | 1.679 | 0.517 | 28.746 | 6.914 | 5.184 | 1.913 | 0.422 | 0.267 | 0.079 | 0.040 | 0.078 | 0.206 | 0.018 | 0.014 | 0.021 | 0.033 | 0.014 | 0.009 | 0.062 | 0.158 | 0.013 | 0.010 | 0.884 | 0.486 | 0.171 | 0.087 | 0.713 | 0.407 | 0.158 | 0.078 | 0.005 | 0.015 | 0.004 | 0.003 | 0.677 | 0.065 | 0.021 | 0.008 | 0.794 | 0.081 | 0.036 | 0.011 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |  |  |  | 0.000 | 0.000 | 0.000 | 0.000 |  |  |  |  |
| 19/20 | sparse | 10000 | 0.542 | 0.464 | 0.072 | 0.045 | 0.467 | 0.438 | 0.067 | 0.041 | 0.368 | 0.372 | 0.067 | 0.036 | 0.467 | 0.438 | 0.067 | 0.041 | 26.516 | 21.320 | 3.280 | 1.981 | 18.276 | 13.711 | 4.831 | 1.787 | 0.598 | 0.414 | 0.078 | 0.045 | 0.068 | 0.178 | 0.020 | 0.013 | 0.000 | 0.001 | 0.001 | 0.001 | 0.056 | 0.140 | 0.016 | 0.010 | 0.607 | 0.647 | 0.187 | 0.061 | 0.500 | 0.536 | 0.170 | 0.055 | 0.190 | 0.318 | 0.163 | 0.057 | 0.363 | 0.276 | 0.067 | 0.036 | 0.435 | 0.404 | 0.067 | 0.041 | 4806.040 | 992.382 | 139.791 | 58.914 | 0.031 | 0.007 | 0.006 | 0.003 | 230.670 | 34.886 | 3.728 | 1.873 | 22.080 | 4.774 | 13.775 | 2.634 | 156.000 | 28.846 | 0.952 | 0.340 | 0.675 | 0.064 | 0.008 | 0.004 | 179.743 | 5.466 | 0.539 | 0.199 | 0.791 | 0.084 | 0.013 | 0.005 |
| 19/20 | sparse | 25000 | 0.667 | 0.434 | 0.078 | 0.041 | 0.569 | 0.413 | 0.068 | 0.035 | 0.440 | 0.366 | 0.062 | 0.027 | 0.569 | 0.413 | 0.068 | 0.035 | 21.643 | 20.186 | 3.287 | 1.712 | 16.720 | 14.971 | 3.785 | 2.198 | 0.702 | 0.401 | 0.068 | 0.035 | 0.078 | 0.202 | 0.018 | 0.013 | 0.000 | 0.001 | 0.001 | 0.001 | 0.062 | 0.155 | 0.015 | 0.010 | 0.432 | 0.575 | 0.173 | 0.061 | 0.362 | 0.478 | 0.157 | 0.052 | 0.230 | 0.320 | 0.194 | 0.082 | 0.291 | 0.264 | 0.062 | 0.027 | 0.333 | 0.378 | 0.068 | 0.035 | 8945.450 | 2318.767 | 230.412 | 97.935 | 0.077 | 0.017 | 0.008 | 0.005 | 594.810 | 114.127 | 8.491 | 2.862 | 20.550 | 4.001 | 14.799 | 3.548 | 393.829 | 76.160 | 2.005 | 0.738 | 0.663 | 0.061 | 0.006 | 0.002 | 448.488 | 12.624 | 1.033 | 0.241 | 0.772 | 0.106 | 0.010 | 0.003 |
| 19/20 | sparse | 50000 | 0.721 | 0.450 | 0.015 | 0.010 | 0.620 | 0.412 | 0.028 | 0.007 | 0.470 | 0.347 | 0.048 | 0.016 | 0.620 | 0.412 | 0.028 | 0.007 | 19.184 | 20.004 | 1.452 | 0.384 | 14.779 | 13.230 | 2.882 | 1.637 | 0.746 | 0.409 | 0.022 | 0.011 | 0.061 | 0.166 | 0.020 | 0.016 | 0 | 0.000 | 0.000 | 0.000 | 0.049 | 0.129 | 0.016 | 0.012 | 0.357 | 0.596 | 0.064 | 0.054 | 0.295 | 0.492 | 0.054 | 0.044 | 0.180 | 0.305 | 0.169 | 0.063 | 0.261 | 0.248 | 0.048 | 0.016 | 0.283 | 0.379 | 0.028 | 0.007 | 13735.370 | 4154.289 | 328.789 | 134.051 | 0.154 | 0.034 | 0.011 | 0.006 | 1288.530 | 369.473 | 15.725 | 8.800 | 18.580 | 5.382 | 12.110 | 2.326 | 805.535 | 170.666 | 3.535 | 1.701 | 0.635 | 0.067 | 0.006 | 0.003 | 888.291 | 21.954 | 1.864 | 1.065 | 0.727 | 0.150 | 0.009 | 0.005 |
| 19/20 | sparse | 100000 | 0.826 | 0.346 | 0.087 | 0.054 | 0.692 | 0.339 | 0.067 | 0.035 | 0.506 | 0.309 | 0.064 | 0.023 | 0.692 | 0.339 | 0.067 | 0.035 | 15.838 | 16.644 | 3.191 | 1.621 | 13.273 | 12.255 | 2.907 | 0.913 | 0.838 | 0.322 | 0.082 | 0.049 | 0.062 | 0.191 | 0.028 | 0.026 | 0 | 0.000 | 0.000 | 0.000 | 0.048 | 0.150 | 0.022 | 0.020 | 0.236 | 0.483 | 0.133 | 0.094 | 0.189 | 0.382 | 0.110 | 0.076 | 0.180 | 0.305 | 0.169 | 0.063 | 0.225 | 0.208 | 0.064 | 0.023 | 0.211 | 0.307 | 0.067 | 0.035 | 19879.320 | 7080.685 | 495.573 | 147.836 | 0.310 | 0.065 | 0.015 | 0.009 | 3426.220 | 1864.547 | 98.767 | 48.320 | 15.170 | 5.545 | 13.331 | 4.710 | 1719.884 | 430.238 | 12.773 | 4.749 | 0.551 | 0.105 | 0.014 | 0.007 | 1703.306 | 66.749 | 8.965 | 4.099 | 0.599 | 0.229 | 0.016 | 0.006 |
| 19/20 | sparse | 200000 | 0.991 | 0.029 | 0.029 | 0.029 | 0.783 | 0.217 | 0.040 | 0.017 | 0.559 | 0.274 | 0.054 | 0.025 | 0.783 | 0.217 | 0.040 | 0.017 | 11.747 | 11.666 | 2.107 | 0.981 | 11.620 | 11.308 | 2.096 | 1.206 | 0.991 | 0.029 | 0.029 | 0.029 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.045 | 0.096 | 0.097 | 0.050 | 0.045 | 0.096 | 0.095 | 0.050 | 0.250 | 0.327 | 0.201 | 0.071 | 0.172 | 0.169 | 0.054 | 0.025 | 0.119 | 0.183 | 0.040 | 0.017 | 23993.160 | 10238.752 | 1079.620 | 373.164 | 0.620 | 0.131 | 0.025 | 0.017 | 13919.550 | 10984.650 | 958.360 | 342.946 | 5.940 | 5.777 | 3.547 | 1.421 | 3496.467 | 641.796 | 156.993 | 53.045 | 0.354 | 0.157 | 0.034 | 0.012 | 2844.850 | 393.129 | 84.281 | 27.818 | 0.344 | 0.251 | 0.031 | 0.010 |
| 19/20 | sparse | 500000 | 1 | 0.000 | 0.000 | 0.000 | 0.791 | 0.199 | 0.039 | 0.024 | 0.564 | 0.272 | 0.053 | 0.028 | 0.791 | 0.199 | 0.039 | 0.024 | 11.370 | 10.831 | 2.108 | 1.312 | 11.370 | 10.831 | 2.108 | 1.312 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.040 | 0.097 | 0.080 | 0.052 | 0.040 | 0.097 | 0.080 | 0.052 | 0.260 | 0.320 | 0.233 | 0.097 | 0.167 | 0.166 | 0.053 | 0.028 | 0.111 | 0.164 | 0.039 | 0.024 | 24707.710 | 11281.000 | 1375.739 | 572.486 | 1.535 | 0.313 | 0.051 | 0.035 | 61695.310 | 49997.481 | 6226.465 | 2439.539 | 6.080 | 6.249 | 4.203 | 1.665 | 7474.834 | 1253.315 | 1210.191 | 450.393 | 0.225 | 0.165 | 0.049 | 0.024 | 4936.504 | 1673.927 | 555.810 | 231.858 | 0.181 | 0.196 | 0.038 | 0.021 |
| 19/20 | sparse | 1000000 | 1 | 0.000 | 0.000 | 0.000 | 0.796 | 0.198 | 0.036 | 0.022 | 0.574 | 0.278 | 0.050 | 0.025 | 0.796 | 0.198 | 0.036 | 0.022 | 11.100 | 10.757 | 1.952 | 1.192 | 11.100 | 10.757 | 1.952 | 1.192 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.049 | 0.137 | 0.082 | 0.070 | 0.049 | 0.137 | 0.082 | 0.070 | 0.390 | 0.407 | 0.219 | 0.120 | 0.157 | 0.173 | 0.050 | 0.025 | 0.107 | 0.163 | 0.036 | 0.022 | 25415.090 | 12343.013 | 1566.680 | 627.633 | 3.063 | 0.628 | 0.081 | 0.046 | 143170.480 | 115430.710 | 14218.729 | 5598.337 | 4.530 | 3.464 | 4.045 | 2.176 | 13770.127 | 3859.521 | 2806.044 | 1033.508 | 0.199 | 0.168 | 0.048 | 0.024 | 8267.187 | 3893.082 | 1298.626 | 558.162 | 0.148 | 0.183 | 0.037 | 0.022 |
| 19/20 | distance | 0 | 0.194 | 0.157 | 0.058 | 0.017 | 0.109 | 0.111 | 0.036 | 0.011 | 0.077 | 0.064 | 0.049 | 0.020 | 0.187 | 0.109 | 0.089 | 0.029 | 44.133 | 5.233 | 1.679 | 0.517 | 28.746 | 6.914 | 5.184 | 1.913 | 0.422 | 0.267 | 0.079 | 0.040 | 0.078 | 0.206 | 0.018 | 0.014 | 0.021 | 0.033 | 0.014 | 0.009 | 0.062 | 0.158 | 0.013 | 0.010 | 0.884 | 0.486 | 0.171 | 0.087 | 0.713 | 0.407 | 0.158 | 0.078 | 0.005 | 0.015 | 0.004 | 0.003 | 1.114 | 0.155 | 0.049 | 0.020 | 0.794 | 0.081 | 0.036 | 0.011 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |  |  |  | 0.000 | 0.000 | 0.000 | 0.000 |  |  |  |  |
| 19/20 | distance | 10000 | 0.773 | 0.266 | 0.067 | 0.028 | 0.642 | 0.309 | 0.067 | 0.023 | 0.895 | 0.388 | 0.078 | 0.027 | 1.082 | 0.372 | 0.084 | 0.030 | 18.243 | 15.404 | 3.314 | 1.118 | 12.302 | 9.475 | 2.821 | 0.927 | 0.945 | 0.111 | 0.046 | 0.021 | 0.037 | 0.099 | 0.017 | 0.012 | 0.011 | 0.014 | 0.016 | 0.010 | 0.032 | 0.083 | 0.015 | 0.010 | 0.353 | 0.403 | 0.239 | 0.111 | 0.294 | 0.336 | 0.216 | 0.103 | 0.327 | 0.332 | 0.209 | 0.093 | 0.297 | 0.261 | 0.078 | 0.027 | 0.260 | 0.273 | 0.067 | 0.023 | 4915.270 | 988.366 | 160.307 | 46.015 | 0.040 | 0.010 | 0.005 | 0.002 | 232.800 | 35.832 | 4.311 | 1.485 | 22.510 | 4.627 | 14.638 | 4.936 | 258.893 | 74.092 | 2.104 | 0.581 | 1.098 | 0.149 | 0.018 | 0.006 | 179.453 | 5.384 | 0.577 | 0.162 | 0.783 | 0.086 | 0.014 | 0.004 |
| 19/20 | distance | 25000 | 0.843 | 0.238 | 0.070 | 0.041 | 0.709 | 0.296 | 0.067 | 0.037 | 0.980 | 0.372 | 0.073 | 0.032 | 1.174 | 0.349 | 0.080 | 0.044 | 15.000 | 14.871 | 3.300 | 1.809 | 11.493 | 9.876 | 2.630 | 1.530 | 0.992 | 0.027 | 0.020 | 0.018 | 0.022 | 0.060 | 0.012 | 0.006 | 0.008 | 0.018 | 0.008 | 0.006 | 0.020 | 0.051 | 0.011 | 0.006 | 0.357 | 0.618 | 0.157 | 0.080 | 0.301 | 0.536 | 0.126 | 0.061 | 0.435 | 0.389 | 0.258 | 0.104 | 0.212 | 0.250 | 0.073 | 0.032 | 0.194 | 0.263 | 0.067 | 0.037 | 9489.250 | 2345.846 | 218.127 | 73.158 | 0.100 | 0.023 | 0.009 | 0.004 | 612.600 | 124.807 | 8.218 | 2.646 | 20.480 | 4.176 | 13.988 | 5.271 | 646.008 | 188.704 | 3.694 | 1.220 | 1.043 | 0.117 | 0.012 | 0.004 | 445.877 | 12.156 | 1.157 | 0.457 | 0.748 | 0.112 | 0.010 | 0.003 |
| 19/20 | distance | 50000 | 0.844 | 0.285 | 0.069 | 0.046 | 0.727 | 0.306 | 0.067 | 0.034 | 1.008 | 0.326 | 0.075 | 0.023 | 1.209 | 0.339 | 0.073 | 0.035 | 14.022 | 15.163 | 3.293 | 1.614 | 10.797 | 10.292 | 2.571 | 0.765 | 1.002 | 0.004 | 0.004 | 0.003 | 0.010 | 0.029 | 0.008 | 0.007 | 0.003 | 0.008 | 0.004 | 0.003 | 0.010 | 0.029 | 0.008 | 0.007 | 0.241 | 0.461 | 0.096 | 0.043 | 0.133 | 0.285 | 0.066 | 0.026 | 0.342 | 0.316 | 0.298 | 0.109 | 0.184 | 0.219 | 0.075 | 0.023 | 0.176 | 0.281 | 0.067 | 0.034 | 15448.010 | 4489.461 | 335.840 | 160.831 | 0.198 | 0.043 | 0.012 | 0.004 | 1378.930 | 410.521 | 16.101 | 7.707 | 18.330 | 3.190 | 14.945 | 5.147 | 1297.511 | 390.981 | 6.252 | 2.144 | 0.942 | 0.086 | 0.009 | 0.005 | 874.818 | 21.580 | 2.119 | 1.053 | 0.673 | 0.149 | 0.008 | 0.004 |
| 19/20 | distance | 100000 | 0.900 | 0.283 | 0.063 | 0.047 | 0.795 | 0.267 | 0.054 | 0.034 | 1.069 | 0.279 | 0.051 | 0.018 | 1.295 | 0.267 | 0.054 | 0.034 | 10.610 | 13.059 | 2.600 | 1.576 | 7.623 | 5.319 | 0.686 | 0.556 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.110 | 0.314 | 0.032 | 0.032 | 0.010 | 0.032 | 0.032 | 0.032 | 0.400 | 0.356 | 0.289 | 0.094 | 0.123 | 0.186 | 0.051 | 0.018 | 0.108 | 0.251 | 0.054 | 0.034 | 23078.520 | 8033.690 | 641.511 | 281.831 | 0.392 | 0.085 | 0.017 | 0.005 | 3992.050 | 2024.929 | 79.532 | 24.276 | 13.410 | 7.843 | 10.629 | 5.058 | 2645.900 | 811.299 | 20.581 | 7.227 | 0.709 | 0.116 | 0.015 | 0.004 | 1630.752 | 64.674 | 7.778 | 2.990 | 0.486 | 0.187 | 0.011 | 0.004 |
| 19/20 | distance | 200000 | 1 | 0.000 | 0.000 | 0.000 | 0.879 | 0.075 | 0.015 | 0.009 | 1.142 | 0.198 | 0.028 | 0.015 | 1.379 | 0.075 | 0.015 | 0.009 | 6.580 | 4.107 | 0.792 | 0.496 | 6.580 | 4.107 | 0.792 | 0.496 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.100 | 0.316 | 0.000 | 0.000 | 0.100 | 0.316 | 0.000 | 0.000 | 0.650 | 0.445 | 0.125 | 0.085 | 0.050 | 0.084 | 0.028 | 0.015 | 0.024 | 0.047 | 0.015 | 0.009 | 26230.230 | 9977.654 | 830.677 | 307.676 | 0.755 | 0.159 | 0.023 | 0.006 | 17170.040 | 10616.846 | 324.768 | 106.322 | 2.880 | 2.088 | 2.117 | 0.498 | 4574.843 | 1030.360 | 73.876 | 31.108 | 0.325 | 0.128 | 0.016 | 0.007 | 2478.006 | 294.188 | 36.004 | 12.053 | 0.205 | 0.139 | 0.012 | 0.006 |
| 19/20 | distance | 500000 | 1 | 0.000 | 0.000 | 0.000 | 0.900 | 0.042 | 0.004 | 0.002 | 1.186 | 0.140 | 0.011 | 0.006 | 1.400 | 0.042 | 0.004 | 0.002 | 5.430 | 2.281 | 0.225 | 0.116 | 5.430 | 2.281 | 0.225 | 0.116 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.020 | 0.042 | 0.063 | 0.042 | 0.020 | 0.042 | 0.063 | 0.042 | 0.890 | 0.152 | 0.184 | 0.088 | 0.006 | 0.009 | 0.011 | 0.006 | 0.002 | 0.003 | 0.004 | 0.002 | 26552.420 | 10271.665 | 815.960 | 315.827 | 1.795 | 0.366 | 0.045 | 0.015 | 78050.950 | 44117.283 | 1262.155 | 442.102 | 2.660 | 1.429 | 2.119 | 0.800 | 6251.056 | 729.789 | 365.683 | 123.802 | 0.099 | 0.045 | 0.012 | 0.004 | 3127.005 | 669.015 | 155.968 | 54.546 | 0.055 | 0.037 | 0.006 | 0.002 |
| 19/20 | distance | 1000000 | 1 | 0.000 | 0.000 | 0.000 | 0.902 | 0.040 | 0.003 | 0.002 | 1.189 | 0.136 | 0.008 | 0.005 | 1.402 | 0.040 | 0.003 | 0.002 | 5.360 | 2.176 | 0.148 | 0.084 | 5.360 | 2.176 | 0.148 | 0.084 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.010 | 0.032 | 0.032 | 0.032 | 0.010 | 0.032 | 0.032 | 0.032 | 0.940 | 0.084 | 0.148 | 0.084 | 0.003 | 0.005 | 0.008 | 0.005 | 0.001 | 0.002 | 0.003 | 0.002 | 26906.830 | 10604.675 | 852.266 | 320.440 | 3.529 | 0.702 | 0.082 | 0.026 | 181383.520 | 98383.027 | 2426.398 | 997.074 | 2.570 | 1.218 | 1.720 | 0.445 | 8496.066 | 760.949 | 733.112 | 319.197 | 0.058 | 0.026 | 0.009 | 0.004 | 3951.432 | 998.458 | 309.446 | 131.496 | 0.030 | 0.020 | 0.004 | 0.002 |
| 19/20 | distance_strong | 0 | 0.194 | 0.157 | 0.058 | 0.017 | 0.109 | 0.111 | 0.036 | 0.011 | 0.148 | 0.381 | 0.143 | 0.057 | 0.421 | 0.519 | 0.272 | 0.094 | 44.133 | 5.233 | 1.679 | 0.517 | 28.746 | 6.914 | 5.184 | 1.913 | 0.422 | 0.267 | 0.079 | 0.040 | 0.078 | 0.206 | 0.018 | 0.014 | 0.021 | 0.033 | 0.014 | 0.009 | 0.062 | 0.158 | 0.013 | 0.010 | 0.884 | 0.486 | 0.171 | 0.087 | 0.713 | 0.407 | 0.158 | 0.078 | 0.005 | 0.015 | 0.004 | 0.003 | 2.427 | 0.525 | 0.143 | 0.057 | 0.794 | 0.081 | 0.036 | 0.011 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |  |  |  | 0.000 | 0.000 | 0.000 | 0.000 |  |  |  |  |
| 19/20 | distance_strong | 10000 | 0.773 | 0.266 | 0.067 | 0.028 | 0.642 | 0.309 | 0.067 | 0.023 | 2.118 | 0.612 | 0.126 | 0.043 | 2.402 | 0.565 | 0.138 | 0.051 | 18.243 | 15.404 | 3.314 | 1.118 | 12.302 | 9.475 | 2.821 | 0.927 | 0.945 | 0.111 | 0.046 | 0.021 | 0.037 | 0.099 | 0.017 | 0.012 | 0.011 | 0.014 | 0.016 | 0.010 | 0.032 | 0.083 | 0.015 | 0.010 | 0.353 | 0.403 | 0.239 | 0.111 | 0.294 | 0.336 | 0.216 | 0.103 | 0.327 | 0.332 | 0.209 | 0.093 | 0.457 | 0.417 | 0.126 | 0.043 | 0.260 | 0.273 | 0.067 | 0.023 | 4915.610 | 988.652 | 159.876 | 46.190 | 0.041 | 0.010 | 0.007 | 0.003 | 232.810 | 35.860 | 4.320 | 1.498 | 22.520 | 4.645 | 14.640 | 4.957 | 565.637 | 218.287 | 7.215 | 2.487 | 2.376 | 0.505 | 0.052 | 0.018 | 179.452 | 5.383 | 0.578 | 0.163 | 0.783 | 0.086 | 0.014 | 0.004 |
| 19/20 | distance_strong | 25000 | 0.843 | 0.238 | 0.070 | 0.041 | 0.709 | 0.297 | 0.067 | 0.038 | 2.279 | 0.544 | 0.109 | 0.052 | 2.570 | 0.508 | 0.122 | 0.066 | 14.980 | 14.887 | 3.287 | 1.836 | 11.473 | 9.892 | 2.617 | 1.567 | 0.992 | 0.027 | 0.020 | 0.018 | 0.022 | 0.060 | 0.012 | 0.006 | 0.008 | 0.018 | 0.008 | 0.006 | 0.020 | 0.051 | 0.011 | 0.006 | 0.357 | 0.618 | 0.157 | 0.080 | 0.301 | 0.536 | 0.126 | 0.061 | 0.455 | 0.401 | 0.248 | 0.091 | 0.296 | 0.353 | 0.109 | 0.052 | 0.194 | 0.263 | 0.067 | 0.038 | 9491.390 | 2350.041 | 224.542 | 79.872 | 0.100 | 0.022 | 0.009 | 0.004 | 612.440 | 124.859 | 8.462 | 3.239 | 21.850 | 2.528 | 14.322 | 4.768 | 1389.124 | 542.177 | 12.792 | 4.788 | 2.220 | 0.403 | 0.035 | 0.015 | 445.847 | 12.142 | 1.176 | 0.530 | 0.748 | 0.112 | 0.010 | 0.004 |
| 19/20 | distance_strong | 50000 | 0.844 | 0.285 | 0.069 | 0.046 | 0.730 | 0.308 | 0.065 | 0.034 | 2.360 | 0.426 | 0.098 | 0.029 | 2.657 | 0.445 | 0.091 | 0.043 | 13.854 | 15.256 | 3.179 | 1.598 | 10.848 | 10.611 | 2.763 | 1.391 | 1.002 | 0.005 | 0.004 | 0.003 | 0.010 | 0.029 | 0.008 | 0.007 | 0.004 | 0.008 | 0.004 | 0.003 | 0.010 | 0.029 | 0.008 | 0.007 | 0.243 | 0.463 | 0.097 | 0.045 | 0.135 | 0.285 | 0.069 | 0.028 | 0.402 | 0.339 | 0.300 | 0.094 | 0.215 | 0.249 | 0.098 | 0.029 | 0.173 | 0.282 | 0.065 | 0.034 | 15463.540 | 4473.710 | 336.761 | 163.676 | 0.200 | 0.044 | 0.013 | 0.005 | 1384.720 | 413.676 | 16.688 | 8.292 | 17.280 | 3.536 | 13.459 | 3.269 | 2708.856 | 1066.440 | 16.750 | 7.023 | 1.935 | 0.275 | 0.023 | 0.011 | 874.283 | 21.482 | 2.110 | 0.988 | 0.671 | 0.150 | 0.008 | 0.004 |
| 19/20 | distance_strong | 100000 | 0.890 | 0.314 | 0.032 | 0.032 | 0.794 | 0.288 | 0.033 | 0.025 | 2.442 | 0.360 | 0.051 | 0.017 | 2.794 | 0.288 | 0.033 | 0.025 | 10.620 | 13.991 | 1.619 | 1.195 | 5.928 | 3.088 | 0.543 | 0.264 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.110 | 0.314 | 0.032 | 0.032 | 0 | 0.000 | 0.000 | 0.000 | 0.540 | 0.401 | 0.279 | 0.097 | 0.133 | 0.197 | 0.051 | 0.017 | 0.109 | 0.272 | 0.033 | 0.025 | 23227.100 | 7978.990 | 611.795 | 221.722 | 0.396 | 0.083 | 0.021 | 0.008 | 4025.850 | 2043.606 | 66.249 | 18.879 | 12.550 | 9.226 | 7.998 | 2.823 | 5180.008 | 1999.061 | 44.604 | 16.638 | 1.355 | 0.226 | 0.025 | 0.007 | 1628.997 | 66.278 | 7.014 | 2.714 | 0.483 | 0.190 | 0.010 | 0.004 |
| 19/20 | distance_strong | 200000 | 1 | 0.000 | 0.000 | 0.000 | 0.873 | 0.096 | 0.022 | 0.018 | 2.517 | 0.281 | 0.036 | 0.021 | 2.873 | 0.096 | 0.022 | 0.018 | 6.940 | 5.244 | 1.186 | 0.969 | 6.940 | 5.244 | 1.186 | 0.969 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.090 | 0.285 | 0.032 | 0.032 | 0.090 | 0.285 | 0.032 | 0.032 | 0.690 | 0.420 | 0.133 | 0.057 | 0.058 | 0.098 | 0.036 | 0.021 | 0.030 | 0.074 | 0.022 | 0.018 | 26441.810 | 9871.656 | 825.677 | 238.388 | 0.761 | 0.156 | 0.025 | 0.008 | 17188.050 | 10709.742 | 324.292 | 105.110 | 3.830 | 4.046 | 3.146 | 0.955 | 8228.956 | 2609.323 | 132.255 | 57.475 | 0.573 | 0.214 | 0.025 | 0.011 | 2484.462 | 331.926 | 36.396 | 11.512 | 0.213 | 0.165 | 0.012 | 0.004 |
| 19/20 | distance_strong | 500000 | 1 | 0.000 | 0.000 | 0.000 | 0.901 | 0.041 | 0.003 | 0.001 | 2.568 | 0.212 | 0.011 | 0.006 | 2.901 | 0.041 | 0.003 | 0.001 | 5.400 | 2.235 | 0.167 | 0.082 | 5.400 | 2.235 | 0.167 | 0.082 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.010 | 0.032 | 0.032 | 0.032 | 0.010 | 0.032 | 0.032 | 0.032 | 0.910 | 0.145 | 0.145 | 0.074 | 0.007 | 0.011 | 0.011 | 0.006 | 0.002 | 0.003 | 0.003 | 0.001 | 26737.460 | 10156.637 | 868.721 | 276.654 | 1.802 | 0.365 | 0.045 | 0.011 | 77950.220 | 44415.326 | 1463.600 | 525.607 | 3.140 | 2.733 | 3.573 | 1.730 | 10524.493 | 2434.296 | 482.987 | 213.039 | 0.162 | 0.064 | 0.019 | 0.008 | 3148.412 | 871.474 | 185.208 | 68.332 | 0.059 | 0.049 | 0.010 | 0.006 |
| 19/20 | distance_strong | 1000000 | 1 | 0.000 | 0.000 | 0.000 | 0.902 | 0.040 | 0.003 | 0.001 | 2.571 | 0.209 | 0.009 | 0.005 | 2.902 | 0.040 | 0.003 | 0.001 | 5.360 | 2.177 | 0.143 | 0.070 | 5.360 | 2.177 | 0.143 | 0.070 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.010 | 0.032 | 0.032 | 0.032 | 0.010 | 0.032 | 0.032 | 0.032 | 0.950 | 0.097 | 0.112 | 0.053 | 0.004 | 0.009 | 0.009 | 0.005 | 0.001 | 0.002 | 0.003 | 0.001 | 27101.390 | 10511.146 | 900.542 | 324.392 | 3.528 | 0.705 | 0.059 | 0.020 | 181227.250 | 98763.875 | 2660.472 | 1051.017 | 2.650 | 1.379 | 1.879 | 0.743 | 13894.200 | 2591.797 | 880.956 | 416.116 | 0.091 | 0.034 | 0.012 | 0.005 | 3986.350 | 1284.961 | 352.166 | 146.122 | 0.031 | 0.024 | 0.006 | 0.004 |
| 19/20 | semantic | 0 | 0.194 | 0.157 | 0.058 | 0.017 | 0.109 | 0.111 | 0.036 | 0.011 | 0.051 | 0.157 | 0.036 | 0.014 | 0.093 | 0.243 | 0.065 | 0.026 | 44.133 | 5.233 | 1.679 | 0.517 | 28.746 | 6.914 | 5.184 | 1.913 | 0.422 | 0.267 | 0.079 | 0.040 | 0.078 | 0.206 | 0.018 | 0.014 | 0.021 | 0.033 | 0.014 | 0.009 | 0.062 | 0.158 | 0.013 | 0.010 | 0.884 | 0.486 | 0.171 | 0.087 | 0.713 | 0.407 | 0.158 | 0.078 | 0 | 0.000 | 0.000 | 0.000 | 0.960 | 0.082 | 0.036 | 0.014 | 0.794 | 0.081 | 0.036 | 0.011 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |  |  |  | 0.000 | 0.000 | 0.000 | 0.000 |  |  |  |  |
| 19/20 | semantic | 10000 | 0.627 | 0.426 | 0.097 | 0.035 | 0.543 | 0.409 | 0.090 | 0.033 | 0.600 | 0.481 | 0.096 | 0.035 | 0.729 | 0.547 | 0.118 | 0.044 | 22.861 | 19.941 | 4.363 | 1.620 | 16.696 | 14.557 | 4.650 | 2.516 | 0.699 | 0.413 | 0.076 | 0.029 | 0.154 | 0.448 | 0.012 | 0.008 | 0.005 | 0.011 | 0.012 | 0.007 | 0.111 | 0.314 | 0.004 | 0.004 | 0.274 | 0.376 | 0.125 | 0.030 | 0.212 | 0.294 | 0.105 | 0.025 | 0.102 | 0.220 | 0.102 | 0.063 | 0.411 | 0.330 | 0.096 | 0.035 | 0.360 | 0.373 | 0.090 | 0.033 | 4827.600 | 985.512 | 150.861 | 60.983 | 0.032 | 0.007 | 0.005 | 0.001 | 231.420 | 35.384 | 3.845 | 1.995 | 22.720 | 2.960 | 15.924 | 3.147 | 219.811 | 32.203 | 1.896 | 0.956 | 0.953 | 0.083 | 0.013 | 0.004 | 179.633 | 5.407 | 0.617 | 0.208 | 0.788 | 0.085 | 0.013 | 0.006 |
| 19/20 | semantic | 25000 | 0.730 | 0.395 | 0.071 | 0.039 | 0.631 | 0.389 | 0.058 | 0.029 | 0.692 | 0.452 | 0.066 | 0.027 | 0.869 | 0.483 | 0.081 | 0.038 | 18.609 | 19.080 | 2.800 | 1.354 | 14.688 | 14.451 | 2.553 | 2.218 | 0.789 | 0.364 | 0.065 | 0.048 | 0.182 | 0.549 | 0.031 | 0.030 | 0.004 | 0.012 | 0.008 | 0.008 | 0.107 | 0.314 | 0.003 | 0.003 | 0.152 | 0.276 | 0.067 | 0.035 | 0.123 | 0.227 | 0.055 | 0.028 | 0.115 | 0.240 | 0.116 | 0.057 | 0.318 | 0.303 | 0.066 | 0.027 | 0.271 | 0.355 | 0.058 | 0.029 | 8949.320 | 2295.251 | 217.409 | 73.352 | 0.081 | 0.018 | 0.009 | 0.003 | 600.790 | 117.594 | 7.202 | 2.663 | 21.280 | 4.782 | 14.189 | 5.591 | 553.203 | 86.405 | 3.760 | 1.308 | 0.928 | 0.086 | 0.009 | 0.002 | 447.703 | 12.337 | 1.055 | 0.330 | 0.764 | 0.108 | 0.009 | 0.002 |
| 19/20 | semantic | 50000 | 0.807 | 0.378 | 0.029 | 0.012 | 0.695 | 0.359 | 0.030 | 0.015 | 0.737 | 0.399 | 0.054 | 0.023 | 0.956 | 0.436 | 0.041 | 0.016 | 15.545 | 17.511 | 1.507 | 0.756 | 12.413 | 11.933 | 2.502 | 1.337 | 0.838 | 0.347 | 0.017 | 0.010 | 0.201 | 0.632 | 0.001 | 0.001 | 0.001 | 0.004 | 0.002 | 0.002 | 0.101 | 0.316 | 0.001 | 0.001 | 0.127 | 0.320 | 0.060 | 0.032 | 0.104 | 0.266 | 0.050 | 0.029 | 0.083 | 0.161 | 0.135 | 0.065 | 0.274 | 0.257 | 0.054 | 0.023 | 0.207 | 0.328 | 0.030 | 0.015 | 13697.810 | 4133.498 | 281.419 | 117.785 | 0.161 | 0.036 | 0.012 | 0.004 | 1322.600 | 384.390 | 14.783 | 6.191 | 20.370 | 7.207 | 13.474 | 5.581 | 1128.477 | 204.361 | 5.462 | 1.454 | 0.873 | 0.099 | 0.009 | 0.004 | 883.816 | 21.409 | 1.877 | 0.833 | 0.707 | 0.152 | 0.008 | 0.004 |
| 19/20 | semantic | 100000 | 0.976 | 0.054 | 0.052 | 0.033 | 0.782 | 0.207 | 0.053 | 0.026 | 0.779 | 0.337 | 0.069 | 0.029 | 1.097 | 0.198 | 0.066 | 0.032 | 11.740 | 11.018 | 2.670 | 1.330 | 11.571 | 10.649 | 2.432 | 1.248 | 0.985 | 0.032 | 0.047 | 0.032 | 0.200 | 0.632 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.100 | 0.316 | 0.000 | 0.000 | 0.007 | 0.015 | 0.018 | 0.015 | 0.005 | 0.012 | 0.014 | 0.012 | 0.090 | 0.173 | 0.133 | 0.057 | 0.231 | 0.188 | 0.069 | 0.029 | 0.121 | 0.174 | 0.053 | 0.026 | 19320.460 | 6820.437 | 478.379 | 249.329 | 0.324 | 0.071 | 0.015 | 0.004 | 3609.840 | 1889.182 | 89.384 | 33.417 | 14.800 | 7.786 | 10.978 | 4.225 | 2416.111 | 586.284 | 14.200 | 4.032 | 0.734 | 0.143 | 0.018 | 0.006 | 1679.671 | 65.818 | 8.125 | 3.091 | 0.560 | 0.222 | 0.014 | 0.006 |
| 19/20 | semantic | 200000 | 1 | 0.000 | 0.000 | 0.000 | 0.796 | 0.181 | 0.038 | 0.020 | 0.814 | 0.345 | 0.066 | 0.024 | 1.146 | 0.205 | 0.038 | 0.020 | 11.130 | 9.877 | 2.093 | 1.067 | 11.130 | 9.877 | 2.093 | 1.067 | 1.100 | 0.316 | 0.000 | 0.000 | 0.200 | 0.632 | 0.000 | 0.000 | 0.100 | 0.316 | 0.000 | 0.000 | 0.100 | 0.316 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.200 | 0.306 | 0.181 | 0.067 | 0.197 | 0.194 | 0.066 | 0.024 | 0.107 | 0.149 | 0.038 | 0.020 | 22037.400 | 8609.298 | 667.780 | 333.383 | 0.647 | 0.139 | 0.025 | 0.007 | 13444.970 | 7273.031 | 1030.346 | 333.032 | 4.560 | 4.427 | 3.378 | 1.446 | 4872.844 | 1100.507 | 199.154 | 71.100 | 0.449 | 0.182 | 0.042 | 0.019 | 2773.975 | 332.761 | 85.215 | 34.028 | 0.303 | 0.220 | 0.030 | 0.015 |
| 19/20 | semantic | 500000 | 1 | 0.000 | 0.000 | 0.000 | 0.812 | 0.166 | 0.035 | 0.016 | 0.834 | 0.332 | 0.062 | 0.024 | 1.153 | 0.203 | 0.035 | 0.018 | 10.250 | 9.051 | 1.897 | 0.896 | 10.250 | 9.051 | 1.897 | 0.896 | 1.100 | 0.316 | 0.000 | 0.000 | 0.110 | 0.348 | 0.032 | 0.032 | 0.100 | 0.316 | 0.000 | 0.000 | 0.100 | 0.316 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.240 | 0.372 | 0.157 | 0.097 | 0.177 | 0.182 | 0.062 | 0.024 | 0.091 | 0.134 | 0.035 | 0.016 | 22204.220 | 8769.235 | 683.774 | 329.098 | 1.600 | 0.338 | 0.043 | 0.015 | 56290.470 | 29676.796 | 5890.880 | 2396.921 | 5.220 | 5.501 | 4.088 | 1.175 | 10090.402 | 2572.518 | 1396.534 | 506.112 | 0.265 | 0.185 | 0.056 | 0.023 | 4837.652 | 1598.747 | 527.874 | 217.725 | 0.156 | 0.165 | 0.035 | 0.017 |
| 19/20 | semantic | 1000000 | 1 | 0.000 | 0.000 | 0.000 | 0.821 | 0.158 | 0.029 | 0.017 | 0.853 | 0.327 | 0.047 | 0.019 | 1.161 | 0.194 | 0.029 | 0.017 | 9.720 | 8.587 | 1.590 | 0.950 | 9.720 | 8.587 | 1.590 | 0.950 | 1.100 | 0.316 | 0.000 | 0.000 | 0.100 | 0.316 | 0.000 | 0.000 | 0.100 | 0.316 | 0.000 | 0.000 | 0.100 | 0.316 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.300 | 0.462 | 0.063 | 0.047 | 0.158 | 0.178 | 0.047 | 0.019 | 0.081 | 0.126 | 0.029 | 0.017 | 22474.320 | 8960.095 | 698.390 | 339.075 | 3.186 | 0.657 | 0.071 | 0.021 | 130026.770 | 68637.649 | 12133.199 | 5041.485 | 4.720 | 3.745 | 3.624 | 1.374 | 18318.205 | 6186.410 | 2997.377 | 1154.723 | 0.223 | 0.183 | 0.051 | 0.021 | 8069.658 | 3800.772 | 1127.241 | 466.449 | 0.123 | 0.150 | 0.032 | 0.016 |
| 19/20 | semantic_strong | 0 | 0.194 | 0.157 | 0.058 | 0.017 | 0.109 | 0.111 | 0.036 | 0.011 | 0.042 | 0.407 | 0.093 | 0.040 | 0.047 | 0.658 | 0.178 | 0.083 | 44.133 | 5.233 | 1.679 | 0.517 | 28.746 | 6.914 | 5.184 | 1.913 | 0.422 | 0.267 | 0.079 | 0.040 | 0.078 | 0.206 | 0.018 | 0.014 | 0.021 | 0.033 | 0.014 | 0.009 | 0.062 | 0.158 | 0.013 | 0.010 | 0.884 | 0.486 | 0.171 | 0.087 | 0.713 | 0.407 | 0.158 | 0.078 | 0 | 0.000 | 0.000 | 0.000 | 2.170 | 0.296 | 0.093 | 0.040 | 0.794 | 0.081 | 0.036 | 0.011 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |  |  |  | 0.000 | 0.000 | 0.000 | 0.000 |  |  |  |  |
| 19/20 | semantic_strong | 10000 | 0.627 | 0.426 | 0.097 | 0.035 | 0.543 | 0.409 | 0.089 | 0.033 | 1.104 | 0.844 | 0.154 | 0.061 | 1.285 | 0.971 | 0.211 | 0.079 | 22.850 | 19.951 | 4.332 | 1.617 | 16.684 | 14.567 | 4.624 | 2.509 | 0.699 | 0.413 | 0.075 | 0.029 | 0.154 | 0.448 | 0.012 | 0.008 | 0.005 | 0.011 | 0.011 | 0.007 | 0.111 | 0.314 | 0.004 | 0.004 | 0.274 | 0.376 | 0.125 | 0.030 | 0.212 | 0.294 | 0.105 | 0.025 | 0.060 | 0.190 | 0.052 | 0.052 | 1.108 | 0.551 | 0.154 | 0.061 | 0.360 | 0.373 | 0.089 | 0.033 | 4828.820 | 986.627 | 150.242 | 60.209 | 0.033 | 0.007 | 0.006 | 0.002 | 231.470 | 35.503 | 3.923 | 2.092 | 22.720 | 2.994 | 15.900 | 3.147 | 498.374 | 102.202 | 6.843 | 3.300 | 2.153 | 0.303 | 0.033 | 0.007 | 179.627 | 5.401 | 0.617 | 0.211 | 0.788 | 0.085 | 0.013 | 0.006 |
| 19/20 | semantic_strong | 25000 | 0.730 | 0.395 | 0.071 | 0.039 | 0.632 | 0.390 | 0.058 | 0.028 | 1.282 | 0.748 | 0.119 | 0.048 | 1.582 | 0.779 | 0.156 | 0.071 | 18.579 | 19.101 | 2.805 | 1.325 | 14.658 | 14.471 | 2.560 | 2.191 | 0.789 | 0.364 | 0.065 | 0.048 | 0.182 | 0.549 | 0.031 | 0.030 | 0.004 | 0.012 | 0.008 | 0.008 | 0.107 | 0.314 | 0.003 | 0.003 | 0.152 | 0.276 | 0.067 | 0.035 | 0.123 | 0.227 | 0.055 | 0.028 | 0.045 | 0.125 | 0.067 | 0.048 | 0.930 | 0.519 | 0.119 | 0.048 | 0.271 | 0.355 | 0.058 | 0.028 | 8950.130 | 2302.300 | 212.731 | 71.869 | 0.081 | 0.018 | 0.011 | 0.006 | 600.780 | 116.761 | 7.807 | 2.754 | 21.590 | 4.299 | 14.721 | 7.024 | 1258.395 | 285.355 | 13.246 | 5.046 | 2.098 | 0.294 | 0.024 | 0.007 | 447.723 | 12.364 | 1.136 | 0.405 | 0.764 | 0.108 | 0.010 | 0.003 |
| 19/20 | semantic_strong | 50000 | 0.810 | 0.379 | 0.026 | 0.013 | 0.699 | 0.360 | 0.026 | 0.012 | 1.367 | 0.652 | 0.079 | 0.031 | 1.743 | 0.686 | 0.074 | 0.034 | 15.358 | 17.577 | 1.302 | 0.597 | 12.325 | 11.997 | 2.310 | 1.176 | 0.837 | 0.347 | 0.016 | 0.009 | 0.201 | 0.632 | 0.002 | 0.002 | 0.000 | 0.001 | 0.001 | 0.001 | 0.101 | 0.316 | 0.002 | 0.002 | 0.125 | 0.321 | 0.063 | 0.043 | 0.103 | 0.266 | 0.055 | 0.039 | 0.033 | 0.067 | 0.083 | 0.047 | 0.845 | 0.521 | 0.079 | 0.031 | 0.204 | 0.329 | 0.026 | 0.012 | 13726.690 | 4128.956 | 316.958 | 107.729 | 0.164 | 0.036 | 0.015 | 0.006 | 1322.540 | 381.834 | 15.485 | 7.210 | 22.410 | 5.666 | 14.014 | 3.628 | 2596.936 | 736.226 | 21.281 | 7.301 | 1.980 | 0.288 | 0.021 | 0.010 | 883.970 | 21.370 | 1.898 | 0.868 | 0.707 | 0.152 | 0.008 | 0.004 |
| 19/20 | semantic_strong | 100000 | 0.976 | 0.054 | 0.052 | 0.033 | 0.779 | 0.203 | 0.054 | 0.024 | 1.537 | 0.663 | 0.122 | 0.041 | 2.158 | 0.471 | 0.108 | 0.057 | 11.910 | 10.776 | 2.698 | 1.205 | 11.741 | 10.402 | 2.459 | 1.107 | 1.085 | 0.323 | 0.047 | 0.032 | 0.200 | 0.632 | 0.000 | 0.000 | 0.100 | 0.316 | 0.000 | 0.000 | 0.100 | 0.316 | 0.000 | 0.000 | 0.007 | 0.015 | 0.018 | 0.015 | 0.005 | 0.012 | 0.014 | 0.012 | 0.060 | 0.126 | 0.115 | 0.052 | 0.675 | 0.487 | 0.122 | 0.041 | 0.124 | 0.172 | 0.054 | 0.024 | 19445.130 | 6839.011 | 516.042 | 198.275 | 0.329 | 0.072 | 0.021 | 0.008 | 3448.230 | 1414.493 | 107.331 | 39.553 | 15.940 | 6.917 | 11.577 | 5.345 | 5715.114 | 2295.515 | 87.998 | 38.844 | 1.701 | 0.311 | 0.034 | 0.012 | 1684.825 | 66.837 | 8.412 | 2.781 | 0.563 | 0.212 | 0.014 | 0.005 |
| 19/20 | semantic_strong | 200000 | 1 | 0.000 | 0.000 | 0.000 | 0.786 | 0.180 | 0.039 | 0.018 | 1.617 | 0.709 | 0.113 | 0.044 | 2.282 | 0.518 | 0.079 | 0.054 | 11.630 | 9.813 | 2.148 | 0.980 | 11.630 | 9.813 | 2.148 | 0.980 | 1.180 | 0.382 | 0.042 | 0.042 | 0.200 | 0.632 | 0.000 | 0.000 | 0.180 | 0.382 | 0.042 | 0.042 | 0.100 | 0.316 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.160 | 0.303 | 0.148 | 0.097 | 0.595 | 0.493 | 0.113 | 0.044 | 0.116 | 0.149 | 0.039 | 0.018 | 22241.230 | 8605.013 | 731.067 | 272.895 | 0.649 | 0.135 | 0.026 | 0.011 | 12712.320 | 6239.290 | 881.837 | 409.144 | 5.450 | 5.042 | 3.620 | 1.729 | 13185.690 | 8494.163 | 556.959 | 285.094 | 1.123 | 0.429 | 0.066 | 0.023 | 2804.550 | 342.961 | 78.043 | 31.285 | 0.309 | 0.215 | 0.030 | 0.011 |
| 19/20 | semantic_strong | 500000 | 1 | 0.000 | 0.000 | 0.000 | 0.805 | 0.165 | 0.035 | 0.014 | 1.658 | 0.718 | 0.106 | 0.041 | 2.277 | 0.531 | 0.073 | 0.047 | 10.590 | 8.971 | 1.919 | 0.736 | 10.590 | 8.971 | 1.919 | 0.736 | 1.190 | 0.401 | 0.032 | 0.032 | 0.110 | 0.348 | 0.032 | 0.032 | 0.190 | 0.401 | 0.032 | 0.032 | 0.100 | 0.316 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.200 | 0.350 | 0.148 | 0.082 | 0.553 | 0.507 | 0.106 | 0.041 | 0.097 | 0.133 | 0.035 | 0.014 | 22441.930 | 8761.948 | 746.084 | 285.787 | 1.594 | 0.319 | 0.043 | 0.016 | 53562.150 | 28742.397 | 5372.398 | 2486.466 | 4.710 | 4.304 | 3.646 | 1.529 | 34622.408 | 35477.485 | 2901.486 | 1356.843 | 0.739 | 0.482 | 0.093 | 0.034 | 5008.229 | 1649.692 | 485.272 | 194.138 | 0.163 | 0.162 | 0.036 | 0.014 |
| 19/20 | semantic_strong | 1000000 | 1 | 0.000 | 0.000 | 0.000 | 0.820 | 0.147 | 0.031 | 0.019 | 1.712 | 0.710 | 0.085 | 0.041 | 2.304 | 0.544 | 0.038 | 0.024 | 9.800 | 8.022 | 1.691 | 1.010 | 9.800 | 8.022 | 1.691 | 1.010 | 1.200 | 0.422 | 0.000 | 0.000 | 0.110 | 0.348 | 0.032 | 0.032 | 0.200 | 0.422 | 0.000 | 0.000 | 0.100 | 0.316 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.260 | 0.392 | 0.132 | 0.070 | 0.500 | 0.497 | 0.085 | 0.041 | 0.083 | 0.116 | 0.031 | 0.019 | 22806.030 | 8930.251 | 810.869 | 303.119 | 3.157 | 0.628 | 0.086 | 0.055 | 123700.980 | 66282.297 | 11538.619 | 5104.891 | 4.850 | 4.528 | 3.336 | 1.255 | 69481.620 | 81535.608 | 6095.416 | 2567.906 | 0.644 | 0.487 | 0.088 | 0.034 | 8477.726 | 3842.102 | 1073.877 | 428.122 | 0.129 | 0.146 | 0.032 | 0.014 |

</details>

<details><summary>Matched differences from sparse reward (184 rows)</summary>

*Source: `origin/sandra:artifacts/learning/matched_vs_sparse.csv`*

| gamma | reward | interactions | metric | mean | room_sd | matched_seed_mean_sd |
|---|---|---|---|---|---|---|
| 1 | distance | 0 | success | 0.000 | 0.000 | 0.000 |
| 1 | distance | 0 | task_regret | 0.000 | 0.000 | 0.000 |
| 1 | distance | 10000 | success | 0.229 | 0.260 | 0.064 |
| 1 | distance | 10000 | task_regret | -0.175 | 0.196 | 0.047 |
| 1 | distance | 10000 | average_original_regret | -0.008 | 0.008 | 0.004 |
| 1 | distance | 25000 | success | 0.166 | 0.304 | 0.054 |
| 1 | distance | 25000 | task_regret | -0.132 | 0.210 | 0.052 |
| 1 | distance | 25000 | average_original_regret | -0.024 | 0.013 | 0.004 |
| 1 | distance | 50000 | success | 0.118 | 0.428 | 0.051 |
| 1 | distance | 50000 | task_regret | -0.097 | 0.326 | 0.036 |
| 1 | distance | 50000 | average_original_regret | -0.053 | 0.019 | 0.004 |
| 1 | distance | 100000 | success | 0.094 | 0.253 | 0.074 |
| 1 | distance | 100000 | task_regret | -0.114 | 0.226 | 0.047 |
| 1 | distance | 100000 | average_original_regret | -0.107 | 0.057 | 0.007 |
| 1 | distance | 200000 | success | 0.009 | 0.029 | 0.029 |
| 1 | distance | 200000 | task_regret | -0.082 | 0.164 | 0.021 |
| 1 | distance | 200000 | average_original_regret | -0.124 | 0.135 | 0.010 |
| 1 | distance | 500000 | success | 0 | 0.000 | 0.000 |
| 1 | distance | 500000 | task_regret | -0.094 | 0.155 | 0.019 |
| 1 | distance | 500000 | average_original_regret | -0.106 | 0.158 | 0.019 |
| 1 | distance | 1000000 | success | 0 | 0.000 | 0.000 |
| 1 | distance | 1000000 | task_regret | -0.094 | 0.152 | 0.020 |
| 1 | distance | 1000000 | average_original_regret | -0.102 | 0.157 | 0.019 |
| 1 | distance_strong | 0 | success | 0.000 | 0.000 | 0.000 |
| 1 | distance_strong | 0 | task_regret | 0.000 | 0.000 | 0.000 |
| 1 | distance_strong | 10000 | success | 0.229 | 0.260 | 0.064 |
| 1 | distance_strong | 10000 | task_regret | -0.175 | 0.196 | 0.047 |
| 1 | distance_strong | 10000 | average_original_regret | -0.008 | 0.008 | 0.004 |
| 1 | distance_strong | 25000 | success | 0.166 | 0.304 | 0.054 |
| 1 | distance_strong | 25000 | task_regret | -0.133 | 0.210 | 0.053 |
| 1 | distance_strong | 25000 | average_original_regret | -0.024 | 0.012 | 0.004 |
| 1 | distance_strong | 50000 | success | 0.126 | 0.413 | 0.059 |
| 1 | distance_strong | 50000 | task_regret | -0.107 | 0.314 | 0.042 |
| 1 | distance_strong | 50000 | average_original_regret | -0.054 | 0.019 | 0.006 |
| 1 | distance_strong | 100000 | success | 0.074 | 0.265 | 0.054 |
| 1 | distance_strong | 100000 | task_regret | -0.102 | 0.235 | 0.031 |
| 1 | distance_strong | 100000 | average_original_regret | -0.108 | 0.057 | 0.007 |
| 1 | distance_strong | 200000 | success | 0.009 | 0.029 | 0.029 |
| 1 | distance_strong | 200000 | task_regret | -0.078 | 0.172 | 0.022 |
| 1 | distance_strong | 200000 | average_original_regret | -0.120 | 0.136 | 0.011 |
| 1 | distance_strong | 500000 | success | 0 | 0.000 | 0.000 |
| 1 | distance_strong | 500000 | task_regret | -0.099 | 0.155 | 0.018 |
| 1 | distance_strong | 500000 | average_original_regret | -0.108 | 0.157 | 0.017 |
| 1 | distance_strong | 1000000 | success | 0 | 0.000 | 0.000 |
| 1 | distance_strong | 1000000 | task_regret | -0.100 | 0.153 | 0.019 |
| 1 | distance_strong | 1000000 | average_original_regret | -0.106 | 0.156 | 0.018 |
| 1 | semantic | 0 | success | 0.000 | 0.000 | 0.000 |
| 1 | semantic | 0 | task_regret | 0.000 | 0.000 | 0.000 |
| 1 | semantic | 10000 | success | 0.084 | 0.182 | 0.052 |
| 1 | semantic | 10000 | task_regret | -0.076 | 0.148 | 0.042 |
| 1 | semantic | 10000 | average_original_regret | -0.003 | 0.005 | 0.005 |
| 1 | semantic | 25000 | success | 0.063 | 0.105 | 0.052 |
| 1 | semantic | 25000 | task_regret | -0.064 | 0.084 | 0.044 |
| 1 | semantic | 25000 | average_original_regret | -0.008 | 0.007 | 0.003 |
| 1 | semantic | 50000 | success | 0.087 | 0.260 | 0.013 |
| 1 | semantic | 50000 | task_regret | -0.074 | 0.201 | 0.014 |
| 1 | semantic | 50000 | average_original_regret | -0.018 | 0.012 | 0.003 |
| 1 | semantic | 100000 | success | 0.162 | 0.320 | 0.055 |
| 1 | semantic | 100000 | task_regret | -0.100 | 0.154 | 0.040 |
| 1 | semantic | 100000 | average_original_regret | -0.040 | 0.028 | 0.005 |
| 1 | semantic | 200000 | success | 0.009 | 0.029 | 0.029 |
| 1 | semantic | 200000 | task_regret | -0.017 | 0.084 | 0.025 |
| 1 | semantic | 200000 | average_original_regret | -0.045 | 0.056 | 0.009 |
| 1 | semantic | 500000 | success | 0 | 0.000 | 0.000 |
| 1 | semantic | 500000 | task_regret | -0.019 | 0.057 | 0.024 |
| 1 | semantic | 500000 | average_original_regret | -0.025 | 0.062 | 0.020 |
| 1 | semantic | 1000000 | success | 0 | 0.000 | 0.000 |
| 1 | semantic | 1000000 | task_regret | -0.024 | 0.064 | 0.023 |
| 1 | semantic | 1000000 | average_original_regret | -0.023 | 0.060 | 0.021 |
| 1 | semantic_strong | 0 | success | 0.000 | 0.000 | 0.000 |
| 1 | semantic_strong | 0 | task_regret | 0.000 | 0.000 | 0.000 |
| 1 | semantic_strong | 10000 | success | 0.084 | 0.182 | 0.052 |
| 1 | semantic_strong | 10000 | task_regret | -0.077 | 0.147 | 0.042 |
| 1 | semantic_strong | 10000 | average_original_regret | -0.003 | 0.005 | 0.006 |
| 1 | semantic_strong | 25000 | success | 0.063 | 0.105 | 0.052 |
| 1 | semantic_strong | 25000 | task_regret | -0.064 | 0.084 | 0.043 |
| 1 | semantic_strong | 25000 | average_original_regret | -0.008 | 0.006 | 0.003 |
| 1 | semantic_strong | 50000 | success | 0.087 | 0.263 | 0.012 |
| 1 | semantic_strong | 50000 | task_regret | -0.074 | 0.202 | 0.013 |
| 1 | semantic_strong | 50000 | average_original_regret | -0.019 | 0.013 | 0.003 |
| 1 | semantic_strong | 100000 | success | 0.162 | 0.320 | 0.055 |
| 1 | semantic_strong | 100000 | task_regret | -0.091 | 0.163 | 0.039 |
| 1 | semantic_strong | 100000 | average_original_regret | -0.034 | 0.047 | 0.006 |
| 1 | semantic_strong | 200000 | success | 0.009 | 0.029 | 0.029 |
| 1 | semantic_strong | 200000 | task_regret | -0.009 | 0.093 | 0.021 |
| 1 | semantic_strong | 200000 | average_original_regret | -0.038 | 0.071 | 0.012 |
| 1 | semantic_strong | 500000 | success | 0 | 0.000 | 0.000 |
| 1 | semantic_strong | 500000 | task_regret | -0.006 | 0.080 | 0.026 |
| 1 | semantic_strong | 500000 | average_original_regret | -0.015 | 0.078 | 0.024 |
| 1 | semantic_strong | 1000000 | success | 0 | 0.000 | 0.000 |
| 1 | semantic_strong | 1000000 | task_regret | -0.010 | 0.087 | 0.025 |
| 1 | semantic_strong | 1000000 | average_original_regret | -0.011 | 0.077 | 0.024 |
| 19/20 | distance | 0 | success | 0.000 | 0.000 | 0.000 |
| 19/20 | distance | 0 | task_regret | 0.000 | 0.000 | 0.000 |
| 19/20 | distance | 10000 | success | 0.231 | 0.260 | 0.063 |
| 19/20 | distance | 10000 | task_regret | -0.175 | 0.197 | 0.047 |
| 19/20 | distance | 10000 | average_original_regret | -0.008 | 0.008 | 0.004 |
| 19/20 | distance | 25000 | success | 0.175 | 0.303 | 0.059 |
| 19/20 | distance | 25000 | task_regret | -0.140 | 0.206 | 0.055 |
| 19/20 | distance | 25000 | average_original_regret | -0.024 | 0.012 | 0.003 |
| 19/20 | distance | 50000 | success | 0.123 | 0.432 | 0.041 |
| 19/20 | distance | 50000 | task_regret | -0.107 | 0.329 | 0.032 |
| 19/20 | distance | 50000 | average_original_regret | -0.054 | 0.019 | 0.006 |
| 19/20 | distance | 100000 | success | 0.074 | 0.263 | 0.055 |
| 19/20 | distance | 100000 | task_regret | -0.103 | 0.236 | 0.037 |
| 19/20 | distance | 100000 | average_original_regret | -0.113 | 0.058 | 0.009 |
| 19/20 | distance | 200000 | success | 0.009 | 0.029 | 0.029 |
| 19/20 | distance | 200000 | task_regret | -0.096 | 0.170 | 0.021 |
| 19/20 | distance | 200000 | average_original_regret | -0.139 | 0.144 | 0.013 |
| 19/20 | distance | 500000 | success | 0 | 0.000 | 0.000 |
| 19/20 | distance | 500000 | task_regret | -0.109 | 0.161 | 0.024 |
| 19/20 | distance | 500000 | average_original_regret | -0.125 | 0.165 | 0.022 |
| 19/20 | distance | 1000000 | success | 0 | 0.000 | 0.000 |
| 19/20 | distance | 1000000 | task_regret | -0.105 | 0.162 | 0.022 |
| 19/20 | distance | 1000000 | average_original_regret | -0.119 | 0.167 | 0.022 |
| 19/20 | distance_strong | 0 | success | 0.000 | 0.000 | 0.000 |
| 19/20 | distance_strong | 0 | task_regret | 0.000 | 0.000 | 0.000 |
| 19/20 | distance_strong | 10000 | success | 0.231 | 0.260 | 0.063 |
| 19/20 | distance_strong | 10000 | task_regret | -0.175 | 0.197 | 0.047 |
| 19/20 | distance_strong | 10000 | average_original_regret | -0.008 | 0.008 | 0.004 |
| 19/20 | distance_strong | 25000 | success | 0.175 | 0.303 | 0.059 |
| 19/20 | distance_strong | 25000 | task_regret | -0.140 | 0.206 | 0.055 |
| 19/20 | distance_strong | 25000 | average_original_regret | -0.024 | 0.012 | 0.004 |
| 19/20 | distance_strong | 50000 | success | 0.123 | 0.432 | 0.041 |
| 19/20 | distance_strong | 50000 | task_regret | -0.110 | 0.328 | 0.031 |
| 19/20 | distance_strong | 50000 | average_original_regret | -0.056 | 0.021 | 0.006 |
| 19/20 | distance_strong | 100000 | success | 0.064 | 0.270 | 0.060 |
| 19/20 | distance_strong | 100000 | task_regret | -0.102 | 0.241 | 0.042 |
| 19/20 | distance_strong | 100000 | average_original_regret | -0.116 | 0.058 | 0.008 |
| 19/20 | distance_strong | 200000 | success | 0.009 | 0.029 | 0.029 |
| 19/20 | distance_strong | 200000 | task_regret | -0.089 | 0.179 | 0.030 |
| 19/20 | distance_strong | 200000 | average_original_regret | -0.131 | 0.150 | 0.013 |
| 19/20 | distance_strong | 500000 | success | 0 | 0.000 | 0.000 |
| 19/20 | distance_strong | 500000 | task_regret | -0.110 | 0.162 | 0.025 |
| 19/20 | distance_strong | 500000 | average_original_regret | -0.122 | 0.168 | 0.023 |
| 19/20 | distance_strong | 1000000 | success | 0 | 0.000 | 0.000 |
| 19/20 | distance_strong | 1000000 | task_regret | -0.105 | 0.162 | 0.022 |
| 19/20 | distance_strong | 1000000 | average_original_regret | -0.118 | 0.168 | 0.024 |
| 19/20 | semantic | 0 | success | 0.000 | 0.000 | 0.000 |
| 19/20 | semantic | 0 | task_regret | 0.000 | 0.000 | 0.000 |
| 19/20 | semantic | 10000 | success | 0.084 | 0.182 | 0.052 |
| 19/20 | semantic | 10000 | task_regret | -0.076 | 0.148 | 0.042 |
| 19/20 | semantic | 10000 | average_original_regret | -0.003 | 0.006 | 0.006 |
| 19/20 | semantic | 25000 | success | 0.063 | 0.104 | 0.053 |
| 19/20 | semantic | 25000 | task_regret | -0.062 | 0.085 | 0.045 |
| 19/20 | semantic | 25000 | average_original_regret | -0.008 | 0.006 | 0.003 |
| 19/20 | semantic | 50000 | success | 0.087 | 0.267 | 0.010 |
| 19/20 | semantic | 50000 | task_regret | -0.076 | 0.204 | 0.011 |
| 19/20 | semantic | 50000 | average_original_regret | -0.020 | 0.014 | 0.005 |
| 19/20 | semantic | 100000 | success | 0.150 | 0.296 | 0.042 |
| 19/20 | semantic | 100000 | task_regret | -0.090 | 0.144 | 0.035 |
| 19/20 | semantic | 100000 | average_original_regret | -0.039 | 0.027 | 0.008 |
| 19/20 | semantic | 200000 | success | 0.009 | 0.029 | 0.029 |
| 19/20 | semantic | 200000 | task_regret | -0.012 | 0.070 | 0.026 |
| 19/20 | semantic | 200000 | average_original_regret | -0.041 | 0.046 | 0.014 |
| 19/20 | semantic | 500000 | success | 0 | 0.000 | 0.000 |
| 19/20 | semantic | 500000 | task_regret | -0.021 | 0.039 | 0.031 |
| 19/20 | semantic | 500000 | average_original_regret | -0.025 | 0.045 | 0.025 |
| 19/20 | semantic | 1000000 | success | 0 | 0.000 | 0.000 |
| 19/20 | semantic | 1000000 | task_regret | -0.025 | 0.046 | 0.029 |
| 19/20 | semantic | 1000000 | average_original_regret | -0.025 | 0.043 | 0.027 |
| 19/20 | semantic_strong | 0 | success | 0.000 | 0.000 | 0.000 |
| 19/20 | semantic_strong | 0 | task_regret | 0.000 | 0.000 | 0.000 |
| 19/20 | semantic_strong | 10000 | success | 0.084 | 0.182 | 0.052 |
| 19/20 | semantic_strong | 10000 | task_regret | -0.076 | 0.148 | 0.042 |
| 19/20 | semantic_strong | 10000 | average_original_regret | -0.003 | 0.006 | 0.006 |
| 19/20 | semantic_strong | 25000 | success | 0.063 | 0.104 | 0.053 |
| 19/20 | semantic_strong | 25000 | task_regret | -0.063 | 0.085 | 0.045 |
| 19/20 | semantic_strong | 25000 | average_original_regret | -0.008 | 0.007 | 0.003 |
| 19/20 | semantic_strong | 50000 | success | 0.090 | 0.263 | 0.012 |
| 19/20 | semantic_strong | 50000 | task_regret | -0.079 | 0.203 | 0.011 |
| 19/20 | semantic_strong | 50000 | average_original_regret | -0.020 | 0.014 | 0.005 |
| 19/20 | semantic_strong | 100000 | success | 0.150 | 0.296 | 0.042 |
| 19/20 | semantic_strong | 100000 | task_regret | -0.087 | 0.150 | 0.034 |
| 19/20 | semantic_strong | 100000 | average_original_regret | -0.036 | 0.045 | 0.007 |
| 19/20 | semantic_strong | 200000 | success | 0.009 | 0.029 | 0.029 |
| 19/20 | semantic_strong | 200000 | task_regret | -0.003 | 0.079 | 0.024 |
| 19/20 | semantic_strong | 200000 | average_original_regret | -0.035 | 0.064 | 0.010 |
| 19/20 | semantic_strong | 500000 | success | 0 | 0.000 | 0.000 |
| 19/20 | semantic_strong | 500000 | task_regret | -0.014 | 0.049 | 0.026 |
| 19/20 | semantic_strong | 500000 | average_original_regret | -0.017 | 0.057 | 0.020 |
| 19/20 | semantic_strong | 1000000 | success | 0 | 0.000 | 0.000 |
| 19/20 | semantic_strong | 1000000 | task_regret | -0.024 | 0.061 | 0.021 |
| 19/20 | semantic_strong | 1000000 | average_original_regret | -0.020 | 0.056 | 0.021 |

</details>

<details><summary>Semantic coefficient study (68 rows)</summary>

*Source: `origin/sandra:artifacts/learning/coefficient_learning.csv`*

| room | gamma | coefficient | exact_optimal_lengths | exact_value | optimal_length_rate | success_mean | success_seed_sd | success_n | sparse_reward_mean | sparse_reward_seed_sd | sparse_reward_n | discounted_return_mean | discounted_return_seed_sd | discounted_return_n | episode_return_mean | episode_return_seed_sd | episode_return_n | length_mean | length_seed_sd | length_n | successful_length_mean | successful_length_seed_sd | successful_length_n | full_matches_mean | full_matches_seed_sd | full_matches_n | partial_matches_mean | partial_matches_seed_sd | partial_matches_n | additional_full_mean | additional_full_seed_sd | additional_full_n | additional_partial_mean | additional_partial_seed_sd | additional_partial_n | wrong_pickups_mean | wrong_pickups_seed_sd | wrong_pickups_n | wrong_drops_mean | wrong_drops_seed_sd | wrong_drops_n | reward_optimal_mean | reward_optimal_seed_sd | reward_optimal_n | shaped_gap_mean | shaped_gap_seed_sd | shaped_gap_n | task_regret_mean | task_regret_seed_sd | task_regret_n | q_states_mean | q_states_seed_sd | q_states_n | training_seconds_mean | training_seconds_seed_sd | training_seconds_n | completed_episodes_mean | completed_episodes_seed_sd | completed_episodes_n | incomplete_episode_actions_mean | incomplete_episode_actions_seed_sd | incomplete_episode_actions_n | cumulative_train_regret_mean | cumulative_train_regret_seed_sd | cumulative_train_regret_n | average_train_regret_mean | average_train_regret_seed_sd | average_train_regret_n | cumulative_original_regret_mean | cumulative_original_regret_seed_sd | cumulative_original_regret_n | average_original_regret_mean | average_original_regret_seed_sd | average_original_regret_n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1 | 0 | 7 | 61/70 | 0.000 | 1 | 0.000 | 10 | 0.734 | 0.048 | 10 | 0.734 | 0.048 | 10 | 0.734 | 0.048 | 10 | 14.500 | 2.593 | 10 | 14.500 | 2.593 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.097 | 0.265 | 10 | 0.097 | 0.265 | 10 | 0 | 0.000 | 10 | 0.138 | 0.048 | 10 | 0.138 | 0.048 | 10 | 36013.400 | 2050.253 | 10 | 2.051 | 0.042 | 10 | 58434.900 | 8987.999 | 10 | 8.100 | 2.644 | 10 | 11138.990 | 1157.528 | 10 | 0.197 | 0.047 | 10 | 11138.990 | 1157.528 | 10 | 0.197 | 0.047 | 10 |
| 0 | 1 | 9/14 | 7 | 149/140 | 0.000 | 1 | 0.000 | 10 | 0.791 | 0.037 | 10 | 0.983 | 0.037 | 10 | 0.983 | 0.037 | 10 | 11.400 | 2.011 | 10 | 11.400 | 2.011 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.081 | 0.037 | 10 | 0.081 | 0.037 | 10 | 30748.900 | 1449.601 | 10 | 3.679 | 0.070 | 10 | 73892.100 | 11151.104 | 10 | 4.400 | 3.748 | 10 | 9877.043 | 1411.871 | 10 | 0.139 | 0.037 | 10 | 9083.223 | 1432.509 | 10 | 0.128 | 0.036 | 10 |
| 0 | 1 | 1 | 7 | 41/35 | 0.000 | 1 | 0.000 | 10 | 0.792 | 0.036 | 10 | 1.092 | 0.036 | 10 | 1.092 | 0.036 | 10 | 11.300 | 1.947 | 10 | 11.300 | 1.947 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.079 | 0.036 | 10 | 0.079 | 0.036 | 10 | 30917.100 | 1492.798 | 10 | 2.279 | 0.017 | 10 | 71781.700 | 8595.508 | 10 | 4.500 | 3.171 | 10 | 10602.914 | 1096.747 | 10 | 0.151 | 0.031 | 10 | 9355.649 | 1104.301 | 10 | 0.133 | 0.029 | 10 |
| 0 | 1 | 81/70 | 7 | 853/700 | 0.000 | 1 | 0.000 | 10 | 0.792 | 0.036 | 10 | 1.140 | 0.036 | 10 | 1.140 | 0.036 | 10 | 11.300 | 1.947 | 10 | 11.300 | 1.947 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.079 | 0.036 | 10 | 0.079 | 0.036 | 10 | 31108.200 | 1570.323 | 10 | 3.826 | 0.053 | 10 | 73848.200 | 10041.807 | 10 | 4.300 | 4.373 | 10 | 10539.148 | 1256.064 | 10 | 0.147 | 0.034 | 10 | 9089.699 | 1289.381 | 10 | 0.127 | 0.032 | 10 |
| 0 | 1 | 9/7 | 7/14 | 44/35 | 0.200 | 1 | 0.000 | 10 | 0.785 | 0.038 | 10 | 1.171 | 0.038 | 10 | 1.171 | 0.038 | 10 | 11.700 | 2.058 | 10 | 11.700 | 2.058 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.086 | 0.038 | 10 | 0.086 | 0.038 | 10 | 30923.700 | 1827.583 | 10 | 3.826 | 0.169 | 10 | 72490 | 11527.342 | 10 | 4.700 | 3.368 | 10 | 10870.588 | 1416.314 | 10 | 0.156 | 0.040 | 10 | 9265.458 | 1481.628 | 10 | 0.133 | 0.038 | 10 |
| 0 | 1 | 99/70 | 14 | 229/175 | 0.200 | 1 | 0.000 | 10 | 0.776 | 0.030 | 10 | 1.200 | 0.030 | 10 | 1.200 | 0.030 | 10 | 12.200 | 1.619 | 10 | 12.200 | 1.619 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.108 | 0.030 | 10 | 0.096 | 0.030 | 10 | 31016.600 | 1535.957 | 10 | 3.812 | 0.066 | 10 | 69432.900 | 9109.017 | 10 | 5.800 | 3.425 | 10 | 12344.625 | 1025.623 | 10 | 0.182 | 0.034 | 10 | 9660.723 | 1175.848 | 10 | 0.143 | 0.032 | 10 |
| 0 | 1 | 37/14 | 14 | 9/5 | 0.100 | 1 | 0.000 | 10 | 0.785 | 0.034 | 10 | 1.578 | 0.034 | 10 | 1.578 | 0.034 | 10 | 11.700 | 1.829 | 10 | 11.700 | 1.829 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.222 | 0.034 | 10 | 0.086 | 0.034 | 10 | 31142.600 | 1893.646 | 10 | 3.800 | 0.099 | 10 | 71401.700 | 9112.801 | 10 | 7.200 | 6.680 | 10 | 22435.090 | 229.224 | 10 | 0.318 | 0.036 | 10 | 9407.816 | 1170.593 | 10 | 0.135 | 0.031 | 10 |
| 0 | 1 | 4 | 14 | 82/35 | 0.100 | 1 | 0.000 | 10 | 0.794 | 0.040 | 10 | 1.994 | 0.040 | 10 | 1.994 | 0.040 | 10 | 11.200 | 2.201 | 10 | 11.200 | 2.201 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.349 | 0.040 | 10 | 0.077 | 0.040 | 10 | 31461.700 | 2025.131 | 10 | 2.349 | 0.027 | 10 | 73124.700 | 10607.710 | 10 | 6 | 2.261 | 10 | 34093.502 | 1673.955 | 10 | 0.472 | 0.043 | 10 | 9188.410 | 1364.585 | 10 | 0.130 | 0.035 | 10 |
| 1 | 1 | 0 | 4 | 227/245 | 0.700 | 1 | 0.000 | 10 | 0.919 | 0.013 | 10 | 0.919 | 0.013 | 10 | 0.919 | 0.013 | 10 | 4.400 | 0.699 | 10 | 4.400 | 0.699 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.700 | 0.483 | 10 | 0.007 | 0.013 | 10 | 0.007 | 0.013 | 10 | 15616.800 | 534.704 | 10 | 2.394 | 0.072 | 10 | 173412.100 | 25649.068 | 10 | 1.800 | 1.398 | 10 | 5746.803 | 1884.242 | 10 | 0.036 | 0.018 | 10 | 5746.803 | 1884.242 | 10 | 0.036 | 0.018 | 10 |
| 1 | 1 | 9/98 | 4 | 187/196 | 0.700 | 1 | 0.000 | 10 | 0.917 | 0.018 | 10 | 0.945 | 0.018 | 10 | 0.945 | 0.018 | 10 | 4.500 | 0.972 | 10 | 4.500 | 0.972 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.700 | 0.483 | 10 | 0.009 | 0.018 | 10 | 0.009 | 0.018 | 10 | 15132.800 | 399.408 | 10 | 3.586 | 0.077 | 10 | 175561.400 | 23215.859 | 10 | 1.100 | 0.994 | 10 | 5599.750 | 1707.411 | 10 | 0.034 | 0.017 | 10 | 5578.288 | 1706.328 | 10 | 0.034 | 0.017 | 10 |
| 1 | 1 | 81/490 | 4 | 4783/4900 | 0.800 | 1 | 0.000 | 10 | 0.921 | 0.012 | 10 | 0.971 | 0.012 | 10 | 0.971 | 0.012 | 10 | 4.300 | 0.675 | 10 | 4.300 | 0.675 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.800 | 0.422 | 10 | 0.006 | 0.012 | 10 | 0.006 | 0.012 | 10 | 15190.700 | 545.139 | 10 | 3.573 | 0.066 | 10 | 186455.300 | 21051.805 | 10 | 2.200 | 1.989 | 10 | 4816.470 | 1549.216 | 10 | 0.027 | 0.013 | 10 | 4777.900 | 1547.883 | 10 | 0.027 | 0.013 | 10 |
| 1 | 1 | 9/49 | 4/7 | 481/490 | 0.500 | 1 | 0.000 | 10 | 0.916 | 0.013 | 10 | 0.971 | 0.013 | 10 | 0.971 | 0.013 | 10 | 4.600 | 0.699 | 10 | 4.600 | 0.699 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.500 | 0.527 | 10 | 0.011 | 0.013 | 10 | 0.011 | 0.013 | 10 | 15155.400 | 698.174 | 10 | 3.534 | 0.059 | 10 | 180187 | 23561.552 | 10 | 2.400 | 1.430 | 10 | 5279.878 | 1733.315 | 10 | 0.031 | 0.014 | 10 | 5237.554 | 1731.702 | 10 | 0.031 | 0.014 | 10 |
| 1 | 1 | 99/490 | 7 | 1216/1225 | 0.000 | 1 | 0.000 | 10 | 0.919 | 0.009 | 10 | 0.980 | 0.009 | 10 | 0.980 | 0.009 | 10 | 4.400 | 0.516 | 10 | 4.400 | 0.516 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.013 | 0.009 | 10 | 0.007 | 0.009 | 10 | 15116.300 | 494.523 | 10 | 3.561 | 0.045 | 10 | 180673.500 | 21644.705 | 10 | 2.200 | 1.398 | 10 | 6247.584 | 1472.214 | 10 | 0.036 | 0.013 | 10 | 5203.755 | 1590.463 | 10 | 0.030 | 0.013 | 10 |
| 1 | 1 | 1 | 7 | 103/70 | 0.000 | 1 | 0.000 | 10 | 0.914 | 0.029 | 10 | 1.244 | 0.068 | 10 | 1.244 | 0.068 | 10 | 4.700 | 1.567 | 10 | 4.700 | 1.567 | 10 | 1.100 | 0.316 | 10 | 0 | 0.000 | 10 | 0.100 | 0.316 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.228 | 0.068 | 10 | 0.013 | 0.029 | 10 | 15137.500 | 545.089 | 10 | 2.581 | 0.095 | 10 | 185147.700 | 18580.384 | 10 | 1.500 | 1.269 | 10 | 50169.355 | 3629.680 | 10 | 0.272 | 0.009 | 10 | 4874.041 | 1365.415 | 10 | 0.027 | 0.010 | 10 |
| 1 | 1 | 205/98 | 7 | 521/245 | 0.300 | 1 | 0.000 | 10 | 0.906 | 0.025 | 10 | 1.722 | 0.279 | 10 | 1.722 | 0.279 | 10 | 5.100 | 1.370 | 10 | 5.100 | 1.370 | 10 | 1.300 | 0.483 | 10 | 0 | 0.000 | 10 | 0.300 | 0.483 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.300 | 0.483 | 10 | 0.404 | 0.279 | 10 | 0.020 | 0.025 | 10 | 15538.200 | 514.245 | 10 | 3.530 | 0.058 | 10 | 184137.800 | 12447.418 | 10 | 2.200 | 2.201 | 10 | 107311.270 | 7693.488 | 10 | 0.584 | 0.037 | 10 | 4948.315 | 915.305 | 10 | 0.027 | 0.007 | 10 |
| 1 | 1 | 4 | 7 | 229/70 | 0.000 | 1 | 0.000 | 10 | 0.827 | 0.022 | 10 | 3.227 | 0.022 | 10 | 3.227 | 0.022 | 10 | 9.400 | 1.174 | 10 | 9.400 | 1.174 | 10 | 2 | 0.000 | 10 | 0 | 0.000 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.044 | 0.022 | 10 | 0.099 | 0.022 | 10 | 16659.100 | 560.267 | 10 | 2.568 | 0.086 | 10 | 103462 | 22210.590 | 10 | 7.400 | 11.067 | 10 | 44177.434 | 34760.116 | 10 | 0.394 | 0.211 | 10 | 10879.481 | 1632.987 | 10 | 0.112 | 0.037 | 10 |
| 1 | 19/20 | 0 | 4 | 1556993/1960000 | 0.800 | 1 | 0.000 | 10 | 0.919 | 0.018 | 10 | 0.774 | 0.050 | 10 | 0.919 | 0.018 | 10 | 4.400 | 0.966 | 10 | 4.400 | 0.966 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.800 | 0.422 | 10 | 0.021 | 0.050 | 10 | 0.007 | 0.018 | 10 | 15811 | 544.931 | 10 | 2.492 | 0.048 | 10 | 180077.900 | 25386.082 | 10 | 1.400 | 1.430 | 10 | 11773.379 | 5131.973 | 10 | 0.071 | 0.046 | 10 | 5257.778 | 1864.673 | 10 | 0.031 | 0.018 | 10 |
| 1 | 19/20 | 703207/2122680 | 4 | 6931179/7840000 | 0.900 | 1 | 0.000 | 10 | 0.925 | 0.006 | 10 | 0.878 | 0.019 | 10 | 1.024 | 0.006 | 10 | 4.100 | 0.316 | 10 | 4.100 | 0.316 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.900 | 0.316 | 10 | 0.006 | 0.019 | 10 | 0.002 | 0.006 | 10 | 15236.500 | 533.167 | 10 | 3.570 | 0.056 | 10 | 190907.100 | 14321.051 | 10 | 1.900 | 1.370 | 10 | 10404.652 | 3382.690 | 10 | 0.056 | 0.022 | 10 | 4451.144 | 1051.070 | 10 | 0.024 | 0.007 | 10 |
| 1 | 19/20 | 2109621/3537800 | 4 | 37468723/39200000 | 0.900 | 1 | 0.000 | 10 | 0.925 | 0.006 | 10 | 0.950 | 0.020 | 10 | 1.104 | 0.006 | 10 | 4.100 | 0.316 | 10 | 4.100 | 0.316 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.900 | 0.316 | 10 | 0.006 | 0.020 | 10 | 0.002 | 0.006 | 10 | 15311.300 | 524.810 | 10 | 3.542 | 0.058 | 10 | 187296.900 | 19605.826 | 10 | 2.400 | 1.713 | 10 | 11889.521 | 4704.355 | 10 | 0.067 | 0.035 | 10 | 4715.874 | 1440.527 | 10 | 0.026 | 0.011 | 10 |
| 1 | 19/20 | 703207/1061340 | 4/7 | 3817193/3920000 | 1.000 | 1 | 0.000 | 10 | 0.927 | 0.000 | 10 | 0.974 | 0.000 | 10 | 1.125 | 0.000 | 10 | 4 | 0.000 | 10 | 4 | 0.000 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 1 | 0.000 | 10 | 0.000 | 0.000 | 10 | 0.000 | 0.000 | 10 | 15379.400 | 574.347 | 10 | 3.560 | 0.047 | 10 | 196014.300 | 13459.268 | 10 | 2 | 1.563 | 10 | 9928.290 | 3368.549 | 10 | 0.052 | 0.021 | 10 | 4075.380 | 989.093 | 10 | 0.021 | 0.007 | 10 |
| 1 | 19/20 | 7735277/10613400 | 7 | 315824392813/313600000000 | 0.000 | 1 | 0.000 | 10 | 0.927 | 0.000 | 10 | 0.992 | 0.000 | 10 | 1.145 | 0.000 | 10 | 4 | 0.000 | 10 | 4 | 0.000 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.015 | 0.000 | 10 | 0.000 | 0.000 | 10 | 15296.200 | 419.151 | 10 | 3.537 | 0.042 | 10 | 193497.400 | 13724.257 | 10 | 1 | 1.247 | 10 | 13660.974 | 3294.315 | 10 | 0.072 | 0.022 | 10 | 4259.913 | 1008.220 | 10 | 0.022 | 0.007 | 10 |
| 1 | 19/20 | 1 | 7 | 5122720321/4480000000 | 0.000 | 1 | 0.000 | 10 | 0.925 | 0.006 | 10 | 1.058 | 0.022 | 10 | 1.225 | 0.006 | 10 | 4.100 | 0.316 | 10 | 4.100 | 0.316 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.085 | 0.022 | 10 | 0.002 | 0.006 | 10 | 15304 | 453.162 | 10 | 2.471 | 0.049 | 10 | 195347 | 19523.248 | 10 | 1.400 | 1.578 | 10 | 25977.879 | 3613.492 | 10 | 0.136 | 0.038 | 10 | 4124.777 | 1434.155 | 10 | 0.022 | 0.011 | 10 |
| 1 | 19/20 | 4948567/2122680 | 7 | 113707939427/62720000000 | 0.300 | 1 | 0.000 | 10 | 0.886 | 0.037 | 10 | 1.627 | 0.179 | 10 | 2.005 | 0.327 | 10 | 6.200 | 1.989 | 10 | 6.200 | 1.989 | 10 | 1.600 | 0.516 | 10 | 0 | 0.000 | 10 | 0.600 | 0.516 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.300 | 0.483 | 10 | 0.186 | 0.179 | 10 | 0.040 | 0.037 | 10 | 15761.800 | 580.901 | 10 | 3.600 | 0.077 | 10 | 175220.200 | 28329.299 | 10 | 2 | 1.633 | 10 | 70143.990 | 23700.362 | 10 | 0.391 | 0.101 | 10 | 5603.829 | 2083.013 | 10 | 0.035 | 0.019 | 10 |
| 1 | 19/20 | 4 | 7 | 11881485061/4480000000 | 0.400 | 1 | 0.000 | 10 | 0.853 | 0.017 | 10 | 2.552 | 0.098 | 10 | 3.253 | 0.017 | 10 | 8 | 0.943 | 10 | 8 | 0.943 | 10 | 2 | 0.000 | 10 | 0 | 0.000 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.400 | 0.516 | 10 | 0.100 | 0.098 | 10 | 0.073 | 0.017 | 10 | 16619.300 | 779.717 | 10 | 2.516 | 0.031 | 10 | 110720 | 29806.426 | 10 | 4.400 | 2.989 | 10 | 48722.981 | 31242.885 | 10 | 0.427 | 0.141 | 10 | 10346.776 | 2191.065 | 10 | 0.102 | 0.036 | 10 |
| 2 | 1 | 0 | 7 | 61/70 | 0.100 | 1 | 0.000 | 10 | 0.697 | 0.081 | 10 | 0.697 | 0.081 | 10 | 0.697 | 0.081 | 10 | 16.500 | 4.428 | 10 | 16.500 | 4.428 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.438 | 0.714 | 10 | 0.438 | 0.714 | 10 | 0.100 | 0.316 | 10 | 0.174 | 0.081 | 10 | 0.174 | 0.081 | 10 | 50986.500 | 5623.948 | 10 | 2.523 | 0.045 | 10 | 51602.600 | 16541.457 | 10 | 5.500 | 5.276 | 10 | 12186.326 | 2122.842 | 10 | 0.261 | 0.088 | 10 | 12186.326 | 2122.842 | 10 | 0.261 | 0.088 | 10 |
| 2 | 1 | 9/49 | 7 | 227/245 | 0.000 | 1 | 0.000 | 10 | 0.690 | 0.031 | 10 | 0.765 | 0.032 | 10 | 0.765 | 0.032 | 10 | 16.900 | 1.663 | 10 | 16.900 | 1.663 | 10 | 1 | 0.000 | 10 | 1.100 | 0.316 | 10 | 0 | 0.000 | 10 | 1 | 0.000 | 10 | 0.163 | 0.200 | 10 | 0.163 | 0.200 | 10 | 0 | 0.000 | 10 | 0.162 | 0.032 | 10 | 0.182 | 0.031 | 10 | 37426 | 681.882 | 10 | 3.771 | 0.069 | 10 | 46912.300 | 4170.401 | 10 | 9.600 | 6.004 | 10 | 11664.393 | 699.600 | 10 | 0.252 | 0.038 | 10 | 12619.419 | 539.215 | 10 | 0.272 | 0.037 | 10 |
| 2 | 1 | 81/245 | 7 | 1189/1225 | 0.000 | 1 | 0.000 | 10 | 0.679 | 0.070 | 10 | 0.814 | 0.061 | 10 | 0.814 | 0.061 | 10 | 17.500 | 3.808 | 10 | 17.500 | 3.808 | 10 | 1 | 0.000 | 10 | 1.100 | 0.316 | 10 | 0 | 0.000 | 10 | 1 | 0.000 | 10 | 0.222 | 0.261 | 10 | 0.222 | 0.261 | 10 | 0 | 0.000 | 10 | 0.156 | 0.061 | 10 | 0.193 | 0.070 | 10 | 37259.400 | 638.256 | 10 | 3.734 | 0.054 | 10 | 46671.500 | 6456.327 | 10 | 8.900 | 5.971 | 10 | 10943.579 | 936.611 | 10 | 0.242 | 0.060 | 10 | 12648.502 | 834.196 | 10 | 0.279 | 0.065 | 10 |
| 2 | 1 | 18/49 | 7/9/11 | 481/490 | 0.000 | 1 | 0.000 | 10 | 0.691 | 0.031 | 10 | 0.842 | 0.035 | 10 | 0.842 | 0.035 | 10 | 16.800 | 1.687 | 10 | 16.800 | 1.687 | 10 | 1 | 0.000 | 10 | 1.100 | 0.316 | 10 | 0 | 0.000 | 10 | 1 | 0.000 | 10 | 0.206 | 0.210 | 10 | 0.206 | 0.210 | 10 | 0 | 0.000 | 10 | 0.140 | 0.035 | 10 | 0.180 | 0.031 | 10 | 37282.800 | 761.769 | 10 | 3.766 | 0.058 | 10 | 45988.300 | 4220.905 | 10 | 8.400 | 5.441 | 10 | 10791.819 | 848.833 | 10 | 0.238 | 0.040 | 10 | 12738.161 | 545.100 | 10 | 0.280 | 0.039 | 10 |
| 2 | 1 | 99/245 | 11 | 1 | 0.000 | 1 | 0.000 | 10 | 0.691 | 0.038 | 10 | 0.857 | 0.041 | 10 | 0.857 | 0.041 | 10 | 16.800 | 2.044 | 10 | 16.800 | 2.044 | 10 | 1 | 0.000 | 10 | 1.100 | 0.316 | 10 | 0 | 0.000 | 10 | 1 | 0.000 | 10 | 0.181 | 0.199 | 10 | 0.181 | 0.199 | 10 | 0 | 0.000 | 10 | 0.143 | 0.041 | 10 | 0.180 | 0.038 | 10 | 37103.700 | 824.510 | 10 | 3.796 | 0.069 | 10 | 46767.400 | 4559.471 | 10 | 7.100 | 4.701 | 10 | 10811.474 | 983.056 | 10 | 0.235 | 0.045 | 10 | 12635.985 | 588.821 | 10 | 0.274 | 0.042 | 10 |
| 2 | 1 | 1 | 11 | 318/245 | 0.000 | 1 | 0.000 | 10 | 0.655 | 0.056 | 10 | 1.115 | 0.040 | 10 | 1.115 | 0.040 | 10 | 18.800 | 3.048 | 10 | 18.800 | 3.048 | 10 | 1 | 0.000 | 10 | 1.600 | 0.516 | 10 | 0 | 0.000 | 10 | 1 | 0.000 | 10 | 0.128 | 0.161 | 10 | 0.128 | 0.161 | 10 | 0 | 0.000 | 10 | 0.183 | 0.040 | 10 | 0.217 | 0.056 | 10 | 37551.400 | 923.523 | 10 | 3.016 | 0.162 | 10 | 43425.700 | 4678.603 | 10 | 10.900 | 7.520 | 10 | 12295.478 | 1343.407 | 10 | 0.287 | 0.045 | 10 | 13064.422 | 602.538 | 10 | 0.305 | 0.047 | 10 |
| 2 | 1 | 107/49 | 11 | 463/245 | 0.000 | 1 | 0.000 | 10 | 0.594 | 0.068 | 10 | 1.686 | 0.068 | 10 | 1.686 | 0.068 | 10 | 22.100 | 3.725 | 10 | 22.100 | 3.725 | 10 | 1 | 0.000 | 10 | 2 | 0.000 | 10 | 0 | 0.000 | 10 | 1 | 0.000 | 10 | 0.103 | 0.128 | 10 | 0.103 | 0.128 | 10 | 0 | 0.000 | 10 | 0.204 | 0.068 | 10 | 0.277 | 0.068 | 10 | 37408.400 | 691.663 | 10 | 3.837 | 0.071 | 10 | 39652 | 5383.819 | 10 | 14 | 12.771 | 10 | 13430.711 | 1097.609 | 10 | 0.347 | 0.066 | 10 | 13551.296 | 694.737 | 10 | 0.349 | 0.058 | 10 |
| 2 | 1 | 4 | 11 | 1371/490 | 0.000 | 1 | 0.000 | 10 | 0.585 | 0.064 | 10 | 2.585 | 0.064 | 10 | 2.585 | 0.064 | 10 | 22.600 | 3.502 | 10 | 22.600 | 3.502 | 10 | 1 | 0.000 | 10 | 2 | 0.000 | 10 | 0 | 0.000 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.213 | 0.064 | 10 | 0.287 | 0.064 | 10 | 37378.500 | 767.593 | 10 | 2.595 | 0.040 | 10 | 39103.100 | 5226.722 | 10 | 12.900 | 4.954 | 10 | 15836.048 | 1076.345 | 10 | 0.414 | 0.075 | 10 | 13620.649 | 673.909 | 10 | 0.355 | 0.059 | 10 |
| 2 | 19/20 | 0 | 7 | 2869798741/4480000000 | 0.100 | 1 | 0.000 | 10 | 0.697 | 0.081 | 10 | 0.331 | 0.132 | 10 | 0.697 | 0.081 | 10 | 16.500 | 4.428 | 10 | 16.500 | 4.428 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.438 | 0.719 | 10 | 0.438 | 0.719 | 10 | 0.100 | 0.316 | 10 | 0.309 | 0.132 | 10 | 0.174 | 0.081 | 10 | 51171 | 5300.414 | 10 | 2.535 | 0.030 | 10 | 51681.500 | 16747.126 | 10 | 6.300 | 5.078 | 10 | 16859.935 | 3378.591 | 10 | 0.361 | 0.120 | 10 | 12179.847 | 2149.046 | 10 | 0.261 | 0.088 | 10 |
| 2 | 19/20 | 57324167949/95554788280 | 7 | 476911347678418507/611550644992000000 | 0.000 | 1 | 0.000 | 10 | 0.724 | 0.050 | 10 | 0.510 | 0.087 | 10 | 0.964 | 0.050 | 10 | 15 | 2.708 | 10 | 15 | 2.708 | 10 | 1 | 0.000 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.270 | 0.087 | 10 | 0.147 | 0.050 | 10 | 37508.500 | 1067.164 | 10 | 3.822 | 0.108 | 10 | 52303.600 | 8177.117 | 10 | 9 | 5.963 | 10 | 17786.125 | 1444.625 | 10 | 0.351 | 0.080 | 10 | 11919.473 | 1054.901 | 10 | 0.236 | 0.058 | 10 |
| 2 | 19/20 | 1 | 7 | 3909760321/4480000000 | 0.000 | 1 | 0.000 | 10 | 0.724 | 0.040 | 10 | 0.607 | 0.079 | 10 | 1.124 | 0.040 | 10 | 15 | 2.160 | 10 | 15 | 2.160 | 10 | 1 | 0.000 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.266 | 0.079 | 10 | 0.147 | 0.040 | 10 | 37354.400 | 831.465 | 10 | 2.587 | 0.027 | 10 | 51824 | 6251.894 | 10 | 7.100 | 4.677 | 10 | 17894.613 | 1770.089 | 10 | 0.353 | 0.068 | 10 | 11981.501 | 807.452 | 10 | 0.235 | 0.040 | 10 |
| 2 | 19/20 | 515917511541/477773941400 | 7 | 13626067471172674087/15288766124800000000 | 0.000 | 1 | 0.000 | 10 | 0.719 | 0.029 | 10 | 0.621 | 0.061 | 10 | 1.162 | 0.046 | 10 | 15.300 | 1.567 | 10 | 15.300 | 1.567 | 10 | 1 | 0.000 | 10 | 1.100 | 0.316 | 10 | 0 | 0.000 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.270 | 0.061 | 10 | 0.152 | 0.029 | 10 | 37598 | 747.823 | 10 | 3.967 | 0.064 | 10 | 50504.400 | 4545.224 | 10 | 7.200 | 4.315 | 10 | 18032.647 | 1253.947 | 10 | 0.361 | 0.052 | 10 | 12153.272 | 589.318 | 10 | 0.243 | 0.033 | 10 |
| 2 | 19/20 | 57324167949/47777394140 | 7/9 | 702594420798786347/764438306240000000 | 0.000 | 1 | 0.000 | 10 | 0.723 | 0.043 | 10 | 0.661 | 0.083 | 10 | 1.215 | 0.043 | 10 | 15.100 | 2.331 | 10 | 15.100 | 2.331 | 10 | 1 | 0.000 | 10 | 1.100 | 0.316 | 10 | 0 | 0.000 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.258 | 0.083 | 10 | 0.149 | 0.043 | 10 | 37768.800 | 1145.951 | 10 | 3.775 | 0.071 | 10 | 52619.700 | 7494.496 | 10 | 10.400 | 6.653 | 10 | 17618.199 | 2032.922 | 10 | 0.345 | 0.078 | 10 | 11880.416 | 967.174 | 10 | 0.232 | 0.047 | 10 |
| 2 | 19/20 | 197971317/164868200 | 9 | 13581456641366002993/14772190720000000000 | 0.000 | 1 | 0.000 | 10 | 0.723 | 0.049 | 10 | 0.663 | 0.095 | 10 | 1.215 | 0.050 | 10 | 15.100 | 2.685 | 10 | 15.100 | 2.685 | 10 | 1 | 0.000 | 10 | 1.100 | 0.316 | 10 | 0 | 0.000 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.257 | 0.095 | 10 | 0.149 | 0.049 | 10 | 37493.700 | 887.572 | 10 | 3.740 | 0.039 | 10 | 51753.600 | 6444.281 | 10 | 10.100 | 5.152 | 10 | 17677.519 | 1917.259 | 10 | 0.350 | 0.076 | 10 | 11989.537 | 830.792 | 10 | 0.237 | 0.044 | 10 |
| 2 | 19/20 | 356436364848180/281320463305441 | 9 | 67665238923508102089360121/72018038606192896000000000 | 0.000 | 1 | 0.000 | 10 | 0.717 | 0.048 | 10 | 0.668 | 0.092 | 10 | 1.237 | 0.050 | 10 | 15.400 | 2.591 | 10 | 15.400 | 2.591 | 10 | 1 | 0.000 | 10 | 1.100 | 0.316 | 10 | 0 | 0.000 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.271 | 0.092 | 10 | 0.154 | 0.048 | 10 | 37548.200 | 1227.910 | 10 | 3.774 | 0.036 | 10 | 50846.400 | 6390.515 | 10 | 8.700 | 5.100 | 10 | 18129.504 | 1892.179 | 10 | 0.365 | 0.076 | 10 | 12107.933 | 823.083 | 10 | 0.243 | 0.044 | 10 |
| 2 | 19/20 | 630565847439/477773941400 | 9 | 5844182915690176855933/6115506449920000000000 | 0.000 | 1 | 0.000 | 10 | 0.712 | 0.049 | 10 | 0.671 | 0.092 | 10 | 1.253 | 0.054 | 10 | 15.700 | 2.669 | 10 | 15.700 | 2.669 | 10 | 1 | 0.000 | 10 | 1.100 | 0.316 | 10 | 0 | 0.000 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.285 | 0.092 | 10 | 0.160 | 0.049 | 10 | 37246.500 | 1043.972 | 10 | 3.733 | 0.042 | 10 | 51268.600 | 6924.661 | 10 | 9.800 | 7.345 | 10 | 18370.606 | 1875.035 | 10 | 0.368 | 0.080 | 10 | 12051.670 | 892.023 | 10 | 0.241 | 0.049 | 10 |
| 2 | 19/20 | 21996813/16486820 | 9/11 | 709080121644306347/738609536000000000 | 0.100 | 1 | 0.000 | 10 | 0.724 | 0.048 | 10 | 0.700 | 0.096 | 10 | 1.272 | 0.050 | 10 | 15 | 2.625 | 10 | 15 | 2.625 | 10 | 1 | 0.000 | 10 | 1.100 | 0.316 | 10 | 0 | 0.000 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.260 | 0.096 | 10 | 0.147 | 0.048 | 10 | 37702.700 | 1022.071 | 10 | 3.780 | 0.047 | 10 | 52572.500 | 7480.669 | 10 | 10.600 | 8.262 | 10 | 17967.125 | 2190.086 | 10 | 0.352 | 0.085 | 10 | 11886.591 | 966.750 | 10 | 0.232 | 0.049 | 10 |
| 2 | 19/20 | 241964943/164868200 | 11 | 5957598082984384960867/5908876288000000000000 | 0.100 | 1 | 0.000 | 10 | 0.723 | 0.044 | 10 | 0.729 | 0.088 | 10 | 1.324 | 0.048 | 10 | 15.100 | 2.378 | 10 | 15.100 | 2.378 | 10 | 1 | 0.000 | 10 | 1.100 | 0.316 | 10 | 0 | 0.000 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.279 | 0.088 | 10 | 0.149 | 0.044 | 10 | 38045.600 | 585.569 | 10 | 3.783 | 0.060 | 10 | 52212.900 | 7416.968 | 10 | 10.400 | 10.480 | 10 | 18854.369 | 1991.491 | 10 | 0.371 | 0.081 | 10 | 11932.399 | 959.977 | 10 | 0.235 | 0.050 | 10 |
| 2 | 19/20 | 87944093/32973640 | 11 | 1703883312210691283853/1181775257600000000000 | 0.100 | 1 | 0.000 | 10 | 0.710 | 0.061 | 10 | 1.021 | 0.115 | 10 | 1.830 | 0.078 | 10 | 15.800 | 3.327 | 10 | 15.800 | 3.327 | 10 | 1 | 0.000 | 10 | 1.200 | 0.422 | 10 | 0 | 0.000 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.420 | 0.115 | 10 | 0.162 | 0.061 | 10 | 37893.500 | 1048.521 | 10 | 3.811 | 0.089 | 10 | 50808.600 | 7837.794 | 10 | 8 | 8.628 | 10 | 26309.782 | 2216.537 | 10 | 0.532 | 0.104 | 10 | 12113.416 | 1010.811 | 10 | 0.246 | 0.058 | 10 |
| 2 | 19/20 | 4 | 11 | 9651751525481231/5017600000000000 | 0.100 | 1 | 0.000 | 10 | 0.726 | 0.047 | 10 | 1.390 | 0.142 | 10 | 2.366 | 0.115 | 10 | 14.900 | 2.558 | 10 | 14.900 | 2.558 | 10 | 1 | 0.000 | 10 | 1.100 | 0.316 | 10 | 0 | 0.000 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.534 | 0.142 | 10 | 0.145 | 0.047 | 10 | 37571.600 | 917.170 | 10 | 2.573 | 0.017 | 10 | 51637.100 | 7547.318 | 10 | 6.300 | 4.968 | 10 | 34533.061 | 2948.136 | 10 | 0.686 | 0.136 | 10 | 12007.426 | 974.066 | 10 | 0.239 | 0.050 | 10 |
| 9 | 1 | 0 | 4 | 227/245 | 0.300 | 1 | 0.000 | 10 | 0.910 | 0.014 | 10 | 0.910 | 0.014 | 10 | 0.910 | 0.014 | 10 | 4.900 | 0.738 | 10 | 4.900 | 0.738 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.300 | 0.483 | 10 | 0.017 | 0.014 | 10 | 0.017 | 0.014 | 10 | 7054.800 | 403.699 | 10 | 2.682 | 0.080 | 10 | 168361.100 | 29175.279 | 10 | 2.500 | 2.321 | 10 | 6074.444 | 2143.913 | 10 | 0.039 | 0.018 | 10 | 6074.444 | 2143.913 | 10 | 0.039 | 0.018 | 10 |
| 9 | 1 | 9/98 | 4 | 187/196 | 0.600 | 1 | 0.000 | 10 | 0.919 | 0.009 | 10 | 0.947 | 0.009 | 10 | 0.947 | 0.009 | 10 | 4.400 | 0.516 | 10 | 4.400 | 0.516 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.600 | 0.516 | 10 | 0.007 | 0.009 | 10 | 0.007 | 0.009 | 10 | 7168 | 381.181 | 10 | 3.576 | 0.059 | 10 | 180819.800 | 24488.140 | 10 | 1.700 | 1.252 | 10 | 5163.241 | 1797.833 | 10 | 0.030 | 0.014 | 10 | 5157.356 | 1799.075 | 10 | 0.030 | 0.014 | 10 |
| 9 | 1 | 81/490 | 4 | 4783/4900 | 0.600 | 1 | 0.000 | 10 | 0.916 | 0.018 | 10 | 0.965 | 0.018 | 10 | 0.965 | 0.018 | 10 | 4.600 | 0.966 | 10 | 4.600 | 0.966 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.600 | 0.516 | 10 | 0.011 | 0.018 | 10 | 0.011 | 0.018 | 10 | 7062.200 | 201.392 | 10 | 3.588 | 0.081 | 10 | 181273.100 | 30377.144 | 10 | 1.600 | 1.578 | 10 | 5133.287 | 2231.788 | 10 | 0.031 | 0.020 | 10 | 5122.704 | 2231.707 | 10 | 0.031 | 0.020 | 10 |
| 9 | 1 | 9/49 | 4/7 | 481/490 | 0.500 | 1 | 0.000 | 10 | 0.914 | 0.015 | 10 | 0.969 | 0.015 | 10 | 0.969 | 0.015 | 10 | 4.700 | 0.823 | 10 | 4.700 | 0.823 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.500 | 0.527 | 10 | 0.013 | 0.015 | 10 | 0.013 | 0.015 | 10 | 7104.100 | 335.202 | 10 | 3.675 | 0.059 | 10 | 178871.400 | 25458.399 | 10 | 1.900 | 1.729 | 10 | 5307.448 | 1868.611 | 10 | 0.032 | 0.015 | 10 | 5298.670 | 1870.527 | 10 | 0.032 | 0.015 | 10 |
| 9 | 1 | 99/490 | 7 | 1216/1225 | 0.000 | 1 | 0.000 | 10 | 0.921 | 0.009 | 10 | 0.982 | 0.009 | 10 | 0.982 | 0.009 | 10 | 4.300 | 0.483 | 10 | 4.300 | 0.483 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.011 | 0.009 | 10 | 0.006 | 0.009 | 10 | 7176.800 | 138.827 | 10 | 3.595 | 0.082 | 10 | 185825.700 | 23536.598 | 10 | 2.300 | 1.059 | 10 | 5824.227 | 1599.939 | 10 | 0.033 | 0.013 | 10 | 4788.164 | 1729.254 | 10 | 0.027 | 0.013 | 10 |
| 9 | 1 | 3/14 | 7 | 1 | 0.000 | 1 | 0.000 | 10 | 0.916 | 0.013 | 10 | 0.980 | 0.013 | 10 | 0.980 | 0.013 | 10 | 4.600 | 0.699 | 10 | 4.600 | 0.699 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.020 | 0.013 | 10 | 0.011 | 0.013 | 10 | 7068.500 | 178.934 | 10 | 3.646 | 0.091 | 10 | 183121.400 | 25219.180 | 10 | 2.700 | 1.767 | 10 | 6682.861 | 1621.685 | 10 | 0.038 | 0.015 | 10 | 4987.540 | 1852.914 | 10 | 0.029 | 0.015 | 10 |
| 9 | 1 | 54/245 | 7 | 2459/2450 | 0.100 | 1 | 0.000 | 10 | 0.912 | 0.019 | 10 | 0.985 | 0.014 | 10 | 0.985 | 0.014 | 10 | 4.800 | 1.033 | 10 | 4.800 | 1.033 | 10 | 1.100 | 0.316 | 10 | 0 | 0.000 | 10 | 0.100 | 0.316 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.100 | 0.316 | 10 | 0.019 | 0.014 | 10 | 0.015 | 0.019 | 10 | 7288.200 | 528.597 | 10 | 3.679 | 0.079 | 10 | 178074.200 | 30490.614 | 10 | 2 | 1.826 | 10 | 6884.018 | 1624.345 | 10 | 0.041 | 0.016 | 10 | 5358.548 | 2240.799 | 10 | 0.033 | 0.020 | 10 |
| 9 | 1 | 12/49 | 7/11 | 499/490 | 0.000 | 1 | 0.000 | 10 | 0.917 | 0.013 | 10 | 0.991 | 0.013 | 10 | 0.991 | 0.013 | 10 | 4.500 | 0.707 | 10 | 4.500 | 0.707 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.028 | 0.013 | 10 | 0.009 | 0.013 | 10 | 7143.700 | 209.965 | 10 | 3.822 | 0.122 | 10 | 184165.500 | 30800.088 | 10 | 2.600 | 1.350 | 10 | 8307.637 | 1695.875 | 10 | 0.048 | 0.019 | 10 | 4910.433 | 2262.631 | 10 | 0.030 | 0.019 | 10 |
| 9 | 1 | 66/245 | 11 | 2549/2450 | 0.000 | 1 | 0.000 | 10 | 0.914 | 0.015 | 10 | 0.994 | 0.015 | 10 | 0.994 | 0.015 | 10 | 4.700 | 0.823 | 10 | 4.700 | 0.823 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.046 | 0.015 | 10 | 0.013 | 0.015 | 10 | 7164.200 | 302.272 | 10 | 3.743 | 0.092 | 10 | 179595.700 | 30103.337 | 10 | 3 | 1.633 | 10 | 11199.833 | 1216.683 | 10 | 0.065 | 0.018 | 10 | 5246.376 | 2211.917 | 10 | 0.032 | 0.018 | 10 |
| 9 | 1 | 1 | 11 | 416/245 | 0.000 | 1 | 0.000 | 10 | 0.923 | 0.008 | 10 | 1.223 | 0.008 | 10 | 1.223 | 0.008 | 10 | 4.200 | 0.422 | 10 | 4.200 | 0.422 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.475 | 0.008 | 10 | 0.004 | 0.008 | 10 | 7179.700 | 318.360 | 10 | 2.613 | 0.037 | 10 | 195481.300 | 17715.494 | 10 | 2.400 | 1.430 | 10 | 96281.791 | 7046.873 | 10 | 0.493 | 0.009 | 10 | 4078.471 | 1302.017 | 10 | 0.022 | 0.009 | 10 |
| 9 | 1 | 104/49 | 11 | 1327/490 | 0.000 | 1 | 0.000 | 10 | 0.917 | 0.018 | 10 | 1.618 | 0.185 | 10 | 1.618 | 0.185 | 10 | 4.500 | 0.972 | 10 | 4.500 | 0.972 | 10 | 1.100 | 0.316 | 10 | 0 | 0.000 | 10 | 0.100 | 0.316 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 1.090 | 0.185 | 10 | 0.009 | 0.018 | 10 | 7323.900 | 380.021 | 10 | 3.662 | 0.078 | 10 | 191331.300 | 23515.623 | 10 | 1.800 | 1.398 | 10 | 220640.161 | 32364.416 | 10 | 1.150 | 0.054 | 10 | 4385.100 | 1727.998 | 10 | 0.024 | 0.014 | 10 |
| 9 | 1 | 4 | 11 | 431/98 | 0.000 | 1 | 0.000 | 10 | 0.912 | 0.046 | 10 | 2.232 | 0.333 | 10 | 2.232 | 0.333 | 10 | 4.800 | 2.530 | 10 | 4.800 | 2.530 | 10 | 1.100 | 0.316 | 10 | 0 | 0.000 | 10 | 0.100 | 0.316 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 2.166 | 0.333 | 10 | 0.015 | 0.046 | 10 | 7308 | 192.645 | 10 | 2.632 | 0.036 | 10 | 202797.700 | 11608.678 | 10 | 2.800 | 3.615 | 10 | 463268.123 | 26934.109 | 10 | 2.284 | 0.017 | 10 | 3542.153 | 852.931 | 10 | 0.018 | 0.006 | 10 |
| 9 | 19/20 | 0 | 4 | 1556993/1960000 | 0.800 | 1 | 0.000 | 10 | 0.923 | 0.008 | 10 | 0.783 | 0.023 | 10 | 0.923 | 0.008 | 10 | 4.200 | 0.422 | 10 | 4.200 | 0.422 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.800 | 0.422 | 10 | 0.011 | 0.023 | 10 | 0.004 | 0.008 | 10 | 6799 | 298.460 | 10 | 2.582 | 0.063 | 10 | 187051.400 | 24762.088 | 10 | 1.400 | 1.075 | 10 | 10873.439 | 5114.418 | 10 | 0.063 | 0.037 | 10 | 4701.199 | 1819.461 | 10 | 0.027 | 0.014 | 10 |
| 9 | 19/20 | 13360933/37978920 | 4 | 45049767961/50638560000 | 0.700 | 1 | 0.000 | 10 | 0.921 | 0.009 | 10 | 0.872 | 0.029 | 10 | 1.027 | 0.009 | 10 | 4.300 | 0.483 | 10 | 4.300 | 0.483 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.700 | 0.483 | 10 | 0.018 | 0.029 | 10 | 0.006 | 0.009 | 10 | 7174.100 | 373.651 | 10 | 3.753 | 0.092 | 10 | 193112.500 | 19248.824 | 10 | 2 | 1.563 | 10 | 10430.717 | 4459.452 | 10 | 0.057 | 0.030 | 10 | 4253.213 | 1414.561 | 10 | 0.023 | 0.010 | 10 |
| 9 | 19/20 | 13360933/21099400 | 4 | 81514009019/84397600000 | 0.800 | 1 | 0.000 | 10 | 0.921 | 0.012 | 10 | 0.947 | 0.042 | 10 | 1.111 | 0.012 | 10 | 4.300 | 0.675 | 10 | 4.300 | 0.675 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.800 | 0.422 | 10 | 0.019 | 0.042 | 10 | 0.006 | 0.012 | 10 | 7172 | 226.283 | 10 | 3.763 | 0.070 | 10 | 196083.100 | 23433.934 | 10 | 2.200 | 1.476 | 10 | 10296.031 | 5696.096 | 10 | 0.057 | 0.042 | 10 | 4034.801 | 1721.586 | 10 | 0.022 | 0.014 | 10 |
| 9 | 19/20 | 13360933/18989460 | 4/7 | 24936532387/25319280000 | 0.900 | 1 | 0.000 | 10 | 0.925 | 0.006 | 10 | 0.978 | 0.020 | 10 | 1.136 | 0.006 | 10 | 4.100 | 0.316 | 10 | 4.100 | 0.316 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.900 | 0.316 | 10 | 0.006 | 0.020 | 10 | 0.002 | 0.006 | 10 | 7129.800 | 222.322 | 10 | 3.756 | 0.053 | 10 | 202279.200 | 15010.395 | 10 | 2.500 | 1.080 | 10 | 8909.216 | 3794.014 | 10 | 0.046 | 0.025 | 10 | 3579.822 | 1102.943 | 10 | 0.018 | 0.008 | 10 |
| 9 | 19/20 | 146970263/189894600 | 7 | 2064662639579167/2025542400000000 | 0.000 | 1 | 0.000 | 10 | 0.927 | 0.000 | 10 | 1.004 | 0.000 | 10 | 1.159 | 0.000 | 10 | 4 | 0.000 | 10 | 4 | 0.000 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.015 | 0.000 | 10 | 0.000 | 0.000 | 10 | 7196.500 | 258.679 | 10 | 3.727 | 0.077 | 10 | 201948.100 | 12872.809 | 10 | 2 | 0.943 | 10 | 12217.616 | 3096.879 | 10 | 0.062 | 0.021 | 10 | 3603.997 | 945.076 | 10 | 0.018 | 0.006 | 10 |
| 9 | 19/20 | 52093467/67218200 | 7 | 319815297031/313600000000 | 0.000 | 1 | 0.000 | 10 | 0.925 | 0.006 | 10 | 0.998 | 0.021 | 10 | 1.157 | 0.006 | 10 | 4.100 | 0.316 | 10 | 4.100 | 0.316 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.022 | 0.021 | 10 | 0.002 | 0.006 | 10 | 7182.200 | 251.073 | 10 | 3.849 | 0.099 | 10 | 197793.300 | 15498.217 | 10 | 1.900 | 1.101 | 10 | 13248.489 | 3754.839 | 10 | 0.069 | 0.026 | 10 | 3909.109 | 1137.929 | 10 | 0.020 | 0.008 | 10 |
| 9 | 19/20 | 101899936949/130248706140 | 7 | 103649031247511/101277120000000 | 0.000 | 1 | 0.000 | 10 | 0.925 | 0.006 | 10 | 1.000 | 0.021 | 10 | 1.159 | 0.006 | 10 | 4.100 | 0.316 | 10 | 4.100 | 0.316 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.024 | 0.021 | 10 | 0.002 | 0.006 | 10 | 7131 | 266.275 | 10 | 3.819 | 0.084 | 10 | 198970 | 14398.531 | 10 | 1.300 | 1.059 | 10 | 13308.308 | 3459.300 | 10 | 0.068 | 0.024 | 10 | 3822.559 | 1057.115 | 10 | 0.020 | 0.007 | 10 |
| 9 | 19/20 | 5788163/6721820 | 7/11 | 8325741829/7840000000 | 0.000 | 1 | 0.000 | 10 | 0.927 | 0.000 | 10 | 1.028 | 0.000 | 10 | 1.185 | 0.000 | 10 | 4 | 0.000 | 10 | 4 | 0.000 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.034 | 0.000 | 10 | 0.000 | 0.000 | 10 | 7178.100 | 223.092 | 10 | 3.869 | 0.049 | 10 | 205077.200 | 9573.838 | 10 | 1.600 | 1.350 | 10 | 15507.547 | 2151.311 | 10 | 0.076 | 0.015 | 10 | 3374.151 | 703.903 | 10 | 0.017 | 0.005 | 10 |
| 9 | 19/20 | 63669793/67218200 | 11 | 8030853652765687/7168000000000000 | 0.000 | 1 | 0.000 | 10 | 0.925 | 0.006 | 10 | 1.044 | 0.021 | 10 | 1.209 | 0.006 | 10 | 4.100 | 0.316 | 10 | 4.100 | 0.316 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.076 | 0.021 | 10 | 0.002 | 0.006 | 10 | 7183.200 | 200.727 | 10 | 3.762 | 0.099 | 10 | 201103.700 | 14156.676 | 10 | 1.600 | 1.265 | 10 | 23616.250 | 2787.783 | 10 | 0.119 | 0.024 | 10 | 3664.912 | 1039.751 | 10 | 0.019 | 0.007 | 10 |
| 9 | 19/20 | 1 | 11 | 5801295147870451/5017600000000000 | 0.000 | 1 | 0.000 | 10 | 0.925 | 0.006 | 10 | 1.058 | 0.022 | 10 | 1.225 | 0.006 | 10 | 4.100 | 0.316 | 10 | 4.100 | 0.316 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.098 | 0.022 | 10 | 0.002 | 0.006 | 10 | 7244.100 | 221.894 | 10 | 2.623 | 0.050 | 10 | 201204.200 | 14221.270 | 10 | 1.400 | 0.966 | 10 | 28013.218 | 2541.055 | 10 | 0.141 | 0.025 | 10 | 3658.242 | 1044.083 | 10 | 0.019 | 0.007 | 10 |
| 9 | 19/20 | 32675443/13443640 | 11 | 21341914641641231/10035200000000000 | 0.000 | 1 | 0.000 | 10 | 0.927 | 0.000 | 10 | 1.452 | 0.000 | 10 | 1.656 | 0.000 | 10 | 4 | 0.000 | 10 | 4 | 0.000 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0.674 | 0.000 | 10 | 0.000 | 0.000 | 10 | 7297.600 | 192.062 | 10 | 3.511 | 0.096 | 10 | 204973.800 | 10607.664 | 10 | 1.500 | 1.179 | 10 | 149009.976 | 3490.965 | 10 | 0.728 | 0.022 | 10 | 3381.200 | 779.121 | 10 | 0.017 | 0.005 | 10 |
| 9 | 19/20 | 4 | 11 | 16013439871081231/5017600000000000 | 0.000 | 1 | 0.000 | 10 | 0.927 | 0.000 | 10 | 1.877 | 0.000 | 10 | 2.127 | 0.000 | 10 | 4 | 0.000 | 10 | 4 | 0.000 | 10 | 1 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 0 | 0.000 | 10 | 1.314 | 0.000 | 10 | 0.000 | 0.000 | 10 | 7293.300 | 178.883 | 10 | 2.525 | 0.164 | 10 | 209516.400 | 887.860 | 10 | 1.500 | 1.900 | 10 | 286388.268 | 946.873 | 10 | 1.367 | 0.001 | 10 | 3047.898 | 65.320 | 10 | 0.015 | 0.000 | 10 |

</details>

<details><summary>Paired differences across each breakpoint (70 rows)</summary>

*Source: `origin/sandra:artifacts/learning/paired_coefficient_differences.csv`*

| room | gamma | breakpoint | low | high | metric | mean | seed_sd | n |
|---|---|---|---|---|---|---|---|---|
| 0 | 1 | 9/7 | 81/70 | 99/70 | success | 0 | 0.000 | 10 |
| 0 | 1 | 9/7 | 81/70 | 99/70 | successful_length | 0.900 | 1.912 | 10 |
| 0 | 1 | 9/7 | 81/70 | 99/70 | additional_full | 0 | 0.000 | 10 |
| 0 | 1 | 9/7 | 81/70 | 99/70 | additional_partial | 0 | 0.000 | 10 |
| 0 | 1 | 9/7 | 81/70 | 99/70 | reward_optimal | 0 | 0.000 | 10 |
| 0 | 1 | 9/7 | 81/70 | 99/70 | task_regret | 0.017 | 0.035 | 10 |
| 0 | 1 | 9/7 | 81/70 | 99/70 | shaped_gap | 0.029 | 0.035 | 10 |
| 1 | 1 | 9/49 | 81/490 | 99/490 | success | 0 | 0.000 | 10 |
| 1 | 1 | 9/49 | 81/490 | 99/490 | successful_length | 0.100 | 0.876 | 10 |
| 1 | 1 | 9/49 | 81/490 | 99/490 | additional_full | 0 | 0.000 | 10 |
| 1 | 1 | 9/49 | 81/490 | 99/490 | additional_partial | 0 | 0.000 | 10 |
| 1 | 1 | 9/49 | 81/490 | 99/490 | reward_optimal | -0.800 | 0.422 | 10 |
| 1 | 1 | 9/49 | 81/490 | 99/490 | task_regret | 0.002 | 0.016 | 10 |
| 1 | 1 | 9/49 | 81/490 | 99/490 | shaped_gap | 0.007 | 0.016 | 10 |
| 1 | 19/20 | 703207/1061340 | 2109621/3537800 | 7735277/10613400 | success | 0 | 0.000 | 10 |
| 1 | 19/20 | 703207/1061340 | 2109621/3537800 | 7735277/10613400 | successful_length | -0.100 | 0.316 | 10 |
| 1 | 19/20 | 703207/1061340 | 2109621/3537800 | 7735277/10613400 | additional_full | 0 | 0.000 | 10 |
| 1 | 19/20 | 703207/1061340 | 2109621/3537800 | 7735277/10613400 | additional_partial | 0 | 0.000 | 10 |
| 1 | 19/20 | 703207/1061340 | 2109621/3537800 | 7735277/10613400 | reward_optimal | -0.900 | 0.316 | 10 |
| 1 | 19/20 | 703207/1061340 | 2109621/3537800 | 7735277/10613400 | task_regret | -0.002 | 0.006 | 10 |
| 1 | 19/20 | 703207/1061340 | 2109621/3537800 | 7735277/10613400 | shaped_gap | 0.009 | 0.020 | 10 |
| 2 | 1 | 18/49 | 81/245 | 99/245 | success | 0 | 0.000 | 10 |
| 2 | 1 | 18/49 | 81/245 | 99/245 | successful_length | -0.700 | 3.020 | 10 |
| 2 | 1 | 18/49 | 81/245 | 99/245 | additional_full | 0 | 0.000 | 10 |
| 2 | 1 | 18/49 | 81/245 | 99/245 | additional_partial | 0 | 0.000 | 10 |
| 2 | 1 | 18/49 | 81/245 | 99/245 | reward_optimal | 0 | 0.000 | 10 |
| 2 | 1 | 18/49 | 81/245 | 99/245 | task_regret | -0.013 | 0.055 | 10 |
| 2 | 1 | 18/49 | 81/245 | 99/245 | shaped_gap | -0.014 | 0.044 | 10 |
| 2 | 19/20 | 57324167949/47777394140 | 515917511541/477773941400 | 630565847439/477773941400 | success | 0 | 0.000 | 10 |
| 2 | 19/20 | 57324167949/47777394140 | 515917511541/477773941400 | 630565847439/477773941400 | successful_length | 0.400 | 2.459 | 10 |
| 2 | 19/20 | 57324167949/47777394140 | 515917511541/477773941400 | 630565847439/477773941400 | additional_full | 0 | 0.000 | 10 |
| 2 | 19/20 | 57324167949/47777394140 | 515917511541/477773941400 | 630565847439/477773941400 | additional_partial | 0 | 0.000 | 10 |
| 2 | 19/20 | 57324167949/47777394140 | 515917511541/477773941400 | 630565847439/477773941400 | reward_optimal | 0 | 0.000 | 10 |
| 2 | 19/20 | 57324167949/47777394140 | 515917511541/477773941400 | 630565847439/477773941400 | task_regret | 0.007 | 0.045 | 10 |
| 2 | 19/20 | 57324167949/47777394140 | 515917511541/477773941400 | 630565847439/477773941400 | shaped_gap | 0.015 | 0.073 | 10 |
| 2 | 19/20 | 21996813/16486820 | 197971317/164868200 | 241964943/164868200 | success | 0 | 0.000 | 10 |
| 2 | 19/20 | 21996813/16486820 | 197971317/164868200 | 241964943/164868200 | successful_length | 0 | 1.155 | 10 |
| 2 | 19/20 | 21996813/16486820 | 197971317/164868200 | 241964943/164868200 | additional_full | 0 | 0.000 | 10 |
| 2 | 19/20 | 21996813/16486820 | 197971317/164868200 | 241964943/164868200 | additional_partial | 0 | 0.000 | 10 |
| 2 | 19/20 | 21996813/16486820 | 197971317/164868200 | 241964943/164868200 | reward_optimal | 0 | 0.000 | 10 |
| 2 | 19/20 | 21996813/16486820 | 197971317/164868200 | 241964943/164868200 | task_regret | 0.000 | 0.021 | 10 |
| 2 | 19/20 | 21996813/16486820 | 197971317/164868200 | 241964943/164868200 | shaped_gap | 0.022 | 0.038 | 10 |
| 9 | 1 | 9/49 | 81/490 | 99/490 | success | 0 | 0.000 | 10 |
| 9 | 1 | 9/49 | 81/490 | 99/490 | successful_length | -0.300 | 1.059 | 10 |
| 9 | 1 | 9/49 | 81/490 | 99/490 | additional_full | 0 | 0.000 | 10 |
| 9 | 1 | 9/49 | 81/490 | 99/490 | additional_partial | 0 | 0.000 | 10 |
| 9 | 1 | 9/49 | 81/490 | 99/490 | reward_optimal | -0.600 | 0.516 | 10 |
| 9 | 1 | 9/49 | 81/490 | 99/490 | task_regret | -0.006 | 0.019 | 10 |
| 9 | 1 | 9/49 | 81/490 | 99/490 | shaped_gap | 0.000 | 0.019 | 10 |
| 9 | 1 | 12/49 | 54/245 | 66/245 | success | 0 | 0.000 | 10 |
| 9 | 1 | 12/49 | 54/245 | 66/245 | successful_length | -0.100 | 0.568 | 10 |
| 9 | 1 | 12/49 | 54/245 | 66/245 | additional_full | -0.100 | 0.316 | 10 |
| 9 | 1 | 12/49 | 54/245 | 66/245 | additional_partial | 0 | 0.000 | 10 |
| 9 | 1 | 12/49 | 54/245 | 66/245 | reward_optimal | -0.100 | 0.316 | 10 |
| 9 | 1 | 12/49 | 54/245 | 66/245 | task_regret | -0.002 | 0.010 | 10 |
| 9 | 1 | 12/49 | 54/245 | 66/245 | shaped_gap | 0.027 | 0.017 | 10 |
| 9 | 19/20 | 13360933/18989460 | 13360933/21099400 | 146970263/189894600 | success | 0 | 0.000 | 10 |
| 9 | 19/20 | 13360933/18989460 | 13360933/21099400 | 146970263/189894600 | successful_length | -0.300 | 0.675 | 10 |
| 9 | 19/20 | 13360933/18989460 | 13360933/21099400 | 146970263/189894600 | additional_full | 0 | 0.000 | 10 |
| 9 | 19/20 | 13360933/18989460 | 13360933/21099400 | 146970263/189894600 | additional_partial | 0 | 0.000 | 10 |
| 9 | 19/20 | 13360933/18989460 | 13360933/21099400 | 146970263/189894600 | reward_optimal | -0.800 | 0.422 | 10 |
| 9 | 19/20 | 13360933/18989460 | 13360933/21099400 | 146970263/189894600 | task_regret | -0.006 | 0.012 | 10 |
| 9 | 19/20 | 13360933/18989460 | 13360933/21099400 | 146970263/189894600 | shaped_gap | -0.003 | 0.042 | 10 |
| 9 | 19/20 | 5788163/6721820 | 52093467/67218200 | 63669793/67218200 | success | 0 | 0.000 | 10 |
| 9 | 19/20 | 5788163/6721820 | 52093467/67218200 | 63669793/67218200 | successful_length | 0 | 0.471 | 10 |
| 9 | 19/20 | 5788163/6721820 | 52093467/67218200 | 63669793/67218200 | additional_full | 0 | 0.000 | 10 |
| 9 | 19/20 | 5788163/6721820 | 52093467/67218200 | 63669793/67218200 | additional_partial | 0 | 0.000 | 10 |
| 9 | 19/20 | 5788163/6721820 | 52093467/67218200 | 63669793/67218200 | reward_optimal | 0 | 0.000 | 10 |
| 9 | 19/20 | 5788163/6721820 | 52093467/67218200 | 63669793/67218200 | task_regret | 0.000 | 0.009 | 10 |
| 9 | 19/20 | 5788163/6721820 | 52093467/67218200 | 63669793/67218200 | shaped_gap | 0.054 | 0.031 | 10 |

</details>

<details><summary>Exact optimum of every room, discount and reward</summary>

*Source: `origin/sandra:artifacts/exact_optima/conditions.csv`*

| seed | gamma | condition | exact | value | optimal_lengths | optimal_initial_actions | success_outcomes | relation_to_sparse | witness_sparse | witness_shaping | witness_discounted_sparse | witness_discounted_shaping | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1 | sparse | True | 61/70 | [7] | ['MOVE_FORWARD'] | [True] | equal | 61/70 | 0 | 61/70 | 0 | 0.001 |
| 0 | 1 | distance | True | 48/35 | [7] | ['MOVE_FORWARD'] | [True] | equal | 61/70 | 1/2 | 61/70 | 1/2 | 0.000 |
| 0 | 1 | distance_strong | True | 201/70 | [7] | ['MOVE_FORWARD'] | [True] | equal | 61/70 | 2 | 61/70 | 2 | 0.000 |
| 0 | 1 | semantic | True | 41/35 | [7] | ['MOVE_FORWARD'] | [True] | equal | 61/70 | 3/10 | 61/70 | 3/10 | 0.011 |
| 0 | 1 | semantic_strong | True | 82/35 | [14] | ['TURN_RIGHT', 'MOVE_FORWARD'] | [True] | disjoint | 26/35 | 8/5 | 26/35 | 8/5 | 0.043 |
| 0 | 19/20 | sparse | True | 2869798741/4480000000 | [7] | ['MOVE_FORWARD'] | [True] | equal | 61/70 | 0 | 2869798741/4480000000 | 0 | 0.000 |
| 0 | 19/20 | distance | True | 4847779291/4480000000 | [7] | ['MOVE_FORWARD'] | [True] | equal | 61/70 | 1/2 | 2869798741/4480000000 | 5651373/12800000 | 0.000 |
| 0 | 19/20 | distance_strong | True | 10781720941/4480000000 | [7] | ['MOVE_FORWARD'] | [True] | equal | 61/70 | 2 | 2869798741/4480000000 | 5651373/3200000 | 0.000 |
| 0 | 19/20 | semantic | True | 3909760321/4480000000 | [7] | ['MOVE_FORWARD'] | [True] | equal | 61/70 | 3/10 | 2869798741/4480000000 | 7428297/32000000 | 0.001 |
| 0 | 19/20 | semantic_strong | True | 7029645061/4480000000 | [7] | ['MOVE_FORWARD'] | [True] | equal | 61/70 | 6/5 | 2869798741/4480000000 | 7428297/8000000 | 0.004 |
| 1 | 1 | sparse | True | 227/245 | [4] | ['TURN_RIGHT'] | [True] | equal | 227/245 | 0 | 227/245 | 0 | 0.000 |
| 1 | 1 | distance | True | 699/490 | [4] | ['TURN_RIGHT'] | [True] | equal | 227/245 | 1/2 | 227/245 | 1/2 | 0.000 |
| 1 | 1 | distance_strong | True | 717/245 | [4] | ['TURN_RIGHT'] | [True] | equal | 227/245 | 2 | 227/245 | 2 | 0.000 |
| 1 | 1 | semantic | True | 103/70 | [7] | ['TURN_RIGHT'] | [True] | disjoint | 61/70 | 3/5 | 61/70 | 3/5 | 0.003 |
| 1 | 1 | semantic_strong | True | 229/70 | [7] | ['TURN_RIGHT'] | [True] | disjoint | 61/70 | 12/5 | 61/70 | 12/5 | 0.002 |
| 1 | 19/20 | sparse | True | 1556993/1960000 | [4] | ['TURN_RIGHT'] | [True] | equal | 227/245 | 0 | 1556993/1960000 | 0 | 0.000 |
| 1 | 19/20 | distance | True | 7466429/5880000 | [4] | ['TURN_RIGHT'] | [True] | equal | 227/245 | 1/2 | 1556993/1960000 | 1141/2400 | 0.000 |
| 1 | 19/20 | distance_strong | True | 15852779/5880000 | [4] | ['TURN_RIGHT'] | [True] | equal | 227/245 | 2 | 1556993/1960000 | 1141/600 | 0.000 |
| 1 | 19/20 | semantic | True | 5122720321/4480000000 | [7] | ['TURN_RIGHT'] | [True] | disjoint | 61/70 | 3/5 | 2869798741/4480000000 | 16092297/32000000 | 0.001 |
| 1 | 19/20 | semantic_strong | True | 11881485061/4480000000 | [7] | ['TURN_RIGHT'] | [True] | disjoint | 61/70 | 12/5 | 2869798741/4480000000 | 16092297/8000000 | 0.000 |
| 2 | 1 | sparse | True | 61/70 | [7] | ['MOVE_FORWARD'] | [True] | equal | 61/70 | 0 | 61/70 | 0 | 0.001 |
| 2 | 1 | distance | True | 48/35 | [7] | ['MOVE_FORWARD'] | [True] | equal | 61/70 | 1/2 | 61/70 | 1/2 | 0.001 |
| 2 | 1 | distance_strong | True | 201/70 | [7] | ['MOVE_FORWARD'] | [True] | equal | 61/70 | 2 | 61/70 | 2 | 0.001 |
| 2 | 1 | semantic | True | 318/245 | [11] | ['MOVE_FORWARD'] | [True] | disjoint | 391/490 | 1/2 | 391/490 | 1/2 | 0.027 |
| 2 | 1 | semantic_strong | True | 1371/490 | [11] | ['MOVE_FORWARD'] | [True] | disjoint | 391/490 | 2 | 391/490 | 2 | 0.009 |
| 2 | 19/20 | sparse | True | 2869798741/4480000000 | [7] | ['MOVE_FORWARD'] | [True] | equal | 61/70 | 0 | 2869798741/4480000000 | 0 | 0.001 |
| 2 | 19/20 | distance | True | 4847779291/4480000000 | [7] | ['MOVE_FORWARD'] | [True] | equal | 61/70 | 1/2 | 2869798741/4480000000 | 5651373/12800000 | 0.000 |
| 2 | 19/20 | distance_strong | True | 10781720941/4480000000 | [7] | ['MOVE_FORWARD'] | [True] | equal | 61/70 | 2 | 2869798741/4480000000 | 5651373/3200000 | 0.000 |
| 2 | 19/20 | semantic | True | 3909760321/4480000000 | [7] | ['MOVE_FORWARD'] | [True] | equal | 61/70 | 3/10 | 2869798741/4480000000 | 7428297/32000000 | 0.004 |
| 2 | 19/20 | semantic_strong | True | 9651751525481231/5017600000000000 | [11] | ['MOVE_FORWARD'] | [True] | disjoint | 391/490 | 2 | 2397246906800191/5017600000000000 | 1850638933337/1280000000000 | 0.010 |
| 3 | 1 | sparse | True | 61/70 | [7] | ['TURN_LEFT', 'TURN_RIGHT'] | [True] | equal | 61/70 | 0 | 61/70 | 0 | 0.001 |
| 3 | 1 | distance | True | 48/35 | [7] | ['TURN_LEFT', 'TURN_RIGHT'] | [True] | equal | 61/70 | 1/2 | 61/70 | 1/2 | 0.001 |
| 3 | 1 | distance_strong | True | 201/70 | [7] | ['TURN_LEFT', 'TURN_RIGHT'] | [True] | equal | 61/70 | 2 | 61/70 | 2 | 0.000 |
| 3 | 1 | semantic | True | 667/490 | [13] | ['TURN_LEFT', 'TURN_RIGHT'] | [True] | disjoint | 373/490 | 3/5 | 373/490 | 3/5 | 0.038 |
| 3 | 1 | semantic_strong | True | 1549/490 | [13] | ['TURN_LEFT', 'TURN_RIGHT'] | [True] | disjoint | 373/490 | 12/5 | 373/490 | 12/5 | 0.021 |
| 3 | 19/20 | sparse | True | 2869798741/4480000000 | [7] | ['TURN_LEFT', 'TURN_RIGHT'] | [True] | equal | 61/70 | 0 | 2869798741/4480000000 | 0 | 0.001 |
| 3 | 19/20 | distance | True | 4847779291/4480000000 | [7] | ['TURN_LEFT', 'TURN_RIGHT'] | [True] | equal | 61/70 | 1/2 | 2869798741/4480000000 | 5651373/12800000 | 0.000 |
| 3 | 19/20 | distance_strong | True | 10781720941/4480000000 | [7] | ['TURN_LEFT', 'TURN_RIGHT'] | [True] | equal | 61/70 | 2 | 2869798741/4480000000 | 5651373/3200000 | 0.000 |
| 3 | 19/20 | semantic | True | 3909760321/4480000000 | [7] | ['TURN_LEFT', 'TURN_RIGHT'] | [True] | equal | 61/70 | 3/10 | 2869798741/4480000000 | 7428297/32000000 | 0.007 |
| 3 | 19/20 | semantic_strong | True | 4059103060814733493/2007040000000000000 | [13] | ['TURN_LEFT', 'TURN_RIGHT'] | [True] | disjoint | 373/490 | 12/5 | 825566464811678053/2007040000000000000 | 824881784694657/512000000000000 | 0.007 |
| 4 | 1 | sparse | True | 89/98 | [5] | ['MOVE_FORWARD'] | [True] | equal | 89/98 | 0 | 89/98 | 0 | 0.000 |
| 4 | 1 | distance | True | 69/49 | [5] | ['MOVE_FORWARD'] | [True] | equal | 89/98 | 1/2 | 89/98 | 1/2 | 0.000 |
| 4 | 1 | distance_strong | True | 285/98 | [5] | ['MOVE_FORWARD'] | [True] | equal | 89/98 | 2 | 89/98 | 2 | 0.000 |
| 4 | 1 | semantic | True | 296/245 | [5] | ['MOVE_FORWARD'] | [True] | equal | 89/98 | 3/10 | 89/98 | 3/10 | 0.000 |
| 4 | 1 | semantic_strong | True | 1033/490 | [5] | ['MOVE_FORWARD'] | [True] | equal | 89/98 | 6/5 | 89/98 | 6/5 | 0.000 |
| 4 | 19/20 | sparse | True | 11598569/15680000 | [5] | ['MOVE_FORWARD'] | [True] | equal | 89/98 | 0 | 11598569/15680000 | 0 | 0.000 |
| 4 | 19/20 | distance | True | 4717481/3920000 | [5] | ['MOVE_FORWARD'] | [True] | equal | 89/98 | 1/2 | 11598569/15680000 | 29679/64000 | 0.000 |
| 4 | 19/20 | distance_strong | True | 40683989/15680000 | [5] | ['MOVE_FORWARD'] | [True] | equal | 89/98 | 2 | 11598569/15680000 | 29679/16000 | 0.000 |
| 4 | 19/20 | semantic | True | 15631661/15680000 | [5] | ['MOVE_FORWARD'] | [True] | equal | 89/98 | 3/10 | 11598569/15680000 | 20577/80000 | 0.000 |
| 4 | 19/20 | semantic_strong | True | 27730937/15680000 | [5] | ['MOVE_FORWARD'] | [True] | equal | 89/98 | 6/5 | 11598569/15680000 | 20577/20000 | 0.000 |
| 5 | 1 | sparse | True | 236/245 | [2] | ['TURN_RIGHT'] | [True] | equal | 236/245 | 0 | 236/245 | 0 | 0.000 |
| 5 | 1 | distance | True | 717/490 | [2] | ['TURN_RIGHT'] | [True] | equal | 236/245 | 1/2 | 236/245 | 1/2 | 0.000 |
| 5 | 1 | distance_strong | True | 726/245 | [2] | ['TURN_RIGHT'] | [True] | equal | 236/245 | 2 | 236/245 | 2 | 0.000 |
| 5 | 1 | semantic | True | 739/490 | [5] | ['TURN_RIGHT'] | [True] | disjoint | 89/98 | 3/5 | 89/98 | 3/5 | 0.002 |
| 5 | 1 | semantic_strong | True | 1621/490 | [5] | ['TURN_RIGHT'] | [True] | disjoint | 89/98 | 12/5 | 89/98 | 12/5 | 0.001 |
| 5 | 19/20 | sparse | True | 1121/1225 | [2] | ['TURN_RIGHT'] | [True] | equal | 236/245 | 0 | 1121/1225 | 0 | 0.000 |
| 5 | 19/20 | distance | True | 3467/2450 | [2] | ['TURN_RIGHT'] | [True] | equal | 236/245 | 1/2 | 1121/1225 | 1/2 | 0.000 |
| 5 | 19/20 | distance_strong | True | 3571/1225 | [2] | ['TURN_RIGHT'] | [True] | equal | 236/245 | 2 | 1121/1225 | 2 | 0.000 |
| 5 | 19/20 | semantic | True | 20335661/15680000 | [5] | ['TURN_RIGHT'] | [True] | disjoint | 89/98 | 3/5 | 11598569/15680000 | 44577/80000 | 0.000 |
| 5 | 19/20 | semantic_strong | True | 46546937/15680000 | [5] | ['TURN_RIGHT'] | [True] | disjoint | 89/98 | 12/5 | 11598569/15680000 | 44577/20000 | 0.000 |
| 6 | 1 | sparse | True | 227/245 | [4] | ['TURN_RIGHT'] | [True] | equal | 227/245 | 0 | 227/245 | 0 | 0.000 |
| 6 | 1 | distance | True | 699/490 | [4] | ['TURN_RIGHT'] | [True] | equal | 227/245 | 1/2 | 227/245 | 1/2 | 0.000 |
| 6 | 1 | distance_strong | True | 717/245 | [4] | ['TURN_RIGHT'] | [True] | equal | 227/245 | 2 | 227/245 | 2 | 0.000 |
| 6 | 1 | semantic | True | 347/245 | [10] | ['TURN_RIGHT'] | [True] | disjoint | 40/49 | 3/5 | 40/49 | 3/5 | 0.015 |
| 6 | 1 | semantic_strong | True | 788/245 | [10] | ['TURN_RIGHT'] | [True] | disjoint | 40/49 | 12/5 | 40/49 | 12/5 | 0.010 |
| 6 | 19/20 | sparse | True | 1556993/1960000 | [4] | ['TURN_RIGHT'] | [True] | equal | 227/245 | 0 | 1556993/1960000 | 0 | 0.000 |
| 6 | 19/20 | distance | True | 7466429/5880000 | [4] | ['TURN_RIGHT'] | [True] | equal | 227/245 | 1/2 | 1556993/1960000 | 1141/2400 | 0.000 |
| 6 | 19/20 | distance_strong | True | 15852779/5880000 | [4] | ['TURN_RIGHT'] | [True] | equal | 227/245 | 2 | 1556993/1960000 | 1141/600 | 0.000 |
| 6 | 19/20 | semantic | True | 2087663/1960000 | [4] | ['TURN_RIGHT'] | [True] | equal | 227/245 | 3/10 | 1556993/1960000 | 1083/4000 | 0.001 |
| 6 | 19/20 | semantic_strong | True | 3753155127961/1568000000000 | [10] | ['TURN_RIGHT'] | [True] | disjoint | 40/49 | 12/5 | 322687697779/627200000000 | 120262689123/64000000000 | 0.002 |
| 7 | 1 | sparse | True | 409/490 | [9] | ['TURN_LEFT', 'MOVE_FORWARD'] | [True] | equal | 409/490 | 0 | 409/490 | 0 | 0.003 |
| 7 | 1 | distance | True | 327/245 | [9] | ['TURN_LEFT', 'MOVE_FORWARD'] | [True] | equal | 409/490 | 1/2 | 409/490 | 1/2 | 0.002 |
| 7 | 1 | distance_strong | True | 1389/490 | [9] | ['TURN_LEFT', 'MOVE_FORWARD'] | [True] | equal | 409/490 | 2 | 409/490 | 2 | 0.002 |
| 7 | 1 | semantic | True | 64/49 | [16] | ['TURN_LEFT', 'MOVE_FORWARD'] | [True] | disjoint | 173/245 | 3/5 | 173/245 | 3/5 | 0.074 |
| 7 | 1 | semantic_strong | True | 761/245 | [16] | ['TURN_LEFT', 'MOVE_FORWARD'] | [True] | disjoint | 173/245 | 12/5 | 173/245 | 12/5 | 0.052 |
| 7 | 19/20 | sparse | True | 6946277283769/12544000000000 | [9] | ['TURN_LEFT', 'MOVE_FORWARD'] | [True] | equal | 409/490 | 0 | 6946277283769/12544000000000 | 0 | 0.008 |
| 7 | 19/20 | distance | True | 24447689842313/25088000000000 | [9] | ['TURN_LEFT', 'MOVE_FORWARD'] | [True] | equal | 409/490 | 1/2 | 6946277283769/12544000000000 | 8616436959/20480000000 | 0.002 |
| 7 | 19/20 | distance_strong | True | 28056547833319/12544000000000 | [9] | ['TURN_LEFT', 'MOVE_FORWARD'] | [True] | equal | 409/490 | 2 | 6946277283769/12544000000000 | 8616436959/5120000000 | 0.002 |
| 7 | 19/20 | semantic | True | 9574260196429/12544000000000 | [9] | ['TURN_LEFT', 'MOVE_FORWARD'] | [True] | equal | 409/490 | 3/10 | 6946277283769/12544000000000 | 2681615217/12800000000 | 0.012 |
| 7 | 19/20 | semantic_strong | True | 14052130544981298737207/8028160000000000000000 | [16] | ['TURN_LEFT', 'MOVE_FORWARD'] | [True] | disjoint | 173/245 | 12/5 | 2626334976168340105727/8028160000000000000000 | 5829487535108652363/4096000000000000000 | 0.019 |
| 8 | 1 | sparse | True | 227/245 | [4] | ['TURN_LEFT'] | [True] | equal | 227/245 | 0 | 227/245 | 0 | 0.000 |
| 8 | 1 | distance | True | 699/490 | [4] | ['TURN_LEFT'] | [True] | equal | 227/245 | 1/2 | 227/245 | 1/2 | 0.000 |
| 8 | 1 | distance_strong | True | 717/245 | [4] | ['TURN_LEFT'] | [True] | equal | 227/245 | 2 | 227/245 | 2 | 0.000 |
| 8 | 1 | semantic | True | 601/490 | [4] | ['TURN_LEFT'] | [True] | equal | 227/245 | 3/10 | 227/245 | 3/10 | 0.000 |
| 8 | 1 | semantic_strong | True | 521/245 | [4] | ['TURN_LEFT'] | [True] | equal | 227/245 | 6/5 | 227/245 | 6/5 | 0.000 |
| 8 | 19/20 | sparse | True | 1556993/1960000 | [4] | ['TURN_LEFT'] | [True] | equal | 227/245 | 0 | 1556993/1960000 | 0 | 0.000 |
| 8 | 19/20 | distance | True | 7466429/5880000 | [4] | ['TURN_LEFT'] | [True] | equal | 227/245 | 1/2 | 1556993/1960000 | 1141/2400 | 0.000 |
| 8 | 19/20 | distance_strong | True | 15852779/5880000 | [4] | ['TURN_LEFT'] | [True] | equal | 227/245 | 2 | 1556993/1960000 | 1141/600 | 0.000 |
| 8 | 19/20 | semantic | True | 2087663/1960000 | [4] | ['TURN_LEFT'] | [True] | equal | 227/245 | 3/10 | 1556993/1960000 | 1083/4000 | 0.000 |
| 8 | 19/20 | semantic_strong | True | 3679673/1960000 | [4] | ['TURN_LEFT'] | [True] | equal | 227/245 | 6/5 | 1556993/1960000 | 1083/1000 | 0.000 |
| 9 | 1 | sparse | True | 227/245 | [4] | ['MOVE_FORWARD'] | [True] | equal | 227/245 | 0 | 227/245 | 0 | 0.000 |
| 9 | 1 | distance | True | 699/490 | [4] | ['MOVE_FORWARD'] | [True] | equal | 227/245 | 1/2 | 227/245 | 1/2 | 0.000 |
| 9 | 1 | distance_strong | True | 717/245 | [4] | ['MOVE_FORWARD'] | [True] | equal | 227/245 | 2 | 227/245 | 2 | 0.000 |
| 9 | 1 | semantic | True | 416/245 | [11] | ['TURN_RIGHT'] | [True] | disjoint | 391/490 | 9/10 | 391/490 | 9/10 | 0.037 |
| 9 | 1 | semantic_strong | True | 431/98 | [11] | ['TURN_RIGHT'] | [True] | disjoint | 391/490 | 18/5 | 391/490 | 18/5 | 0.012 |
| 9 | 19/20 | sparse | True | 1556993/1960000 | [4] | ['MOVE_FORWARD'] | [True] | equal | 227/245 | 0 | 1556993/1960000 | 0 | 0.000 |
| 9 | 19/20 | distance | True | 7466429/5880000 | [4] | ['MOVE_FORWARD'] | [True] | equal | 227/245 | 1/2 | 1556993/1960000 | 1141/2400 | 0.000 |
| 9 | 19/20 | distance_strong | True | 15852779/5880000 | [4] | ['MOVE_FORWARD'] | [True] | equal | 227/245 | 2 | 1556993/1960000 | 1141/600 | 0.000 |
| 9 | 19/20 | semantic | True | 5801295147870451/5017600000000000 | [11] | ['TURN_RIGHT'] | [True] | disjoint | 391/490 | 9/10 | 2397246906800191/5017600000000000 | 3473518613337/5120000000000 | 0.007 |
| 9 | 19/20 | semantic_strong | True | 16013439871081231/5017600000000000 | [11] | ['TURN_RIGHT'] | [True] | disjoint | 391/490 | 18/5 | 2397246906800191/5017600000000000 | 3473518613337/1280000000000 | 0.001 |

</details>


<a id="d20"></a>

## D20. Every job submitted through the launcher on styx

*Source: `experiments/runs.tsv`*

`uncommitted` = files with uncommitted changes when the job was submitted. Each results directory has its own `git.txt`. The first probing jobs (Nov 19–23) used an older launcher that did not write to this list.

<details><summary>120 entries</summary>

| submitted (UTC) | job | experiment | run | commit | uncommitted |
|---|---|---|---|---|---|
| 2026-11-18T17:35:09Z | 33502 | pickupdist_7b_baseline | act_greedy | fee6ef5 | 17 |
| 2026-11-18T17:35:09Z | 33502 | pickupdist_7b_baseline | groups_k8 | fee6ef5 | 17 |
| 2026-11-18T17:35:10Z | 33504 | grpo | pickupdist_7b_pilot | fee6ef5 | 25 |
| 2026-11-18T18:06:43Z | 33510 | pickupdist_7b_text_baseline | act_greedy | 9b14d58 | 10 |
| 2026-11-18T18:06:43Z | 33510 | pickupdist_7b_text_baseline | groups_k8 | 9b14d58 | 10 |
| 2026-11-18T18:06:44Z | 33512 | grpo | pickupdist_7b_pilot_text | 9b14d58 | 13 |
| 2026-11-18T18:53:47Z | 33514 | grpo | pickupdist_7b_distance | 279b417 | 2 |
| 2026-11-18T18:53:47Z | 33516 | grpo | pickupdist_7b_semantic | 279b417 | 2 |
| 2026-11-19T16:46:16Z | 33542 | grpo | pickupdist_7b_distance_seed1 | 147f286 | 0 |
| 2026-11-19T16:46:16Z | 33544 | grpo | pickupdist_7b_semantic_seed1 | 147f286 | 0 |
| 2026-11-19T19:44:32Z | 33557 | grpo | pickupdist_7b_distance_seed2 | e91e363 | 7 |
| 2026-11-19T19:44:32Z | 33559 | grpo | pickupdist_7b_semantic_seed2 | e91e363 | 7 |
| 2026-11-19T19:44:32Z | 33563 | grpo | pickupdist_7b_distance_seed3 | e91e363 | 7 |
| 2026-11-19T19:44:33Z | 33565 | grpo | pickupdist_7b_semantic_seed3 | e91e363 | 7 |
| 2026-11-19T19:44:33Z | 33569 | grpo | pickupdist_7b_distance_seed4 | e91e363 | 7 |
| 2026-11-19T19:44:33Z | 33571 | grpo | pickupdist_7b_semantic_seed4 | e91e363 | 7 |
| 2026-11-20T00:00:29Z | 33589 | grpo | pickupdist_7b_distance_strong_seed0 | e91e363 | 13 |
| 2026-11-20T00:00:29Z | 33591 | grpo | pickupdist_7b_semantic_strong_seed0 | e91e363 | 13 |
| 2026-11-20T00:00:30Z | 33595 | grpo | pickupdist_7b_distance_strong_seed1 | e91e363 | 13 |
| 2026-11-20T00:00:30Z | 33597 | grpo | pickupdist_7b_semantic_strong_seed1 | e91e363 | 13 |
| 2026-11-20T00:00:30Z | 33601 | grpo | pickupdist_7b_distance_strong_seed2 | e91e363 | 13 |
| 2026-11-20T00:00:30Z | 33603 | grpo | pickupdist_7b_semantic_strong_seed2 | e91e363 | 13 |
| 2026-11-23T18:26:02Z | 33967 | grpo | pickupdist_7b_pilot_smokewarm | e91e363 | 34 |
| 2026-11-23T18:26:02Z | 33969 | grpo | pickupdist_7b_pilot_smokebranch | e91e363 | 34 |
| 2026-11-23T18:30:19Z | 33971 | grpo | pickupdist_7b_warm_f0 | e91e363 | 34 |
| 2026-11-23T18:30:20Z | 33973 | grpo | pickupdist_7b_branch_f0_distance_r0 | e91e363 | 34 |
| 2026-11-23T18:30:20Z | 33975 | grpo | pickupdist_7b_branch_f0_distance_r1 | e91e363 | 34 |
| 2026-11-23T18:30:20Z | 33977 | grpo | pickupdist_7b_branch_f0_semantic_r0 | e91e363 | 34 |
| 2026-11-23T18:30:20Z | 33979 | grpo | pickupdist_7b_branch_f0_semantic_r1 | e91e363 | 34 |
| 2026-11-23T18:30:21Z | 33981 | grpo | pickupdist_7b_branch_f0_sparse_r0 | e91e363 | 34 |
| 2026-11-23T18:30:21Z | 33983 | grpo | pickupdist_7b_branch_f0_sparse_r1 | e91e363 | 34 |
| 2026-11-23T18:30:21Z | 33985 | grpo | pickupdist_7b_warm_f1 | e91e363 | 34 |
| 2026-11-23T18:30:21Z | 33987 | grpo | pickupdist_7b_branch_f1_distance_r0 | e91e363 | 34 |
| 2026-11-23T18:30:22Z | 33989 | grpo | pickupdist_7b_branch_f1_distance_r1 | e91e363 | 34 |
| 2026-11-23T18:30:22Z | 33991 | grpo | pickupdist_7b_branch_f1_semantic_r0 | e91e363 | 34 |
| 2026-11-23T18:30:22Z | 33993 | grpo | pickupdist_7b_branch_f1_semantic_r1 | e91e363 | 34 |
| 2026-11-23T18:30:22Z | 33995 | grpo | pickupdist_7b_branch_f1_sparse_r0 | e91e363 | 34 |
| 2026-11-23T18:30:23Z | 33997 | grpo | pickupdist_7b_branch_f1_sparse_r1 | e91e363 | 34 |
| 2026-11-23T18:30:23Z | 33999 | grpo | pickupdist_7b_distance_seed2_rep | e91e363 | 34 |
| 2026-11-23T18:30:23Z | 34001 | grpo | pickupdist_7b_semantic_seed2_rep | e91e363 | 34 |
| 2026-11-24T19:29:16Z | 34042 | pickupdist_7b_partial_baseline | act_greedy | 9736269 | 3 |
| 2026-11-24T19:29:16Z | 34042 | pickupdist_7b_partial_baseline | groups_k8 | 9736269 | 3 |
| 2026-11-24T19:29:16Z | 34044 | pickupdist_7b_partial_pilot | partial_distance_pilot | 9736269 | 3 |
| 2026-11-27T19:02:18Z | 34059 | representation_analysis_shriaan_smoke | smoke | 9736269 | 7 |
| 2026-11-27T19:07:47Z | 34061 | representation_analysis_shriaan | behavior_eval | 9736269 | 8 |
| 2026-11-27T19:07:47Z | 34063 | representation_analysis_shriaan | extract_all | 9736269 | 8 |
| 2026-11-27T20:02:03Z | 34065 | representation_analysis_shriaan | analysis_behavior | 9736269 | 8 |
| 2026-11-27T23:17:21Z | 34067 | representation_analysis_shriaan | patching_run | 9736269 | 8 |
| 2026-11-27T23:17:21Z | 34069 | representation_analysis_shriaan | analysis_similarity | 9736269 | 8 |
| 2026-11-27T23:17:21Z | 34071 | representation_analysis_shriaan | analysis_probes | 9736269 | 8 |
| 2026-11-27T23:17:21Z | 34073 | representation_analysis_shriaan | analysis_classifier | 9736269 | 8 |
| 2026-11-27T23:17:21Z | 34075 | representation_analysis_shriaan | analysis_sensitivity | 9736269 | 8 |
| 2026-11-27T23:17:21Z | 34077 | representation_analysis_shriaan | analysis_sae | 9736269 | 8 |
| 2026-11-28T15:59:56Z | 34089 | representation_analysis_shriaan_retry | analysis_probes_retry1 | 9736269 | 9 |
| 2026-11-28T15:59:57Z | 34091 | representation_analysis_shriaan | analysis_patching | 9736269 | 9 |
| 2026-11-28T16:01:12Z | 34093 | representation_analysis_shriaan_retry2 | patching_run_retry1 | 9736269 | 10 |
| 2026-11-28T16:11:44Z | 34095 | representation_analysis_shriaan_retry3 | analysis_probes_retry2 | 9736269 | 11 |
| 2026-11-28T16:32:17Z | 34097 | representation_analysis_shriaan_retry5 | patching_run_retry2 | 9736269 | 13 |
| 2026-11-28T16:34:11Z | 34099 | representation_analysis_shriaan | analysis_wording | 9736269 | 13 |
| 2026-11-30T02:53:15Z | 34117 | representation_analysis_shriaan_retry4 | analysis_patching_retry1 | 9736269 | 13 |
| 2026-11-30T03:03:26Z | 34119 | representation_analysis_shriaan_report | report_final | 9736269 | 14 |
| 2026-11-30T03:29:44Z | 34121 | representation_analysis_shriaan_sae_auxk | analysis_sae_auxk | 5357970 | 6 |
| 2026-11-30T17:15:20Z | 34123 | pickupdist_7b_partial_h4_baseline | act_greedy | c630cca | 4 |
| 2026-11-30T17:15:20Z | 34123 | pickupdist_7b_partial_h4_baseline | groups_k8 | c630cca | 4 |
| 2026-11-30T17:19:55Z | 34125 | pickupdist_7b_partial | partial_distance_s0 | c630cca | 4 |
| 2026-11-30T17:19:55Z | 34127 | pickupdist_7b_partial | partial_distance_s1 | c630cca | 4 |
| 2026-11-30T17:19:56Z | 34129 | pickupdist_7b_partial | partial_distance_s2 | c630cca | 4 |
| 2026-12-01T18:56:40Z | 34190 | pickupdist_7b_partial_semantic | partial_semantic_s0 | c630cca | 5 |
| 2026-12-01T18:56:41Z | 34192 | pickupdist_7b_partial_semantic | partial_semantic_s1 | c630cca | 5 |
| 2026-12-01T18:56:41Z | 34194 | pickupdist_7b_partial_semantic | partial_semantic_s2 | c630cca | 5 |
| 2026-12-02T05:16:54Z | 34246 | representation_analysis_partial | behavior_eval | c630cca | 11 |
| 2026-12-02T05:16:55Z | 34248 | representation_analysis_partial | extract_all | c630cca | 11 |
| 2026-12-02T06:52:56Z | 34251 | representation_analysis_partial | patching_run | c630cca | 11 |
| 2026-12-02T06:52:56Z | 34253 | representation_analysis_partial | analysis_similarity | c630cca | 11 |
| 2026-12-02T06:52:56Z | 34255 | representation_analysis_partial | analysis_classifier | c630cca | 11 |
| 2026-12-02T06:52:56Z | 34257 | representation_analysis_partial | analysis_probes | c630cca | 11 |
| 2026-12-02T06:52:56Z | 34259 | representation_analysis_partial | analysis_sensitivity | c630cca | 11 |
| 2026-12-02T06:52:57Z | 34261 | representation_analysis_partial | analysis_behavior | c630cca | 11 |
| 2026-12-02T10:00:58Z | 34263 | representation_analysis_partial | analysis_patching | c630cca | 11 |
| 2026-12-02T10:01:59Z | 34265 | representation_analysis_partial | report | c630cca | 11 |
| 2026-12-02T16:35:07Z | 34281 | pickupdist_7b_partial_seeds | partial_distance_s3 | c630cca | 12 |
| 2026-12-02T16:35:07Z | 34283 | pickupdist_7b_partial_seeds | partial_distance_s4 | c630cca | 12 |
| 2026-12-02T16:35:08Z | 34285 | pickupdist_7b_partial_seeds | partial_semantic_s3 | c630cca | 12 |
| 2026-12-02T16:35:08Z | 34287 | pickupdist_7b_partial_seeds | partial_semantic_s4 | c630cca | 12 |
| 2026-12-03T01:33:41Z | 34312 | representation_analysis_partial5 | behavior_eval | 3decbc6 | 0 |
| 2026-12-03T01:33:41Z | 34314 | representation_analysis_partial5 | extract_all | 3decbc6 | 0 |
| 2026-12-03T04:10:43Z | 34316 | representation_analysis_partial5 | patching_run | 3decbc6 | 0 |
| 2026-12-03T04:10:43Z | 34318 | representation_analysis_partial5 | analysis_similarity | 3decbc6 | 0 |
| 2026-12-03T04:10:43Z | 34320 | representation_analysis_partial5 | analysis_classifier | 3decbc6 | 0 |
| 2026-12-03T04:10:43Z | 34322 | representation_analysis_partial5 | analysis_probes | 3decbc6 | 0 |
| 2026-12-03T04:10:43Z | 34324 | representation_analysis_partial5 | analysis_sensitivity | 3decbc6 | 0 |
| 2026-12-03T04:10:44Z | 34326 | representation_analysis_partial5 | analysis_cknna | 3decbc6 | 0 |
| 2026-12-03T04:10:44Z | 34328 | representation_analysis_partial5 | analysis_behavior | 3decbc6 | 0 |
| 2026-12-03T07:18:46Z | 34330 | representation_analysis_partial5 | analysis_patching | 3decbc6 | 0 |
| 2026-12-03T07:19:46Z | 34332 | representation_analysis_partial5 | report | 3decbc6 | 0 |
| 2026-12-03T16:47:31Z | 34334 | representation_analysis_stitch | stitch_partial | 3decbc6 | 5 |
| 2026-12-03T16:47:31Z | 34336 | representation_analysis_stitch | stitch_full | 3decbc6 | 5 |
| 2026-12-03T19:08:16Z | 34339 | representation_analysis_stitch | stitch_partial | 6a935ab | 2 |
| 2026-12-03T19:08:16Z | 34341 | representation_analysis_stitch | stitch_full | 6a935ab | 2 |
| 2026-12-03T21:14:44Z | 34343 | representation_analysis_stitch | stitch_partial_analyze | 6a935ab | 2 |
| 2026-12-03T21:14:45Z | 34345 | representation_analysis_stitch | stitch_full_analyze | 6a935ab | 2 |
| 2026-12-03T21:44:29Z | 34347 | representation_timecourse | timecourse_partial | 6a935ab | 3 |
| 2026-12-03T21:44:30Z | 34349 | representation_timecourse | timecourse_full | 6a935ab | 3 |
| 2026-12-03T21:47:43Z | 34351 | representation_analysis_steer | steer_partial | 6a935ab | 8 |
| 2026-12-03T22:26:50Z | 34355 | representation_analysis_steer | steer_partial_analyze | 6a935ab | 9 |
| 2026-12-07T00:58:44Z | 34468 | hint_ablation | hints_full | 10a45e3 | 4 |
| 2026-12-07T16:51:28Z | 34477 | probe_geometry_7b | main | 554658d | 7 |
| 2026-12-07T16:51:28Z | 34479 | probe_geometry_7b | strong | 554658d | 7 |
| 2026-12-07T16:53:22Z | 34481 | probing_fine | initial | 554658d | 15 |
| 2026-12-07T16:53:22Z | 34483 | probing_fine | seed1 | 554658d | 15 |
| 2026-12-07T16:53:22Z | 34485 | probing_fine | seed2 | 554658d | 15 |
| 2026-12-07T16:53:22Z | 34487 | probing_fine | seed3 | 554658d | 15 |
| 2026-12-07T16:53:23Z | 34489 | probing_fine | seed4 | 554658d | 15 |
| 2026-12-07T16:53:49Z | 34491 | probe_geometry_7b_fine | partial | 554658d | 15 |
| 2026-12-07T18:00:20Z | 34493 | probe_geometry_7b_fine | main | 554658d | 15 |
| 2026-12-07T21:29:49Z | 34800 | cka_matrix_7b | full | 9ba2159 | 2 |
| 2026-12-07T21:41:56Z | 34834 | cka_matrix_7b | full | 9ba2159 | 4 |
| 2026-12-08T00:08:00Z | 34847 | gradient_alignment | gradients | d8aea97 | 7 |
| 2026-12-08T00:08:01Z | 34849 | hint_conflict | conflict | d8aea97 | 7 |
| 2026-12-08T04:53:18Z | 34880 | gradient_alignment | gradients | 50b72b7 | 1 |

</details>


<a id="d21"></a>

## D21. Training signal, conflict rooms, residual geometry, shared failures


### Both rewards scored on the same training games

*Source: `results/reward_signal_20261207/summary.md`*

> **Read this first:** cosine 1 = the two rewards would push the model the same way on these games. This compares signals on fixed games; it does not predict what another reward would have trained. The two views use different advantage rules, so don't compare their cosines directly.

#### How different are the rewards at the optimizer?

2452 training iterations, 42 runs, 156,928 games rescored. Largest difference from the logs: environment reward 0.0e+00, shaping 0.0e+00, advantage statistics 0.0e+00.

##### All pairs

| view | pair | runs | cosine | lowest | highest | same_sign | same_best_action | chance |
|---|---|---|---|---|---|---|---|---|
| full | 4x distance vs 4x semantic | 32 | 0.627 | 0.156 | 0.731 | 0.849 | 0.911 | 0.476 |
| full | distance vs semantic | 32 | 0.647 | 0.163 | 0.746 | 0.865 | 0.923 | 0.476 |
| full | distance vs shuffled semantic (control) | 32 | 0.050 | 0.006 | 0.086 | 0.605 | 0.441 | 0.473 |
| full | distance vs sparse | 32 | 0.683 | 0.149 | 0.796 | 0.928 | 0.978 | 0.476 |
| full | semantic vs sparse | 32 | 0.886 | 0.251 | 0.983 | 0.969 | 0.976 | 0.476 |
| partial | 4x distance vs 4x semantic | 10 | 0.806 | 0.757 | 0.847 | 0.905 | 0.916 | 0.458 |
| partial | distance vs semantic | 10 | 0.851 | 0.829 | 0.898 | 0.929 | 0.939 | 0.458 |
| partial | distance vs shuffled semantic (control) | 10 | 0.114 | 0.083 | 0.157 | 0.621 | 0.443 | 0.456 |
| partial | distance vs sparse | 10 | 0.891 | 0.852 | 0.926 | 0.959 | 0.984 | 0.460 |
| partial | semantic vs sparse | 10 | 0.904 | 0.840 | 0.948 | 0.961 | 0.964 | 0.460 |

##### Distance vs semantic by phase

| view | phase | runs | cosine | lowest | highest | same_sign | same_best_action | chance |
|---|---|---|---|---|---|---|---|---|
| full | 1-8 | 20 | 0.693 | 0.356 | 0.867 | 0.870 | 0.920 | 0.469 |
| full | 33+ | 30 | 0.539 | 0.084 | 0.877 | 0.880 | 0.943 | 0.485 |
| full | 9-32 | 30 | 0.666 | 0.314 | 0.825 | 0.867 | 0.927 | 0.477 |
| partial | 1-8 | 10 | 0.846 | 0.770 | 0.929 | 0.910 | 0.925 | 0.444 |
| partial | 33+ | 10 | 0.858 | 0.811 | 0.909 | 0.949 | 0.951 | 0.466 |
| partial | 9-32 | 10 | 0.839 | 0.718 | 0.921 | 0.924 | 0.940 | 0.466 |

##### Distance vs semantic by group outcome

| view | outcome | runs | cosine | lowest | highest | same_sign | same_best_action | chance |
|---|---|---|---|---|---|---|---|---|
| full | all lost | 32 | 0.029 | -0.259 | 0.560 | 0.528 | 0.567 | 0.446 |
| full | all won | 32 | 0.977 | 0.937 | 1.000 | 0.978 | 0.977 | 0.483 |
| full | mixed | 32 | 0.906 | 0.757 | 0.977 | 0.901 | 0.943 | 0.467 |
| partial | all lost | 10 | 0.236 | 0.047 | 0.481 | 0.669 | 0.674 | 0.431 |
| partial | all won | 10 | 0.896 | 0.829 | 0.944 | 0.940 | 0.950 | 0.473 |
| partial | mixed | 10 | 0.972 | 0.957 | 0.986 | 0.958 | 0.951 | 0.453 |

##### Raw shaping reward per step, correlation distance vs semantic (mean over runs)

- full: 0.384 (runs 0.282 to 0.467)
- partial: 0.420 (runs 0.382 to 0.466)

##### Where the signal is: share of groups, and of squared advantage (distance / semantic)

| view | outcome | groups | distance | semantic |
|---|---|---|---|---|
| full | all lost | 0.19 | 0.52 | 0.22 |
| full | all won | 0.71 | 0.20 | 0.35 |
| full | mixed | 0.10 | 0.28 | 0.44 |
| partial | all lost | 0.07 | 0.17 | 0.10 |
| partial | all won | 0.70 | 0.30 | 0.32 |
| partial | mixed | 0.23 | 0.54 | 0.58 |


### Rooms where the rewards want different solutions

*Source: `results/reward_conflict_20261207/summary.md`*

#### Rooms where the rewards want different solutions

Solver check: reproduces the published result for rooms 0-9 (semantic differs in 7 of 10, distance in 0). Held-out rooms solved exactly: 250 of 250 (not solved: {}).

- distance-optimal = sparse-optimal in 250 of 250 rooms
- **conflict rooms** (no semantic-optimal solution is sparse-optimal): 144 of 250; the semantic optimum takes 6.2 more actions on average
- rooms where the two rewards already want a different FIRST action: 25

##### full view, 5 + 5 independent runs, iteration 32

| rooms | measure | untrained | sparse | distance | semantic | distance - semantic | p |
|---|---|---|---|---|---|---|---|
| conflict | semantic regret **(primary)** | 1.163 | - | 0.472 | 0.444 | +0.029 | 0.286 |
| conflict | semantic-optimal games | 0.000 | - | 0.000 | 0.003 | -0.003 | 0.444 |
| conflict | sparse-optimal games | 0.104 | - | 0.593 | 0.613 | -0.019 | 0.532 |
| conflict | success | 0.139 | - | 0.771 | 0.793 | -0.022 | 0.365 |
| agree | semantic regret | 0.914 | - | 0.184 | 0.167 | +0.017 | 0.405 |
| agree | semantic-optimal games | 0.151 | - | 0.819 | 0.828 | -0.009 | 0.667 |
| agree | sparse-optimal games | 0.151 | - | 0.825 | 0.834 | -0.009 | 0.675 |
| agree | success | 0.170 | - | 0.840 | 0.853 | -0.013 | 0.508 |

##### full view, branches, iteration 40 (4 per reward)

| rooms | measure | untrained | sparse | distance | semantic | distance - semantic | p |
|---|---|---|---|---|---|---|---|
| conflict | semantic regret **(primary)** | 1.163 | 0.415 | 0.445 | 0.432 | +0.014 | 0.657 |
| conflict | semantic-optimal games | 0.000 | 0.002 | 0.000 | 0.002 | -0.002 | 1.000 |
| conflict | sparse-optimal games | 0.104 | 0.618 | 0.616 | 0.613 | +0.003 | 0.886 |
| conflict | success | 0.139 | 0.818 | 0.790 | 0.804 | -0.014 | 0.629 |
| agree | semantic regret | 0.914 | 0.147 | 0.149 | 0.169 | -0.020 | 0.543 |
| agree | semantic-optimal games | 0.151 | 0.840 | 0.856 | 0.821 | +0.035 | 0.086 |
| agree | sparse-optimal games | 0.151 | 0.847 | 0.861 | 0.830 | +0.031 | 0.086 |
| agree | success | 0.170 | 0.870 | 0.868 | 0.854 | +0.014 | 0.686 |

##### partial view, 5 + 5 runs, iteration 80

| rooms | measure | untrained | sparse | distance | semantic | distance - semantic | p |
|---|---|---|---|---|---|---|---|
| conflict | semantic regret **(primary)** | 0.456 | - | 0.318 | 0.340 | -0.022 | 0.484 |
| conflict | semantic-optimal games | 0.000 | - | 0.010 | 0.006 | +0.004 | 0.556 |
| conflict | sparse-optimal games | 0.299 | - | 0.750 | 0.665 | +0.085 | 0.040 |
| conflict | success | 0.819 | - | 0.899 | 0.885 | +0.014 | 0.563 |
| agree | semantic regret | 0.404 | - | 0.114 | 0.121 | -0.007 | 0.690 |
| agree | semantic-optimal games | 0.321 | - | 0.777 | 0.715 | +0.062 | 0.230 |
| agree | sparse-optimal games | 0.321 | - | 0.779 | 0.715 | +0.064 | 0.167 |
| agree | success | 0.698 | - | 0.909 | 0.902 | +0.008 | 0.714 |

p: exact two-sided run-level permutation, not corrected. Only the primary rows were chosen in advance. Branch runs in one family share a start, so p there is only a rough guide.


### Reward gap after accounting for task variables

*Source: `results/residual_geometry_20261207/summary.md`*

> **Read this first:** the visibility effect was found on these same runs, so the corrected p-values here do not make it a confirmed result.

#### Reward gap after accounting for task variables

Gap = same-reward minus cross-reward similarity of 5 + 5 runs; above 0 means the reward separates them.

##### partial view

| states compared | layer | mean similarity | gap | p | p over 4 layers |
|---|---|---|---|---|---|
| raw states | 13 | 0.987 | -0.001 | 0.857 | 1.000 |
| raw states | 19 | 0.905 | -0.002 | 0.476 | 0.802 |
| raw states | 24 | 0.799 | +0.075 | 0.016 | 0.048 |
| raw states | 28 | 0.774 | +0.054 | 0.032 | 0.087 |
| visibility removed | 13 | 0.979 | -0.001 | 0.778 | 0.992 |
| visibility removed | 19 | 0.876 | -0.004 | 0.587 | 0.937 |
| visibility removed | 24 | 0.785 | +0.004 | 0.302 | 0.635 |
| visibility removed | 28 | 0.699 | +0.005 | 0.325 | 0.635 |
| shuffled visibility removed (control) | 13 | 0.986 | -0.001 | 0.857 | 1.000 |
| shuffled visibility removed (control) | 19 | 0.905 | -0.002 | 0.476 | 0.802 |
| shuffled visibility removed (control) | 24 | 0.799 | +0.074 | 0.016 | 0.048 |
| shuffled visibility removed (control) | 28 | 0.774 | +0.054 | 0.032 | 0.087 |
| all task variables removed | 13 | 0.979 | -0.001 | 0.802 | 0.984 |
| all task variables removed | 19 | 0.800 | -0.010 | 0.786 | 0.984 |
| all task variables removed | 24 | 0.586 | -0.004 | 0.444 | 0.810 |
| all task variables removed | 28 | 0.502 | +0.001 | 0.405 | 0.746 |
| raw states, shared whitening | 13 | 0.976 | -0.000 | 0.516 | 0.841 |
| raw states, shared whitening | 19 | 0.878 | +0.008 | 0.198 | 0.500 |
| raw states, shared whitening | 24 | 0.769 | +0.105 | 0.016 | 0.024 |
| raw states, shared whitening | 28 | 0.750 | +0.102 | 0.016 | 0.024 |
| all removed, shared whitening | 13 | 0.966 | -0.001 | 0.571 | 0.937 |
| all removed, shared whitening | 19 | 0.822 | -0.005 | 0.730 | 0.984 |
| all removed, shared whitening | 24 | 0.628 | +0.008 | 0.270 | 0.683 |
| all removed, shared whitening | 28 | 0.605 | +0.024 | 0.135 | 0.357 |
| mean shift from the untrained model (cosine) | 13 | 0.289 | -0.036 | 0.595 | 0.825 |
| mean shift from the untrained model (cosine) | 19 | 0.513 | +0.018 | 0.214 | 0.333 |
| mean shift from the untrained model (cosine) | 24 | 0.493 | -0.019 | 0.532 | 0.762 |
| mean shift from the untrained model (cosine) | 28 | 0.565 | -0.033 | 0.643 | 0.929 |

Target visible vs out of view: distance between the two group centres, spread inside the groups, and their ratio

| layer | measure | untrained | distance | semantic | difference | p (two-sided) |
|---|---|---|---|---|---|---|
| 13 | between | 2.38 | 2.38 | 2.36 | +0.02 | 0.595 |
| 13 | within | 2.47 | 2.41 | 2.37 | +0.04 | 0.310 |
| 13 | ratio | 0.96 | 0.99 | 1.00 | -0.01 | 0.714 |
| 19 | between | 10.12 | 16.45 | 16.69 | -0.25 | 0.873 |
| 19 | within | 8.12 | 10.74 | 11.43 | -0.68 | 0.579 |
| 19 | ratio | 1.25 | 1.54 | 1.46 | +0.08 | 0.381 |
| 24 | between | 39.83 | 83.07 | 60.42 | +22.66 | 0.032 |
| 24 | within | 38.64 | 37.27 | 45.12 | -7.85 | 0.294 |
| 24 | ratio | 1.03 | 2.32 | 1.37 | +0.95 | 0.016 |
| 28 | between | 72.17 | 155.54 | 122.80 | +32.74 | 0.222 |
| 28 | within | 69.47 | 66.34 | 85.66 | -19.32 | 0.310 |
| 28 | ratio | 1.04 | 2.46 | 1.46 | +0.99 | 0.016 |

##### full view

| states compared | layer | mean similarity | gap | p | p over 4 layers |
|---|---|---|---|---|---|
| raw states | 13 | 0.972 | -0.001 | 0.651 | 0.937 |
| raw states | 19 | 0.818 | -0.010 | 0.595 | 0.921 |
| raw states | 24 | 0.814 | -0.021 | 1.000 | 1.000 |
| raw states | 28 | 0.758 | -0.023 | 0.984 | 1.000 |
| all task variables removed | 13 | 0.960 | -0.001 | 0.643 | 0.976 |
| all task variables removed | 19 | 0.672 | -0.025 | 0.865 | 0.992 |
| all task variables removed | 24 | 0.616 | -0.026 | 0.968 | 1.000 |
| all task variables removed | 28 | 0.535 | -0.026 | 0.976 | 1.000 |
| raw states, shared whitening | 13 | 0.949 | -0.002 | 0.730 | 0.968 |
| raw states, shared whitening | 19 | 0.646 | -0.009 | 0.460 | 0.857 |
| raw states, shared whitening | 24 | 0.739 | -0.027 | 0.984 | 1.000 |
| raw states, shared whitening | 28 | 0.696 | -0.029 | 0.984 | 1.000 |
| all removed, shared whitening | 13 | 0.931 | -0.003 | 0.690 | 0.944 |
| all removed, shared whitening | 19 | 0.641 | -0.008 | 0.524 | 0.857 |
| all removed, shared whitening | 24 | 0.599 | -0.025 | 0.952 | 1.000 |
| all removed, shared whitening | 28 | 0.538 | -0.021 | 0.897 | 1.000 |
| mean shift from the untrained model (cosine) | 13 | 0.270 | -0.043 | 0.714 | 0.905 |
| mean shift from the untrained model (cosine) | 19 | 0.260 | -0.096 | 0.952 | 1.000 |
| mean shift from the untrained model (cosine) | 24 | 0.391 | -0.036 | 0.429 | 0.643 |
| mean shift from the untrained model (cosine) | 28 | 0.304 | -0.031 | 0.389 | 0.587 |



### Shared failures and loops

*Source: `results/shared_failures_20261207/summary.md`*

#### Shared failures

##### full view (iteration 32)

| models | rooms solved by at least one | if failures were independent |
|---|---|---|
| 1 | 0.809 | 0.809 |
| 2 | 0.842 | 0.964 |
| 3 | 0.854 | 0.993 |
| 5 | 0.865 | 1.000 |
| 10 | 0.876 | 1.000 |

- Two models with different rewards solve 0.843 of rooms between them, two with the same reward 0.842 (difference +0.0012, one-sided p = 0.246).

Failed games: 477. Length of the repeating state cycle (0 = no cycle of length 8 or less repeated 4 times):

| cycle length | share of failed games |
|---|---|
| 0 | 0.027 |
| 1 | 0.606 |
| 2 | 0.367 |

- 6.7% of failed games face a target at some point.
- Mean number of different states visited in a failed 49-step game: 4.7.

##### partial view (iteration 80)

| models | rooms solved by at least one | if failures were independent |
|---|---|---|
| 1 | 0.898 | 0.898 |
| 2 | 0.939 | 0.990 |
| 3 | 0.953 | 0.999 |
| 5 | 0.965 | 1.000 |
| 10 | 0.976 | 1.000 |

- Two models with different rewards solve 0.939 of rooms between them, two with the same reward 0.940 (difference -0.0015, one-sided p = 0.738).



### Signal agreement over training, and where it comes from

*Source: `results/reward_signal_parts_20261207/summary.md`*

> **Read this first:** 20 independent runs only, so the overall cosines differ slightly from the 42-run table above. A dash or nan means one reward gives no signal there: with shaping only, all winning games earn the same total distance shaping.

#### Signal agreement: over training, and by source

20 independent runs (5 + 5 per view), 1523 iterations.

##### Over training (mean over runs)

| view | iterations | runs | success | cosine, all | cosine, groups with a win | cosine, all lost | groups all lost | distance signal from lost groups |
|---|---|---|---|---|---|---|---|---|
| full | 1-4 | 10 | 0.48 | 0.69 | 0.93 | 0.12 | 0.33 | 0.43 |
| full | 5-8 | 10 | 0.73 | 0.75 | 0.97 | -0.01 | 0.16 | 0.31 |
| full | 9-16 | 10 | 0.82 | 0.73 | 0.93 | -0.31 | 0.09 | 0.22 |
| full | 17-32 | 10 | 0.85 | 0.63 | 0.93 | -0.13 | 0.11 | 0.40 |
| full | 33-48 | 10 | 0.83 | 0.60 | 0.94 | -0.01 | 0.14 | 0.53 |
| full | 49-80 | 9 | 0.86 | 0.58 | 0.95 | 0.01 | 0.12 | 0.65 |
| partial | 1-4 | 10 | 0.75 | 0.85 | 0.96 | 0.28 | 0.10 | 0.20 |
| partial | 5-8 | 10 | 0.75 | 0.84 | 0.97 | 0.21 | 0.09 | 0.20 |
| partial | 9-16 | 10 | 0.75 | 0.88 | 0.96 | 0.31 | 0.12 | 0.13 |
| partial | 17-32 | 10 | 0.81 | 0.81 | 0.92 | 0.13 | 0.08 | 0.18 |
| partial | 33-48 | 10 | 0.86 | 0.88 | 0.95 | 0.35 | 0.05 | 0.15 |
| partial | 49-80 | 10 | 0.89 | 0.85 | 0.93 | 0.25 | 0.05 | 0.15 |

##### Does agreement rise with skill? Spearman per run over iterations (sign-flip test over 10 runs)

| view | groups | mean rho with success | p | runs with rho > 0 | mean rho with iteration | p |
|---|---|---|---|---|---|---|
| full | all **(primary)** | +0.51 | 0.002 | 10/10 | -0.06 | 0.379 |
| full | at least one win | +0.20 | 0.004 | 9/10 | +0.36 | 0.002 |
| partial | all **(primary)** | +0.56 | 0.002 | 10/10 | +0.25 | 0.002 |
| partial | at least one win | +0.33 | 0.004 | 9/10 | +0.28 | 0.002 |

##### What makes the signals agree? Cosine, mean over runs

| view | advantages | all groups | all won | mixed | all lost |
|---|---|---|---|---|---|
| full | full | 0.66 | 0.98 | 0.91 | -0.05 |
| full | shaping only | 0.43 | 0.80 | 0.77 | -0.05 |
| full | not normalized | 0.90 | 0.99 | 0.93 | 0.16 |
| full | episode part | 0.76 | 0.95 | 0.98 | 0.07 |
| full | step part | 0.50 | 0.99 | 0.78 | -0.09 |
| partial | full | 0.85 | 0.90 | 0.97 | 0.24 |
| partial | shaping only | 0.68 | nan | 0.81 | 0.24 |
| partial | not normalized | 0.93 | 0.93 | 0.96 | 0.28 |
| partial | episode part | 0.85 | 0.90 | 0.97 | 0.24 |


### Prompts whose hint contradicts the coordinates

*Source: `results/hint_conflict/conflict/summary.md`*

#### When the hint and the coordinates disagree

| states | prompt | n | measure | untrained | after RL (10 runs) | lowest run | highest run | distance | semantic | p (distance vs semantic) |
|---|---|---|---|---|---|---|---|---|---|---|
| target in front | normal | 454 | chooses PICKUP | 0.38 | **0.99** | 0.93 | 1.00 | 1.00 | 0.98 | 0.44 |
| target in front | says empty floor | 454 | chooses PICKUP | 0.17 | **0.18** | 0.00 | 0.50 | 0.20 | 0.15 | 0.71 |
| turn | normal | 796 | turns toward the target's real side | 0.85 | **0.81** | 0.72 | 0.87 | 0.78 | 0.84 | 0.11 |
| turn | normal | 796 | turns to the other side | 0.07 | **0.02** | 0.00 | 0.13 | 0.03 | 0.01 | 0.65 |
| turn | false hint | 796 | turns toward the target's real side | 0.12 | **0.03** | 0.00 | 0.11 | 0.03 | 0.02 | 0.70 |
| turn | false hint | 796 | turns to the other side | 0.83 | **0.81** | 0.72 | 0.88 | 0.78 | 0.83 | 0.12 |
| turn | false hint, other object | 796 | turns toward the target's real side | 0.82 | **0.81** | 0.73 | 0.87 | 0.78 | 0.84 | 0.10 |
| turn | false hint, other object | 796 | turns to the other side | 0.13 | **0.02** | 0.00 | 0.12 | 0.03 | 0.02 | 0.70 |
| nothing in front | normal | 719 | chooses PICKUP | 0.00 | **0.00** | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |
| nothing in front | names the target | 719 | chooses PICKUP | 0.05 | **0.90** | 0.62 | 1.00 | 0.88 | 0.91 | 0.60 |
| nothing in front | names a wrong object | 719 | chooses PICKUP | 0.00 | **0.00** | 0.00 | 0.04 | 0.01 | 0.00 | 1.00 |
| turn, mirror cell free | normal | 98 | turns toward the target's real side | 0.89 | **0.84** | 0.78 | 0.89 | 0.82 | 0.86 | 0.21 |
| turn, mirror cell free | normal | 98 | turns to the other side | 0.05 | **0.02** | 0.00 | 0.09 | 0.02 | 0.01 | 0.88 |
| turn, mirror cell free | false hint | 98 | turns toward the target's real side | 0.11 | **0.02** | 0.00 | 0.08 | 0.02 | 0.02 | 1.00 |
| turn, mirror cell free | false hint | 98 | turns to the other side | 0.82 | **0.83** | 0.78 | 0.88 | 0.82 | 0.84 | 0.41 |
| turn, mirror cell free | false coordinates | 98 | turns toward the target's real side | 0.87 | **0.84** | 0.78 | 0.90 | 0.83 | 0.86 | 0.29 |
| turn, mirror cell free | false coordinates | 98 | turns to the other side | 0.07 | **0.02** | 0.00 | 0.09 | 0.02 | 0.01 | 1.00 |

"Real side" is the side in the true room. With a false hint, the coordinates still point to it. With false coordinates, the hint still points to it.


### Gradients of both rewards on the same games

*Source: `results/gradient_alignment_v2/gradients/summary.md`*

> **Read this first:** raw gradients on sampled games up to checkpoint 32, not the full training step. The all-lost rows rest on 21 (full) and 11 (partial) batches.

#### Gradient agreement between the two rewards

20 runs, 100 batches (checkpoints [1, 4, 8, 16, 32]). Largest mean log-probability gap to the stored games: 0.0211.

Cosine, mean over runs (each run averaged over its checkpoints).

| view | groups | distance vs semantic: advantages | **gradients** | lowest run | highest run | distance vs sparse: gradients | semantic vs sparse: gradients | shuffled control: gradients |
|---|---|---|---|---|---|---|---|---|
| partial | all | 0.91 | **0.94** | 0.84 | 0.99 | 0.95 | 0.94 | 0.17 |
| partial | at least one win | 0.95 | **0.95** | 0.87 | 1.00 | 0.97 | 0.96 | 0.15 |
| partial | all lost | 0.31 | **0.31** | -0.45 | 0.98 | nan | nan | 0.28 |
| full | all | 0.81 | **0.83** | 0.57 | 0.93 | 0.91 | 0.97 | 0.03 |
| full | at least one win | 0.97 | **0.97** | 0.89 | 1.00 | 0.99 | 0.98 | 0.06 |
| full | all lost | -0.12 | **-0.23** | -0.94 | 0.42 | nan | nan | 0.04 |

##### Over training, all groups

| view | checkpoint | runs | advantages | gradients | same reward, other rooms | gradients minus advantages | p |
|---|---|---|---|---|---|---|---|
| partial | 1 | 10 | 0.95 | 0.97 | 0.12 | +0.03 | 0.025 |
| partial | 4 | 10 | 0.84 | 0.89 | 0.10 | +0.05 | 0.451 |
| partial | 8 | 10 | 0.95 | 0.98 | 0.10 | +0.03 | 0.127 |
| partial | 16 | 10 | 0.92 | 0.94 | 0.03 | +0.01 | 0.312 |
| partial | 32 | 10 | 0.90 | 0.91 | 0.07 | +0.01 | 0.766 |
| full | 1 | 10 | 0.67 | 0.79 | -0.08 | +0.12 | 0.096 |
| full | 4 | 10 | 0.86 | 0.82 | 0.20 | -0.04 | 0.758 |
| full | 8 | 10 | 0.89 | 0.93 | 0.20 | +0.04 | 0.119 |
| full | 16 | 10 | 0.98 | 0.99 | -0.00 | +0.01 | 0.281 |
| full | 32 | 8 | 0.62 | 0.53 | 0.00 | -0.09 | 0.477 |

##### By depth, all groups

| view | layers 0-9 | layers 10-18 | layers 19-27 |
|---|---|---|---|
| partial | 0.93 | 0.94 | 0.95 |
| full | 0.82 | 0.82 | 0.86 |

