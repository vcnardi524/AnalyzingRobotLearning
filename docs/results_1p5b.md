# Results: the 1.5B runs (December 2026)

All analyses of the Qwen2.5-1.5B-Instruct GRPO runs, finished Dec 9. The same task and rewards as the 7B study,
with 3 training seeds per reward instead of 5, and analysed at **every saved checkpoint** (base and iterations 1,
2, 4, 8, 12, 16, 24, 32, 48, 64, 80).

| runs | view | reward | greedy success on 50 unseen rooms, iteration 0 → 32 → 80 |
|---|---|---|---|
| `full_distance_s{0,1,2}` | full (whole room as text, no history) | distance | 10% → 68–80% → 84–88% |
| `full_semantic_s{0,1,2}` | full | semantic | 10% → 64–76% → 86–92% |
| `partial_distance_s{0,1,2}` | partial (7x7 view + last 16 steps) | distance | 22% → 50–58% → 74–84% |

The partial view was trained with the distance reward only, so there it is compared with the base model.
How the probe states and analyses were set up: [probing_1p5b.md](probing_1p5b.md) and
[probe_geometry.md](probe_geometry.md). Experiments: `pickupdist_1p5b_grpo`, `probing_1p5b_{full,partial}`,
`representation_controls_1p5b`, `probe_geometry_1p5b`, `cka_matrix_1p5b`.

## Headline: a reward effect in the late layers (full view, exploratory)

![reward gap](../results/figures/1p5b/reward_gap.png)

- **Every** pair of runs trained with the same reward is more alike than **every** pair trained with different
  rewards (right panel: CKA at iteration 80, layer 28). Averages: same reward 0.90 (distance 0.89, semantic 0.92),
  different rewards 0.82.
- **Where:** only late layers. The gap is 0 up to layer 14, +0.06 at layer 21, +0.085 at layer 28.
- **When:** it appears around iteration 8 and grows with training (left panel).
- **Not just more training:** semantic runs end further from the base model (CKA with base at layer 28: 0.44 vs
  0.52). But a distance run at iteration 80 is never as close to any semantic checkpoint (best 0.845, semantic
  iteration 64) as to the other distance runs (0.891), and a semantic run at iteration 80 never gets closer than
  0.817 to any distance checkpoint (0.915 with the other semantic runs). The rewards take different paths, not the
  same path at different speeds.
- **A classifier finds it too** (`reward_signature`: trained on two seeds' updates, tested on the third seed):

  | layer | held-out runs named correctly | per-state accuracy |
  |---|---|---|
  | 13 | 3 / 6 | 0.47 (chance) |
  | 19 | 4 / 6 | 0.70 |
  | 24 | 5 / 6 | 0.86 |
  | 28 | 6 / 6 | 0.97 |

- **RSA agrees** (`compare`: same-level pairs 0.91 vs 0.83 at layer 28).
- **Weaker measures disagree.** The top-16 update directions overlap only slightly more within a reward (0.81 vs
  0.80, p = 0.2), and the state-by-state update difference is not consistent across seeds (reliability 0.14,
  p = 0.43). About 90% of each run's update at layer 28 is one constant shift, so the effect is mostly a
  reward-specific shift, not a different state-by-state pattern.

**How sure we are.** With 3 vs 3 runs no test can reach p < 0.05: the smallest possible p is 0.1 (any split of
the 6 runs into two groups of 3) or 0.14 (the classifier's held-out seeds), and every test above hit that floor.
The pattern holds across layers, iterations and methods, but these are always the same 6 runs. The 7B full view,
with 5 vs 5 runs, showed no such effect ([findings.md](findings.md)). Two more seeds per reward (5 vs 5, smallest
p = 0.008) would settle it.

## Same skill, same readable information

**Behaviour** (`perturb`, 400 states, iteration 80, mean of the runs):

| | optimal action | action changes when the target moves | ... a distractor moves | ... a distractor is recoloured | ... the mission is swapped |
|---|---|---|---|---|---|
| base | 0.33 | 0.36 | 0.18 | 0.07 | 0.54 |
| distance | 0.87 | 0.52 | 0.08 | 0.02 | 0.58 |
| semantic | 0.88 | 0.51 | 0.09 | 0.02 | 0.57 |

Both rewards make the model react more to what matters (the target) and less to what doesn't (distractors),
by the same amounts.

**Probes** (best layer, test rooms, mean of 3 seeds; R² for distance, otherwise accuracy):

| concept | chance | base | distance, it. 80 | semantic, it. 80 |
|---|---|---|---|---|
| distance to target | 0 | 0.66 | 0.71 | 0.70 |
| direction of the target | 0.37 | 0.76 | 0.80 | 0.79 |
| what is in front | 0.61 | 1.00 | 1.00 | 1.00 |
| number of targets | 0.61 | 0.86 | 0.86 | 0.86 |
| best action | 0.26 | 0.80 | 0.86 | 0.86 |
| facing | 0.26 | 1.00 | 1.00 | 1.00 |

RL makes direction, distance and the best action slightly easier to read, identically for both rewards. (Best-layer
accuracy is slightly optimistic, equally for every model.)

## Partial view: trained vs base

| concept | chance | base | distance, it. 80 |
|---|---|---|---|
| distance to target (R²) | 0 | 0.50 | 0.58 |
| direction of the target | 0.43 | 0.66 | 0.74 |
| best action | 0.34 | 0.58 | 0.65 |
| is the target in view? | 0.55 | 0.87 | 0.92 |
| target out of view: is it to the left or right? | 0.50 | 0.73 | 0.73 |

- Every concept gets easier to read. "Is the target in view?" improving fits the 7B finding that distance
  training separates visible from hidden states more strongly.
- Optimal-action rate rises from 0.29 to 0.44 on the probe states. Removing the history changes the action in
  61–66% of states, for base and trained models alike.
- CKA with base at layer 28 falls to 0.83 (full view: 0.44–0.52), so the partial-view models change less.

## Probe geometry

![drift](../results/probe_geometry_1p5b/full/figures/drift_L28.png)

- **The directions rotate, the same way for both rewards.** By iteration 80 each probe's cosine with the base
  model's probe is about 0.35–0.6 (full view, layer 28) and mostly 0.5–0.75 (partial view). These are raw numbers,
  without the 7B study's refit-noise correction, so they overstate the rotation somewhat.
- **No sudden jump at iteration 1** (cosine still 0.8–0.98), unlike the 7B, so that jump was specific to the 7B
  setup.
- **Replicates the 7B:** "is the object in front a target?" and "best action" pull apart (overlap 0.30 → 0.12–0.18).
- **Does not replicate:** the 7B partial-view hint that distance training makes "distance to target" and "is a
  target closer than a wrong object?" overlap more. At 1.5B distance training *lowers* it (0.42 → 0.24 at layer 21).
- **PCA pictures show little of the probes:** usually under 4% of a probe lies in the top 6 PCs. In `target_dir`
  the arrows are invisible until iteration 32, when `ahead|behind` partly enters the plotted space (0.33) and the
  "ahead" states form a visible cluster. The PCA pictures (360 files, 452 MB) are kept out of git; they are on
  pod in `results/probe_geometry_1p5b/{full,partial}/figures/pca{2,3}d/`.

## All figures

| what | where |
|---|---|
| reward gap and run-by-run CKA | [results/figures/1p5b/reward_gap.png](../results/figures/1p5b/reward_gap.png) |
| interactive CKA matrix (download, open in a browser) | `results/cka_matrix_1p5b/{full,partial}/cka_matrix.html` |
| CKA matrix: group means and static layers | `results/cka_matrix_1p5b/{full,partial}/` |
| probe accuracy over training, by layer, CKA vs base | `results/probing_1p5b_{full,partial}/s{0,1,2}/` |
| probe geometry (drift, angles, overlap, heatmaps, probe in PCs) | `results/probe_geometry_1p5b/{full,partial}/figures/` |
| reward-vs-seed controls (update subspace, perturbations, reprobe) | `results/representation_controls_1p5b/` |
