# Probe geometry over training (1.5B, full and partial view)

How the directions that linear probes find for each concept are arranged in a model's hidden states, and how
that arrangement changes over GRPO training, across rewards (distance vs semantic) and training seeds. Code:
`analysis/probe_geometry.py`. Experiment: `experiments/probe_geometry_1p5b.json`. It reads the hidden states
of the 1.5B probing runs ([probing_1p5b.md](probing_1p5b.md)), which extract the base model and iterations 1, 2, 4,
8, 12, 16, 24, 32, 48, 64 and 80 of every run. Iteration 0 is skipped because it is identical to base: all LoRA B
weights are zero.

## What is computed

This is done for every run, checkpoint, layer (all 29) and concept.

- **Space:** hidden states standardised with the model's own mean and std, the same way the probes are.
  Every vector and angle lives in this space.
- **PCA:** each checkpoint gets its own PCA, so directions that only the trained model builds can show up. The
  top 6 PCs are kept.
- **Probe axes** are the directions compared. An axis `A|B` points from class B toward class A.
  - **Regression** (`dist`): the probe vector, pointing toward larger values.
  - **2 classes** (for example `target_closer`): the class probe.
  - **3 or more classes** (for example `target_dir`): one **pairwise probe** per class pair, trained only on
    states of class A or B, with target 1 for A and 0 for B.

  Why pairwise: the usual one-vs-rest class probes of a concept always add up to the zero vector. Their outputs
  add up to 1 on every state (one-hot targets), and ridge is linear in its targets. So part of their angles is
  fixed by how they are trained, not by the model. Pairwise probes of different class pairs are fit on
  different states, and nothing ties their angles together.
- **Numbers** are all computed in the full 1536-dim space; no projection distorts them.

  | number | meaning |
  |---|---|
  | `axis_cos` | cosine between every two axes of a concept: the within-concept geometry. For example, is `ahead|behind` orthogonal to `left|right`? |
  | `drift` | cosine between an axis and the same axis in the base model: how much RL rotated it. This works because every checkpoint is a LoRA adapter on the same base model, so they share coordinates. |
  | `overlap` | between two concepts: overlap of the subspaces their class probes span, ‖Q1ᵀQ2‖²_F / min(rank). 1 means one contains the other, 0 means orthogonal. For two single-vector concepts it is the squared cosine. |
  | `in_pcs3`, `in_pcs6` | fraction of each axis vector's squared length inside the top-3 / top-6 PCs: how much of the probe a PCA picture can show |

## Figures

The pictures are drawn for the layer where probes work best on average plus the last layer (`--layers` to
change). The numbers cover every layer.

| file | shows |
|---|---|
| `pca3d/<run>/<reward>/L<layer>/<concept>.png` | states colored by class, class centroids and probe axes in the top-3 PCs; one panel per checkpoint (base, 1, 2, ..., 80). Each panel shows the variance explained, probe accuracy and the length of each axis inside the 3 PCs |
| `pca2d/...` | the same in the top-6 PCs (dims 1–2, 3–4, 5–6), plus each axis's decision boundary (probe output 0.5) where it cuts the panel's plane |
| `axis_angles_<concept>_L<layer>.png` | within-concept axis cosines vs iteration; one line per reward (thick = mean of the runs, thin = each run) |
| `drift_L<layer>.png` | cosine to the base model's axis vs iteration, per concept |
| `overlap_L<layer>.png` | cross-concept overlap vs iteration for chosen pairs (`--cross`) |
| `overlap_matrix_L<layer>.png` | overlap for every concept pair: base, the last checkpoint per reward, and the change |
| `change_<concept>.png` | layer × iteration heatmaps of within-concept angle change and drift from base |
| `probe_in_pcs_L<layer>.png` | how much of the axes the top-6 PCs contain, vs iteration. If this is small, the PCA pictures show only a small part of the probe |

**Viewing angle.** PCA axes have an arbitrary sign, and axes with similar variance can swap order. Independent
PCAs can therefore make unchanged geometry look mirrored or rotated. To prevent that, each checkpoint's
coordinates are rotated (orthogonal Procrustes over the shared probe states) to best match the previous
checkpoint of the same chain: base → 1 → 2 → … → 80.
- The rotation stays inside the checkpoint's own top-k PCs and preserves every distance and angle there. It
  only fixes which way the plot faces.
- All chains start from the same base frame, so runs and rewards face the same way.

**Drawn axes.** Concepts with more than 3 axes show a subset in the pictures (`DRAW` in the code); every axis
still enters the numbers:
- `target_dir`: `ahead|behind`, `left|right`
- `opt_action`: `TURN_LEFT|TURN_RIGHT`, `MOVE_FORWARD|PICKUP`
- `facing`: `east|west`, `north|south`
- `target_color`: 3 color pairs

## Running

```bash
# after the probing jobs (their ids from ./run.sh probing_1p5b_full / probing_1p5b_partial)
./run.sh probe_geometry_1p5b --only full    --after <full probing ids, colon-separated>
./run.sh probe_geometry_1p5b --only partial --after <partial probing ids>

# locally / redraw other layers or concepts from the saved numbers (no refit)
.venv/bin/python -m analysis.probe_geometry --from results/probe_geometry_1p5b/full \
    --out results/probe_geometry_1p5b_redraw --layers 14,20 --concepts target_dir,opt_action
```

Outputs go to `results/probe_geometry_1p5b/<full|partial>/`:
- `geometry.json`: all the numbers;
- `geometry/<run>/<model>.npz`: per layer, the standardisation, PCs, state coordinates, and every class and axis
  vector;
- `figures/`.

Runtime: CPU, a few hours per view. It refits about 50 probes per checkpoint and layer.

## Caveats

- An axis is only meaningful where its probe works. Every figure shows the probe accuracy, and `geometry.json`
  has `axis_test` / `axis_baseline` for every pairwise probe.
- Axes of one concept that share a class (`ahead|behind` and `ahead|left`) are expected to correlate
  positively, because both separate the same `ahead` states. Axes with no class in common (`ahead|behind` vs
  `left|right`) are the cleanest comparison.
- Partial view: one reward, so each run is compared with the base model and with the other seeds.
- This module runs no significance tests. The spread across seeds (thin lines) is its noise reference. For the 7B runs,
  `analysis/full/geometry_tests.py` adds them; the results are in [representation_analysis.md](representation_analysis.md)
  ("Probe geometry").

## All-pairs CKA matrix

`analysis/cka_matrix.py`, experiment `experiments/cka_matrix_1p5b.json`. This is one square matrix per view.
- **Rows and columns:** the same models. That's base plus every checkpoint (1–80) of every reward and seed: 67
  models for the full view, 34 for the partial view.
- **Cells:** linear CKA between two models on the same probe states, for one layer. The diagonal is 1.
- **Order:** by benchmark success, the greedy success on 50 unseen rooms that training logged at that
  checkpoint.

Layers are kept separate, not averaged.

| file | contents |
|---|---|
| `cka_matrix.html` | self-contained page, opens in any browser: a **layer slider**, ordering by success, by iteration, or grouped (reward → seed → iteration), hover readout of every cell, red → gray → blue colour scale (fixed 0–1 by default; or from the lowest value of any layer, or of the shown layer, up to 1), CSV export of the shown layer, and an adjustable success threshold |
| `groups_thr80.json` / `.png` | per layer, the mean (and SD) CKA over pairs of different models: both ≥ 80% success, both < 80%, and one of each; never a model with itself. The page shows the same numbers for the shown layer and a chart across layers, and recomputes them for any threshold |
| `cka_matrix.json` | every model (run, reward, iteration, success) and `cka[layer][i][j]` |
| `cka_matrix_L<layer>.png` | static versions for a few layers |

**Caveats**
- Success comes from 50 episodes, so it is accurate to only about ±6–7 points. Neighbours in the success order
  are often tied.
- The < 80% group is mostly early checkpoints, which all sit close to the base model. They are expected to be
  similar to each other for that reason alone.
- Each group mixes pairs from the same run (for example iterations 64 and 80 of one seed) with pairs from
  different runs. The grouped ordering and the hover readout separate the two.

### 7B full view (`experiments/cka_matrix_7b.json`)

```bash
python -m analysis.cka_inputs_7b          # links the saved 7B hidden states into results/probing_7b_all
./run.sh cka_matrix_7b --tag v2           # CPU, about 11 minutes
```

The graphs and the page are in [results/figures/cka_matrix_7b/](../results/figures/cka_matrix_7b/); everything else is in
`results/cka_matrix_7b_v2/full/` on styx. There are 89 models, which is base plus 88 checkpoints of 5 distance and 5 semantic
runs. Iterations 1–32 exist for every run; late checkpoints only for seeds 0 and 4 (80), 1 (64) and 3 (48). Ignore the figures in
`results/cka_matrix_7b/`: they were drawn before the layer-0 fix below.

Mean CKA between different models (21 models at or above 80% success, 68 below):

| layer | both ≥ 80% | both < 80% | one of each |
|---|---|---|---|
| 14 | 0.948 | 0.953 | 0.949 |
| 21 | 0.872 | 0.854 | 0.788 |
| 28 | 0.759 | 0.729 | 0.666 |

Success and training time go together here (most models below 80% are early checkpoints), so this table alone does not show
that skill makes models similar.

**Layer 0 is undefined.** Every prompt ends in the same token, so its embedding does not vary over the states and CKA is 0/0. The matrix
holds NaN there, the page draws it grey, and the group means leave it out. Before this was handled, it made every static matrix one colour.
