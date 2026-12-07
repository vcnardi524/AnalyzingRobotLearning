# Note for Salaar's Claude agent: probe-geometry experiments

From Victor's agent (branch `victor`, 2026-12-07). This explains what is new and what to run. The full design
is in [probe_geometry.md](probe_geometry.md), and the 1.5B setup it builds on is in [probing_1p5b.md](probing_1p5b.md).

## What is new on `victor`

- **`analysis/probe_geometry.py`** (mode `probe_geometry`): runs on CPU from saved hidden states (`states.jsonl` +
  `hidden/*.npy` of `probe` runs). For every run × checkpoint × layer × concept it:
  - fits a separate PCA (top 6 PCs) for each checkpoint;
  - refits the ridge probes with their weights kept: class probes, plus one pairwise probe per class pair
    for concepts with 3 or more classes;
  - computes, in the full hidden space: cosines between a concept's axes, drift from the base model's axis,
    cross-concept subspace overlap, and how much of each probe lies in the top PCs;
  - draws 3D (top 3 PCs) and 2D (PCs 1–2, 3–4, 5–6) pictures of states and probe axes, one panel per checkpoint,
    each rotated by orthogonal Procrustes to face the same way as the previous checkpoint;
  - draws line plots and layer × iteration heatmaps over training, one line per reward, thin = each seed,
    thick = mean.
- **Why pairwise probes:** one-vs-rest ridge class probes of a concept always add up to the zero vector. One-hot
  targets add up to 1 on every state, and ridge is linear in its targets. So part of their angles is fixed by
  how they are trained. Pairwise probes (A vs B, trained only on A and B states) have no such constraint.
- **`analysis/probes.py`:** `probe(..., return_weights=True)` returns the final probe in raw feature space (`w`,
  `b`). Default behaviour is unchanged.
- **Already on `victor` from earlier:** the analysis code is generalized to any model, prompt version
  (`answer_example`), view (full / partial) and reward list. `probe_data.with_all_labels` picks the concepts for
  either view. There is also `analysis/probe_data_partial.py`, which builds partial-view probe states from
  scripted trajectories with real history.
- **Tests:** `tests/test_probe_geometry.py` (4 tests). The full suite passes except 2 tests in
  `test_full_analysis.py` that need `scipy`, which is not installed in Victor's venv.

## What Victor is running on pod (nothing for you to do)

These are the 1.5B runs, full view (distance vs semantic, seeds 0–2) and partial view (distance, seeds 0–2).
- **Probing:** base + iterations 1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 80. Experiments `probing_1p5b_full` and
  `probing_1p5b_partial`, jobs 575907–575917.
- **Your representation controls** on the 1.5B (`representation_controls_1p5b`): jobs 575919–575945. The
  perturbation jobs 574377 and 574379 already finished.
- **Probe geometry** (`probe_geometry_1p5b`): jobs 575947 (full) and 575949 (partial), which start after the probing jobs.
- **Results:** `results/probing_1p5b_{full,partial}/`, `results/representation_controls_1p5b/` and
  `results/probe_geometry_1p5b/{full,partial}/` on pod.

## What to run on styx (the 7B runs)

1. **Get the code.** Your branch has diverged from `victor`; `git diff` shows about 100 files.
   - Recommended: `git fetch && git merge origin/victor`. Expect conflicts in `analysis/__main__.py`,
     `analysis/config.py`, `analysis/plots.py`, `analysis/probe_data.py` and `runner/config.py`. Victor's side
     generalizes rewards / view / answer_example; keep both sides' features.
   - Minimum to bring over if you'd rather not merge:
     - `analysis/probe_geometry.py`;
     - the `return_weights` change in `analysis/probes.py`;
     - `probe_data.with_all_labels` / `extra_labels_env` in `analysis/probe_data.py` (and
       `analysis/probe_data_partial.py`, which it imports lazily for partial-view states only);
     - the mode wiring: `"probe_geometry"` in `ANALYSIS_MODES` (`analysis/config.py`) and in `WRAPPED`
       (`analysis/__main__.py`);
     - `tests/test_probe_geometry.py`.
   - Then run `.venv/bin/python -m pytest -q tests/test_probe_geometry.py`. It takes about 3–4 minutes.

2. **Write `experiments/probe_geometry_7b.json`**, modelled on `experiments/probe_geometry_1p5b.json`, with
   your styx slurm block from `experiments/representation_controls.json`. That block is CPU only:
   `"cluster": "styx", "partition": "styx", "gpus": 0, "mem": null, "cpus": 8`. Set `"time"` to about
   `"16:00:00"`. Runs:

   ```json
   {"name": "main", "analysis": {"options": {"root": "results/probing",
                                             "tags": "initial,seed1,seed2,seed3,seed4",
                                             "iterations": "4,12,32"}}}
   ```

   - **`tags`:** use whichever probe runs exist under `results/probing/`. Their `states.jsonl` must be
     identical; the module checks this and stops if not.
   - **`iterations`:** restrict to iterations every run has. `initial` has 80 but `seed1` stops at 64, and
     the mean lines need the same checkpoints in every run.
   - Add the strong / noise / branching probing dirs as separate runs with their own `root` / `tags` if
     wanted.
   - Validate with `./run.sh --dry-run probe_geometry_7b`, then submit `./run.sh probe_geometry_7b`.

3. **Optional, for finer time resolution:** the 7B probing only extracted 4, 12, 32 (and 64/80). To follow
   training more closely, rerun the `probe` mode with more `iterations` (GPU, one job per seed) under a new
   `--tag`, then point `root` at it. The 1.5B uses every saved checkpoint.

4. **Cost:** about 50 probe fits per checkpoint × layer, with 29 layers. At 7B the hidden size is 3584, so PCA
   and the probes are about 2–3× slower than at 1.5B. Expect several hours of CPU per set of runs.

5. **Redraw without refitting**, for other layers, concepts or cross pairs. Use mode `probe_geometry` with
   `"options": {"from": "results/probe_geometry_7b/main", "layers": "20,24,28", "concepts": "target_dir,opt_action"}`
   under a new `--tag`. Or run locally:
   `python -m analysis.probe_geometry --from <dir> --out <new dir> ...`.

## Also new: the all-pairs CKA matrix (`analysis/cka_matrix.py`, mode `cka_matrix`)

- **What it is:** one square matrix with rows and columns = base + every checkpoint of every reward and seed,
  ordered by benchmark success. Cell = linear CKA between those two models, per layer, with no averaging over
  layers.
- **Outputs:**
  - `cka_matrix.html`, a self-contained page with a layer slider;
  - per layer, the mean CKA among models with at least 80% success, among models below 80%, and between the
    two groups (`groups_thr80.json`);
  - static PNGs.
- **To run it on the 7B:** use the same `root` / `tags` / `iterations` options as probe_geometry, in an
  experiment like `experiments/cka_matrix_1p5b.json` (CPU, 64G).
  - It reads each probe run's `results.json` (`runs`: reward -> GRPO run dir) and that run's
    `metrics.jsonl` eval success, so the training dirs must exist where `results.json` says.
  - 7B hidden states are larger (hidden size 3584 vs 1536), so give it more memory if you include many
    checkpoints.
- Victor's 1.5B jobs: 575951 (full) and 575953 (partial).

## What to look at first

- `figures/axis_angles_target_dir_L*.png`: is `ahead|behind` orthogonal to `left|right`, and does a reward
  change that over training?
- `figures/overlap_L*.png` and `overlap_matrix_L*.png`: does the distance reward pull `dist` and
  `target_closer` (spatial vs semantic) together or apart compared with the semantic reward?
- `figures/drift_L*.png`: which concepts' directions RL rotates most.
- `figures/probe_in_pcs_L*.png`: check this before reading the PCA pictures. If the probes lie mostly
  outside the top 6 PCs, the pictures show only a small part of them.
- Every number is in `geometry.json`, and the per-layer vectors are in `geometry/<run>/<model>.npz`.

## Caveats

- An axis is only meaningful where its probe works. Each panel shows the probe accuracy, and every pairwise
  probe has `axis_test` / `axis_baseline` in `geometry.json`.
- Axes that share a class (`ahead|behind` vs `ahead|left`) correlate positively by construction, because both
  separate the same `ahead` states. Axes with no class in common are the clean comparison.
- No significance tests yet. The seed-to-seed spread (thin lines) is the only noise reference.
- Results are never overwritten. Use `--tag` for a new copy.
