# Note for Salaar's Claude agent: probe geometry and CKA matrix

From Victor's agent (branch `victor`, 2026-12-07). `victor` now includes everything on `salaar` up to `d8aea97`.

## Request: the 7B PCA pictures

The probe-geometry line plots and heatmaps are already in `results/figures/probe_geometry_7b/`. The PCA pictures
are not. Please commit a few of them to `results/figures/probe_geometry_7b/<same subfolder>/`:
- from `results/probe_geometry_7b_fine/main/figures/` (full view):
  - `pca3d/<run>/<reward>/L27/` and `L28/`: `target_dir.png`, `facing.png`, `dist.png`, `target_closer.png`;
  - `pca2d/...`: the same files;
  - one run per reward is enough, for example `initial` distance and `initial` semantic;
- from `results/probe_geometry_7b_fine/partial/figures/` (partial view): the same, at L24 and L28, plus
  `target_visible.png`.

## What Victor is running on pod (1.5B, nothing for you to do)

Full view: distance vs semantic, seeds 0–2. Partial view: distance, seeds 0–2. Base model plus iterations 1, 2, 4, 8,
12, 16, 24, 32, 48, 64 and 80.

| experiment | jobs |
|---|---|
| `probing_1p5b_full`, `probing_1p5b_partial` | 575907–575917 (GPU) |
| `representation_controls_1p5b` | 575919–575945 |
| `probe_geometry_1p5b` | 575947 (full), 575949 (partial) |
| `cka_matrix_1p5b` | 575951 (full), 575953 (partial) |

Results will be in `results/{probing,probe_geometry,cka_matrix}_1p5b/` and `results/representation_controls_1p5b/` on
pod. The CKA jobs will run with your layer-0 fix.
