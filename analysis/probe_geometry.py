"""Probe geometry: where the linear probes of each concept point, in each checkpoint's own PCA space, and how
their angles change over training (across rewards, seeds and iterations). docs/probe_geometry.md.

    python -m analysis.probe_geometry --root results/probing_1p5b_full --tags s0,s1,s2 --out DIR
    python -m analysis.probe_geometry --from DIR --out DIR2        # redraw the figures from saved numbers

Needs only the saved hidden states of "probe" runs (states.jsonl + hidden/<model>.npy, one run per training
seed, identical states across runs), so it runs on CPU. For every run (tag), model (base and every saved
<reward>_<iteration>), layer and concept:

  space   features standardised with the model's own mean / std over the probe fit rows (train + val, as in
          analysis/probes.py); every vector and angle below lives in that space
  PCA     the top --n-pcs principal directions of the model's OWN states (directions that only a trained
          model builds can show up)
  axes    the probe directions that are compared ("A|B" points from class B toward class A):
            regression       the probe vector (e.g. dist, pointing toward larger values)
            2 classes        the class probe, A|B
            >= 3 classes     one PAIRWISE probe per class pair A|B, trained only on states of class A or B
                             (target 1 for A, 0 for B). The usual one-vs-rest class probes of a concept always
                             sum to zero (one-hot targets sum to 1 and ridge is linear in its targets), which
                             fixes part of their angles; pairwise probes of different class pairs are fit on
                             different states and nothing ties their angles
          all ridge probes of analysis/probes.py (seed split, strength chosen on val, refit on train + val)
  numbers (all in the FULL standardised space, no projection)
            axis_cos   cosine between every two axes of a concept (within-concept geometry)
            drift      cosine between an axis and the same axis of the base model (same probe states; all
                       checkpoints are LoRA adapters on one base model, so they share coordinates)
            overlap    between two concepts: overlap of the subspaces their class probes span,
                       ||Q1^T Q2||_F^2 / min(rank): 1 = one contains the other, 0 = orthogonal (for two
                       single-vector concepts this is the squared cosine)
            in_pcs3/6  fraction of each axis vector's squared length inside the top-3 / top-6 PCs (how much of
                       the probe a PCA picture can show)

Figures (layers: --layers, default auto = the layer where probes work best on average + the last layer):
  pca3d/<run>/<reward>/L<layer>/<concept>.png   states colored by class + axes, top-3 PCs, one panel per checkpoint
  pca2d/...                                     same in the top-6 PCs (dims 1-2, 3-4, 5-6), plus each axis's
                                                decision boundary (probe output 0.5) where it cuts the panel
  axis_angles_<concept>_L<layer>.png    within-concept axis cosines vs iteration, one line per reward
                                        (thick = mean over runs, thin = each run)
  drift_L<layer>.png                    cosine to the base model's axis vs iteration, per concept
  overlap_L<layer>.png                  cross-concept subspace overlap vs iteration (--cross pairs)
  overlap_matrix_L<layer>.png           all concept pairs: base, last checkpoint per reward, and the change
  change_<concept>.png                  layer x iteration heatmaps: within-concept angle change and drift
  probe_in_pcs_L<layer>.png             fraction of the axes inside the top-3 / top-6 PCs vs iteration

Viewing angle: PCA axes have an arbitrary sign, and axes with similar variance can swap order, so independent
PCAs make unchanged geometry look mirrored or rotated. Each checkpoint's coordinates are therefore rotated
(orthogonal Procrustes over the shared probe states) to best match the previous checkpoint of the same chain
(base -> iteration 1 -> 2 -> ...). The rotation stays inside the checkpoint's own top-k PCs and preserves every
distance and angle there; it only fixes which way the plot faces. All chains start from the same base frame.

Saved (later plots / analyses need no refit): <out>/geometry/<run>/<model>.npz, per layer: mu, sd, center,
pcs (k x H), pc_var, coords (N x k states in the PCs); per concept: w_<c> (H x K class probes), ax_<c> (H x A axis
vectors), ax0_<c> (axis probe output at the data center), axtest_<c>, axbase_<c>, test_<c>, baseline_<c>,
alpha_<c>. <out>/geometry/labels.json, <out>/geometry.json (all numbers above).
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import time

import numpy as np

from analysis import probe_data
from analysis.probes import probe, seed_split
from runner.config import parse_seeds

# axes drawn in the PCA pictures for concepts with more than 3 axes (all axes enter the numbers)
DRAW = {"target_dir": ["ahead|behind", "left|right"],
        "opt_action": ["TURN_LEFT|TURN_RIGHT", "MOVE_FORWARD|PICKUP"],
        "facing": ["east|west", "north|south"],
        "target_color": ["red|green", "blue|purple", "yellow|grey"]}
# cross-concept pairs drawn as lines (the overlap matrix shows every pair); missing concepts are skipped
CROSS = ["dist~target_closer", "dist~opt_action", "target_closer~opt_action", "target_dir~opt_action",
         "front_match~opt_action", "target_dir~facing", "target_visible~dist", "target_memory~target_side",
         "target_side~target_dir"]
MIN_ROWS = 5  # a probe needs at least this many rows in each of train / val / test


# ---------------------------------------------------------------- models and axes
def models_of(source: str, iterations: str = "all") -> list[str]:
    """base first, then <reward>_<it> sorted by reward (distance first) and iteration."""
    names = [os.path.basename(f)[:-4] for f in glob.glob(os.path.join(source, "hidden", "*.npy"))]
    keep_its = None if iterations == "all" else set(parse_seeds(iterations))
    trained = [n for n in names if "_" in n and (keep_its is None or int(n.split("_")[1]) in keep_its)]
    trained.sort(key=lambda n: (n.split("_")[0] != "distance", n.split("_")[0], int(n.split("_")[1])))
    return (["base"] if "base" in names else []) + trained


def chains(models: list[str]) -> dict[str, list[str]]:
    """reward -> [base, <reward>_<it1>, <reward>_<it2>, ...]"""
    out: dict[str, list[str]] = {}
    for m in models:
        if m != "base":
            out.setdefault(m.split("_")[0], ["base"]).append(m)
    return out


def iteration_of(model: str) -> int:
    return 0 if model == "base" else int(model.split("_")[1])


def axes_of(concept: str, meta: dict) -> list[str]:
    if meta["kind"] == "regression":
        return [concept]
    cl = meta["classes"]
    if len(cl) == 2:
        return [f"{cl[0]}|{cl[1]}"]
    return [f"{a}|{b}" for a, b in itertools.combinations(cl, 2)]


def drawn_axes(concept: str, axes: list[str]) -> list[str]:
    if len(axes) <= 3:
        return axes
    return [a for a in DRAW.get(concept, axes[:3]) if a in axes]


# ---------------------------------------------------------------- numbers
def _enough(train, val, test, y=None) -> bool:
    ok = min(train.sum(), val.sum(), test.sum()) >= MIN_ROWS
    return ok and (y is None or len(set(np.asarray(y, dtype=object)[train | val])) > 1)


def fit_model(h: np.ndarray, states: list[dict], concepts: dict, splits, n_pcs: int, device: str) -> dict:
    """h: (N, layers, H). Returns the arrays of the module doc."""
    import torch

    train, val, test = splits
    fit = train | val
    n, n_layers, H = h.shape
    out = {"mu": np.zeros((n_layers, H), np.float32), "sd": np.zeros((n_layers, H), np.float32),
           "center": np.zeros((n_layers, H), np.float32), "pcs": np.zeros((n_layers, n_pcs, H), np.float32),
           "pc_var": np.zeros((n_layers, n_pcs), np.float32), "coords": np.zeros((n_layers, n, n_pcs), np.float32)}
    labels = {c: np.array([s[c] for s in states], dtype=object) for c in concepts}
    for c, meta in concepts.items():
        K = 1 if meta["kind"] == "regression" else len(meta["classes"])
        A = len(axes_of(c, meta))
        out[f"w_{c}"] = np.zeros((n_layers, H, K), np.float32)
        out[f"ax_{c}"] = np.zeros((n_layers, H, A), np.float32)
        for k, shape in (("test", n_layers), ("baseline", n_layers), ("alpha", n_layers),
                         ("ax0", (n_layers, A)), ("axtest", (n_layers, A)), ("axbase", (n_layers, A))):
            out[f"{k}_{c}"] = np.full(shape, np.nan, np.float32)
    for layer in range(n_layers):
        X = np.asarray(h[:, layer], dtype=np.float32)
        if not X.any():
            continue  # layer not extracted (all zeros, analysis/full/geometry_inputs.py): its numbers stay NaN
        mu, sd = X[fit].mean(0), np.maximum(X[fit].std(0), 1e-6)
        Z = torch.tensor((X - mu) / sd, device=device)
        center = Z.mean(0)
        Zc = Z - center
        evals, evecs = torch.linalg.eigh(Zc.T @ Zc)  # ascending
        pcs = evecs[:, -n_pcs:].flip(1).T            # (k, H), largest first
        out["mu"][layer], out["sd"][layer], out["center"][layer] = mu, sd, center.cpu().numpy()
        out["pcs"][layer] = pcs.cpu().numpy()
        out["pc_var"][layer] = (evals[-n_pcs:].flip(0) / evals.clamp(min=0).sum()).cpu().numpy()
        out["coords"][layer] = (Zc @ pcs.T).cpu().numpy()
        x_center = mu + out["center"][layer] * sd    # the data center in raw coordinates

        def run(rows, y, kind, classes):
            r = probe(X[rows], list(y), kind, classes, train[rows], val[rows], test[rows], device=device,
                      return_weights=True)
            return r, r["w"] * sd[:, None], x_center @ r["w"] + r["b"]  # raw probe -> standardised space

        for c, meta in concepts.items():
            lab = labels[c]
            keep = np.array([v is not None for v in lab])
            if not _enough(train[keep], val[keep], test[keep], lab[keep]):
                continue
            r, w, out0 = run(keep, lab[keep], meta["kind"], meta.get("classes"))
            out[f"w_{c}"][layer] = w
            out[f"test_{c}"][layer], out[f"baseline_{c}"][layer], out[f"alpha_{c}"][layer] = \
                r["test"], r["baseline"], r["alpha"]
            if meta["kind"] == "regression" or len(meta["classes"]) == 2:
                out[f"ax_{c}"][layer][:, 0] = w[:, 0]
                out[f"ax0_{c}"][layer][0] = out0[0]
                out[f"axtest_{c}"][layer][0], out[f"axbase_{c}"][layer][0] = r["test"], r["baseline"]
                continue
            for j, (a, b) in enumerate(itertools.combinations(meta["classes"], 2)):
                rows = np.array([v in (a, b) for v in lab])
                if not _enough(train[rows], val[rows], test[rows], lab[rows]):
                    continue
                r, w, out0 = run(rows, lab[rows], "classification", [a, b])
                out[f"ax_{c}"][layer][:, j] = w[:, 0]
                out[f"ax0_{c}"][layer][j] = out0[0]
                out[f"axtest_{c}"][layer][j], out[f"axbase_{c}"][layer][j] = r["test"], r["baseline"]
    return out


def _unit(W: np.ndarray, axis: int) -> np.ndarray:
    return W / np.maximum(np.linalg.norm(W, axis=axis, keepdims=True), 1e-12)


def _basis(W: np.ndarray, kind: str) -> np.ndarray:
    """Orthonormal basis (H, r) of the span of a concept's class probes (rank K-1: they sum to zero)."""
    if not np.any(W):
        return np.zeros((W.shape[0], 0))
    if kind == "regression" or W.shape[1] <= 2:
        return _unit(W[:, :1], 0)
    U, S, _ = np.linalg.svd(W, full_matrices=False)
    return U[:, :W.shape[1] - 1]


def _r(x):
    return np.round(np.asarray(x, dtype=np.float64), 4).tolist()  # NaN = no probe (too few rows)


def summarize(arrs: dict, base: dict, concepts: dict) -> dict:
    """JSON-ready numbers of one model (base: the base model's arrays, for drift)."""
    res = {"concepts": {}, "overlap": {}}
    pcs = arrs["pcs"]
    n_layers = pcs.shape[0]
    for c in concepts:
        U = _unit(arrs[f"ax_{c}"], 1)                                  # (L, H, A)
        Ub = _unit(base[f"ax_{c}"], 1)
        missing = ~np.any(arrs[f"ax_{c}"], axis=1)                     # (L, A) axes without a probe
        cos = np.einsum("lha,lhb->lab", U, U)
        drift = np.einsum("lha,lha->la", U, Ub)
        proj = np.einsum("lph,lha->lpa", pcs, U) ** 2
        in3, in6 = proj[:, :3].sum(1), proj[:, :6].sum(1)
        for x in (drift, in3, in6):
            x[missing] = np.nan
        cos[missing[:, :, None] | missing[:, None, :]] = np.nan
        res["concepts"][c] = {"test": _r(arrs[f"test_{c}"]), "baseline": _r(arrs[f"baseline_{c}"]),
                              "axis_test": _r(arrs[f"axtest_{c}"]), "axis_baseline": _r(arrs[f"axbase_{c}"]),
                              "axis_cos": _r(cos), "drift": _r(drift), "in_pcs3": _r(in3), "in_pcs6": _r(in6)}
    for c1, c2 in itertools.combinations(concepts, 2):
        vals = []
        for layer in range(n_layers):
            Q1 = _basis(arrs[f"w_{c1}"][layer], concepts[c1]["kind"])
            Q2 = _basis(arrs[f"w_{c2}"][layer], concepts[c2]["kind"])
            r = min(Q1.shape[1], Q2.shape[1])
            vals.append(float(((Q1.T @ Q2) ** 2).sum()) / r if r else np.nan)
        res["overlap"][f"{c1}~{c2}"] = _r(vals)
    return res


def gain(entry: dict, meta: dict) -> np.ndarray:
    """Probe score per layer on a 0 (trivial baseline) .. 1 (perfect) scale."""
    t = np.array(entry["test"], dtype=float)
    b = np.array(entry["baseline"], dtype=float)
    return t if meta["kind"] == "regression" else (t - b) / np.maximum(1 - b, 1e-6)


def compute(root: str, tags: list[str], out: str, concepts_opt: str, iterations: str, n_pcs: int,
            device: str) -> str:
    out_json = os.path.join(out, "geometry.json")
    if os.path.exists(out_json):
        raise SystemExit(f"{out_json} exists; results are never overwritten")
    t0 = time.time()
    first = os.path.join(root, tags[0], "states.jsonl")
    for tag in tags[1:]:
        if open(first).read() != open(os.path.join(root, tag, "states.jsonl")).read():
            raise SystemExit(f"probe states differ between {tags[0]} and {tag}; the runs must share their inputs")
    states, concepts = probe_data.with_all_labels(probe_data.load(first))
    if concepts_opt != "all":
        wanted = concepts_opt.split(",")
        unknown = [c for c in wanted if c not in concepts]
        if unknown:
            raise SystemExit(f"unknown concepts {unknown}; available: {list(concepts)}")
        concepts = {c: concepts[c] for c in wanted}
    concepts = {c: {**m, "axes": axes_of(c, m)} for c, m in concepts.items()}
    splits = seed_split(np.array([s["seed"] for s in states]))
    geo = os.path.join(out, "geometry")
    os.makedirs(geo, exist_ok=True)
    json.dump({c: [s[c] for s in states] for c in concepts}, open(os.path.join(geo, "labels.json"), "w"))

    res = {"root": root, "tags": tags, "n_states": len(states), "n_pcs": n_pcs, "concepts": concepts,
           "models": {}, "data": {}}
    for tag in tags:
        src = os.path.join(root, tag)
        models = models_of(src, iterations)
        if "base" not in models:
            raise SystemExit(f"{src}/hidden has no base.npy")
        res["models"][tag], res["data"][tag] = models, {}
        os.makedirs(os.path.join(geo, tag), exist_ok=True)
        base = None
        for m in models:
            h = np.load(os.path.join(src, "hidden", f"{m}.npy"))
            if h.shape[0] != len(states):
                raise SystemExit(f"{src}/hidden/{m}.npy has {h.shape[0]} rows, states.jsonl {len(states)}")
            arrs = fit_model(h, states, concepts, splits, n_pcs, device)
            np.savez(os.path.join(geo, tag, f"{m}.npz"), **arrs)
            base = arrs if m == "base" else base
            res["data"][tag][m] = summarize(arrs, base, concepts)
            res["n_layers"] = int(h.shape[1])
            print(f"{tag} {m}: {len(concepts)} concepts x {h.shape[1]} layers ({time.time() - t0:.0f}s)", flush=True)
    per_layer = np.nanmean([gain(res["data"][t][m]["concepts"][c], concepts[c])
                            for t in tags for m in res["models"][t] for c in concepts], axis=0)
    res["mean_probe_gain_by_layer"] = _r(per_layer)
    res["auto_layers"] = sorted({int(np.nanargmax(per_layer)), res["n_layers"] - 1})
    res["seconds"] = time.time() - t0
    json.dump(res, open(out_json, "w"))
    print(f"wrote {out_json}; auto layers {res['auto_layers']}", flush=True)
    return out_json


# ---------------------------------------------------------------- alignment
def procrustes(Y: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Orthogonal R (k x k) minimising ||Y R - ref|| (rotation and/or reflection, no scaling)."""
    U, _, Vt = np.linalg.svd(Y.T @ ref)
    return U @ Vt


def aligned_chain(geo: str, tag: str, chain: list[str], layer: int, k: int) -> dict:
    """model -> (coords (N, k), R (k, k), arrays), every checkpoint rotated onto the previous one."""
    out, prev = {}, None
    for m in chain:
        a = np.load(os.path.join(geo, tag, f"{m}.npz"))
        Y = a["coords"][layer][:, :k]
        R = np.eye(k) if prev is None else procrustes(Y, prev)
        prev = Y @ R
        out[m] = (prev, R, a)
    return out


def projected_axes(a, concept: str, layer: int, R: np.ndarray, k: int, unit: bool = True) -> np.ndarray:
    """Axis vectors projected into the (rotated) top-k PCs: (A, k). unit=True: unit vectors first, so the
    length says how much of the axis lies in that space (1 = entirely)."""
    W = a[f"ax_{concept}"][layer]                                     # (H, A)
    if unit:
        W = _unit(W, 0)
    return (a["pcs"][layer][:k] @ W).T @ R


# ---------------------------------------------------------------- figures
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _class_colors(meta: dict) -> dict | None:
    if meta["kind"] == "regression":
        return None
    cmap = _plt().get_cmap("tab10")
    return {cl: cmap(i % 10) for i, cl in enumerate(meta["classes"])}


def _short(m: str) -> str:
    return "base" if m == "base" else f"it {iteration_of(m)}"


AXIS_COLORS = ("#222222", "#8c564b", "#17becf")


def pca_figures(res: dict, geo: str, out: str, layers: list[int], concepts: list[str], n_points: int) -> list[str]:
    plt = _plt()
    labels = json.load(open(os.path.join(geo, "labels.json")))
    paths = []
    for tag in res["tags"]:
        for reward, chain in chains(res["models"][tag]).items():
            for layer in layers:
                ch3 = aligned_chain(geo, tag, chain, layer, 3)
                ch6 = aligned_chain(geo, tag, chain, layer, 6) if res["n_pcs"] >= 6 else None
                for c in concepts:
                    meta = res["concepts"][c]
                    lab = labels[c]
                    rows = np.flatnonzero([v is not None for v in lab])
                    show = np.random.default_rng(0).choice(rows, min(n_points, len(rows)), replace=False)
                    colors = _class_colors(meta)
                    axes = meta["axes"]
                    draw = [axes.index(x) for x in drawn_axes(c, axes)]
                    ctx = {"c": c, "meta": meta, "layer": layer, "lab": lab, "rows": rows, "show": show,
                           "colors": colors, "axes": axes, "draw": draw,
                           "desc": f"{c} | run {tag} | {reward} | layer {layer}"}
                    for name, ch, fn in (("pca3d", ch3, _pca3d), ("pca2d", ch6, _pca2d)):
                        if ch is None:
                            continue
                        d = os.path.join(out, name, tag, reward, f"L{layer:02d}")
                        os.makedirs(d, exist_ok=True)
                        paths.append(fn(plt, ch, chain, ctx, os.path.join(d, f"{c}.png")))
    return paths


def _scatter(ax, Y, ctx, dims):
    show, lab, colors = ctx["show"], ctx["lab"], ctx["colors"]
    pts = [Y[show, d] for d in dims]
    if colors is None:
        ax.scatter(*pts, c=np.array([lab[i] for i in show], dtype=float), cmap="viridis", s=4, alpha=0.4)
        return
    ax.scatter(*pts, c=[colors[lab[i]] for i in show], s=4, alpha=0.35)
    for cl in ctx["meta"]["classes"]:
        idx = [i for i in ctx["rows"] if lab[i] == cl]
        if idx:
            cen = Y[idx].mean(0)
            ax.scatter(*[cen[d] for d in dims], c=[colors[cl]], s=60, edgecolors="k", linewidths=0.8)


def _axis_ends(name: str):
    return name.split("|") if "|" in name else (f"{name} +", "")


def _limits(ch, chain, show):
    allY = np.concatenate([ch[m][0][show] for m in chain])
    lim = np.percentile(np.abs(allY), 99, axis=0) * 1.15
    scale = 0.8 * float(lim.min())
    return lim, scale


def _legend(fig, ctx):
    if ctx["colors"] is not None:
        from matplotlib.lines import Line2D

        cl = ctx["meta"]["classes"]
        fig.legend([Line2D([], [], marker="o", ls="", color=ctx["colors"][x]) for x in cl], cl, loc="upper right",
                   fontsize=9)


def _pca3d(plt, ch, chain, ctx, path):
    c, layer, axes = ctx["c"], ctx["layer"], ctx["axes"]
    cols = 4
    nrow = -(-len(chain) // cols)
    fig = plt.figure(figsize=(4.6 * cols, 4.5 * nrow))
    lim, scale = _limits(ch, chain, ctx["show"])
    for i, m in enumerate(chain):
        Y, R, a = ch[m]
        ax = fig.add_subplot(nrow, cols, i + 1, projection="3d")
        _scatter(ax, Y, ctx, (0, 1, 2))
        P = projected_axes(a, c, layer, R, 3)
        info = []
        for n, j in enumerate(ctx["draw"]):
            head, tail = _axis_ends(axes[j])
            col = AXIS_COLORS[n % len(AXIS_COLORS)]
            v = P[j] * scale
            ax.plot(*[[-v[d], v[d]] for d in range(3)], color=col, lw=1.6)
            ax.quiver(0, 0, 0, *v, color=col, lw=2.2, arrow_length_ratio=0.15)
            ax.text(*(v * 1.12), head, fontsize=7, color=col)
            if tail:
                ax.text(*(-v * 1.12), tail, fontsize=7, color=col)
            info.append(f"{axes[j]} {np.linalg.norm(P[j]):.2f}")
        acc = a[f"test_{c}"][layer]
        ax.set_title(f"{_short(m)}  top-3 var {a['pc_var'][layer][:3].sum():.0%}  "
                     f"{'R²' if ctx['meta']['kind'] == 'regression' else 'acc'} {acc:.2f}\n"
                     f"in 3D: {', '.join(info)}", fontsize=7)
        ax.set_xlim(-lim[0], lim[0]), ax.set_ylim(-lim[1], lim[1]), ax.set_zlim(-lim[2], lim[2])
        for setter, d in ((ax.set_xlabel, 1), (ax.set_ylabel, 2), (ax.set_zlabel, 3)):
            setter(f"dim {d}", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.view_init(elev=20, azim=-60)
    _legend(fig, ctx)
    fig.suptitle(f"{ctx['desc']}: states and probe axes in each checkpoint's top-3 PCs (rotated to match the previous "
                 f"checkpoint)\naxis 'A|B' points from B to A; 'in 3D' = length of the unit axis inside the 3 PCs "
                 f"(1 = the probe lies entirely in the plotted space)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _pca2d(plt, ch, chain, ctx, path):
    c, layer, axes = ctx["c"], ctx["layer"], ctx["axes"]
    fig, grid = plt.subplots(len(chain), 3, figsize=(11.5, 3.4 * len(chain)), squeeze=False)
    lim, scale = _limits(ch, chain, ctx["show"])
    for i, m in enumerate(chain):
        Y, R, a = ch[m]
        P = projected_axes(a, c, layer, R, 6)
        Praw = projected_axes(a, c, layer, R, 6, unit=False)  # output gradient inside the panel plane
        for p, (x, y) in enumerate(((0, 1), (2, 3), (4, 5))):
            ax = grid[i, p]
            _scatter(ax, Y, ctx, (x, y))
            for n, j in enumerate(ctx["draw"]):
                col = AXIS_COLORS[n % len(AXIS_COLORS)]
                head, tail = _axis_ends(axes[j])
                v = P[j][[x, y]] * scale
                ax.annotate("", xy=tuple(v), xytext=tuple(-v), arrowprops={"arrowstyle": "->", "color": col, "lw": 2})
                ax.text(*(v * 1.1), head, fontsize=7, color=col)
                if tail:
                    ax.text(*(-v * 1.1), tail, fontsize=7, color=col)
                # decision boundary (output 0.5) of a classification axis, inside this panel's plane
                g, out0 = Praw[j][[x, y]], float(a[f"ax0_{c}"][layer][j])
                if "|" in axes[j] and np.isfinite(out0) and np.linalg.norm(g) > 1e-9:
                    t = np.linspace(-3, 3, 50) * max(lim[x], lim[y])
                    nvec = g / np.linalg.norm(g)
                    base_pt = nvec * (0.5 - out0) / np.linalg.norm(g)
                    line = base_pt[None] + t[:, None] * np.array([-nvec[1], nvec[0]])[None]
                    ax.plot(line[:, 0], line[:, 1], ls="--", lw=1, color=col)
            ax.set_xlim(-lim[x], lim[x]), ax.set_ylim(-lim[y], lim[y])
            ax.set_xlabel(f"dim {x + 1}", fontsize=8), ax.set_ylabel(f"dim {y + 1}", fontsize=8)
            ax.tick_params(labelsize=6)
            if p == 0:
                ax.set_title(f"{_short(m)}  (top-6 var {a['pc_var'][layer][:6].sum():.0%}, "
                             f"{'R²' if ctx['meta']['kind'] == 'regression' else 'acc'} "
                             f"{float(a[f'test_{c}'][layer]):.2f})", fontsize=9, loc="left")
    _legend(fig, ctx)
    fig.suptitle(f"{ctx['desc']}\nstates + probe axes ('A|B' points from B to A) in each checkpoint's top-6 PCs,\n"
                 f"rotated to match the previous checkpoint; dashed = decision boundary (output 0.5) in the panel's plane",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 0.92, 1 - 0.5 / len(chain) / 3.4 - 0.01))
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


class _Lines:
    """Shared x axis (base + every iteration) and per-reward line drawing (thin = run, thick = mean)."""

    def __init__(self, res):
        self.res = res
        self.its = sorted({iteration_of(m) for t in res["tags"] for m in res["models"][t]})
        self.x = {it: i for i, it in enumerate(self.its)}
        self.ticks = ["base" if it == 0 else str(it) for it in self.its]
        self.rewards = sorted({m.split("_")[0] for t in res["tags"] for m in res["models"][t] if m != "base"},
                              key=lambda r: (r != "distance", r))

    def draw(self, ax, value, label_runs=True):
        """value(tag, model) -> float (nan allowed)."""
        from analysis.plots import color

        for reward in self.rewards:
            ys, xs = [], None
            for tag in self.res["tags"]:
                ch = chains(self.res["models"][tag]).get(reward, [])
                xs = [self.x[iteration_of(m)] for m in ch]
                y = [value(tag, m) for m in ch]
                ax.plot(xs, y, color=color(reward), lw=0.8, alpha=0.45)
                ys.append(y)
            if ys and len({len(y) for y in ys}) == 1:
                ax.plot(xs, np.nanmean(ys, axis=0), color=color(reward), lw=2.4,
                        label=f"{reward} (mean of {len(ys)} runs)" if label_runs else reward)
        ax.set_xticks(range(len(self.its)), self.ticks, fontsize=7)
        ax.grid(alpha=0.3)


def _panels(n, cols=3, w=4.8, h=3.3):
    plt = _plt()
    cols = max(1, min(cols, n))
    nrow = -(-n // cols)
    fig, axes = plt.subplots(nrow, cols, figsize=(w * cols, h * nrow), squeeze=False, sharex=True)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    return fig, axes


def _save(fig, path, **kw):
    fig.savefig(path, dpi=120, **kw)
    _plt().close(fig)
    return path


def line_figures(res: dict, out: str, layers: list[int], concepts: list[str], cross: list[str]) -> list[str]:
    L = _Lines(res)
    D = res["data"]
    paths = []

    def cval(c, key, layer, *idx):
        def f(tag, m):
            v = D[tag][m]["concepts"][c][key][layer]
            for i in idx:
                v = v[i]
            return np.nan if v is None else float(np.nanmean(v))
        return f

    # within-concept: angles between the axes of a concept
    for c in concepts:
        axes = res["concepts"][c]["axes"]
        if len(axes) < 2:
            continue
        shown = axes if len(axes) <= 6 else drawn_axes(c, axes)
        combos = [(axes.index(a), axes.index(b)) for a, b in itertools.combinations(shown, 2)]
        for layer in layers:
            fig, grid = _panels(len(combos))
            for ax, (i, j) in zip(grid.flat, combos):
                L.draw(ax, cval(c, "axis_cos", layer, i, j))
                ax.axhline(0, color="k", lw=0.6)
                ax.set_title(f"{axes[i]}  vs  {axes[j]}", fontsize=9)
                ax.set_ylabel("cosine", fontsize=8)
            grid.flat[0].legend(fontsize=7)
            acc = [f"{r} {np.nanmean([D[t][chains(res['models'][t])[r][-1]]['concepts'][c]['test'][layer] for t in res['tags']]):.2f}"
                   for r in L.rewards]
            base_acc = np.nanmean([D[t]["base"]["concepts"][c]["test"][layer] for t in res["tags"]])
            fig.suptitle(f"{c}, layer {layer}: cosine between pairwise probe axes over training (full space; 'A|B' "
                         f"points from B to A)\nprobe accuracy: base {base_acc:.2f}, last checkpoint {', '.join(acc)}",
                         fontsize=10)
            fig.tight_layout()
            paths.append(_save(fig, os.path.join(out, f"axis_angles_{c}_L{layer:02d}.png")))

    # drift from base, per concept (mean over its axes)
    for layer in layers:
        fig, grid = _panels(len(concepts))
        for ax, c in zip(grid.flat, concepts):
            L.draw(ax, cval(c, "drift", layer))
            ax.set_title(c, fontsize=10)
            ax.set_ylabel("cos to base axis", fontsize=8)
        grid.flat[0].legend(fontsize=7)
        fig.suptitle(f"Layer {layer}: how far each concept's probe axes rotated from the base model's "
                     f"(cosine, mean over the concept's axes; 1 = unchanged)", fontsize=10)
        fig.tight_layout()
        paths.append(_save(fig, os.path.join(out, f"drift_L{layer:02d}.png")))

    # cross-concept subspace overlap
    pairs = [p for p in cross if all(c in concepts for c in p.split("~"))]
    keys = next(iter(D[res["tags"][0]].values()))["overlap"]
    pairs = [p if p in keys else "~".join(reversed(p.split("~"))) for p in pairs]
    pairs = [p for p in pairs if p in keys]
    for layer in layers:
        if pairs:
            fig, grid = _panels(len(pairs))
            for ax, p in zip(grid.flat, pairs):
                L.draw(ax, lambda tag, m, p=p: D[tag][m]["overlap"][p][layer])
                ax.set_title(p.replace("~", "  ~  "), fontsize=10)
                ax.set_ylabel("subspace overlap", fontsize=8)
                ax.set_ylim(0, None)
            grid.flat[0].legend(fontsize=7)
            fig.suptitle(f"Layer {layer}: overlap between the class-probe subspaces of two concepts "
                         f"(1 = same direction(s), 0 = orthogonal)", fontsize=10)
            fig.tight_layout()
            paths.append(_save(fig, os.path.join(out, f"overlap_L{layer:02d}.png")))
        if len(concepts) >= 2:
            paths.append(_overlap_matrix(res, L, concepts, layer, out))

    # layer x iteration heatmaps
    for c in concepts:
        paths.append(_change_heatmap(res, L, c, out))

    # how much of each axis a PCA picture can show
    for layer in layers:
        fig, grid = _panels(len(concepts))
        for ax, c in zip(grid.flat, concepts):
            L.draw(ax, cval(c, "in_pcs6", layer))
            ax.set_title(c, fontsize=10)
            ax.set_ylim(0, None)
        grid.flat[0].legend(fontsize=7)
        fig.suptitle(f"Layer {layer}: fraction of the probe axes' squared length inside the model's top-6 PCs "
                     f"(mean over axes; the 3D pictures show the top 3)", fontsize=10)
        fig.tight_layout()
        paths.append(_save(fig, os.path.join(out, f"probe_in_pcs_L{layer:02d}.png")))
    return paths


def _overlap_matrix(res, L, concepts, layer, out):
    plt = _plt()
    D = res["data"]
    n = len(concepts)

    def matrix(model_of):
        M = np.full((n, n), np.nan)
        for i, j in itertools.permutations(range(n), 2):
            key = f"{concepts[i]}~{concepts[j]}"
            key = key if key in D[res["tags"][0]]["base"]["overlap"] else f"{concepts[j]}~{concepts[i]}"
            vals = [D[t][model_of(t)]["overlap"][key][layer] for t in res["tags"] if model_of(t)]
            M[i, j] = np.nanmean([np.nan if v is None else v for v in vals])
        return M

    mats = [("base", matrix(lambda t: "base"))]
    for r in L.rewards:
        mats.append((f"{r} last", matrix(lambda t, r=r: chains(res["models"][t])[r][-1])))
    for r in L.rewards:
        mats.append((f"{r} last - base", mats[1 + L.rewards.index(r)][1] - mats[0][1]))
    fig, grid = plt.subplots(1, len(mats), figsize=(4.6 * len(mats), 4.6), squeeze=False)
    dmax = max([np.nanmax(np.abs(m)) for name, m in mats if "-" in name] + [1e-6])
    for ax, (name, M) in zip(grid[0], mats):
        diff = "-" in name
        im = ax.imshow(M, cmap="RdBu_r" if diff else "viridis", vmin=-dmax if diff else 0, vmax=dmax if diff else 1)
        ax.set_xticks(range(n), concepts, rotation=90, fontsize=7)
        ax.set_yticks(range(n), concepts, fontsize=7)
        ax.set_title(name, fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f"Layer {layer}: subspace overlap between every two concepts' class probes (mean over runs)",
                 fontsize=10)
    fig.tight_layout()
    return _save(fig, os.path.join(out, f"overlap_matrix_L{layer:02d}.png"))


def _change_heatmap(res, L, c, out):
    plt = _plt()
    D = res["data"]
    n_layers = res["n_layers"]
    axes = res["concepts"][c]["axes"]
    rows = (["within-concept angle change\nmean |cos - cos at base|"] if len(axes) >= 2 else []) + \
           ["drift from base\n1 - cos to base axis"]
    iu = np.triu_indices(len(axes), 1)
    grids = {}
    for r in L.rewards:
        for row in rows:
            g = np.full((n_layers, len(L.its)), np.nan)
            for j, it in enumerate(L.its):
                vals = []
                for t in res["tags"]:
                    m = "base" if it == 0 else f"{r}_{it}"
                    if m not in D[t]:
                        continue
                    e, b = D[t][m]["concepts"][c], D[t]["base"]["concepts"][c]
                    if row.startswith("within"):
                        cos = np.array(e["axis_cos"], dtype=float)[:, iu[0], iu[1]]
                        cb = np.array(b["axis_cos"], dtype=float)[:, iu[0], iu[1]]
                        vals.append(np.nanmean(np.abs(cos - cb), axis=1))
                    else:
                        vals.append(1 - np.nanmean(np.array(e["drift"], dtype=float), axis=1))
                if vals:
                    g[:, j] = np.nanmean(vals, axis=0)
            grids[(r, row)] = g
    fig, grid = plt.subplots(len(rows), len(L.rewards), figsize=(4.6 * len(L.rewards) + 1.2, 4.4 * len(rows)),
                             squeeze=False, layout="constrained")
    for i, row in enumerate(rows):
        vmax = np.nanmax([np.nanmax(grids[(r, row)]) for r in L.rewards] + [1e-6])
        for j, r in enumerate(L.rewards):
            ax = grid[i, j]
            im = ax.imshow(grids[(r, row)], aspect="auto", origin="lower", cmap="magma", vmin=0, vmax=vmax)
            ax.set_xticks(range(len(L.its)), L.ticks, fontsize=7, rotation=45)
            ax.set_title(f"{r}: {row.splitlines()[0]}", fontsize=9)
            ax.set_xlabel("iteration", fontsize=8)
            ax.set_ylabel("layer", fontsize=8)
            ax.yaxis.get_major_locator().set_params(integer=True)
        fig.colorbar(im, ax=grid[i].tolist(), label=row.splitlines()[1])
    fig.suptitle(f"{c}: change of the probe geometry vs the base model, by layer and iteration (mean over runs)",
                 fontsize=10)
    return _save(fig, os.path.join(out, f"change_{c}.png"), bbox_inches="tight")


def figures(geo_dir: str, out: str, layers_opt: str, concepts_opt: str, cross_opt: str, n_points: int) -> list[str]:
    res = json.load(open(os.path.join(geo_dir, "geometry.json")))
    layers = res["auto_layers"] if layers_opt == "auto" else [int(x) for x in parse_seeds(layers_opt)]
    concepts = list(res["concepts"]) if concepts_opt == "all" else concepts_opt.split(",")
    cross = CROSS if cross_opt == "default" else cross_opt.split(",")
    fig_dir = os.path.join(out, "figures")
    if os.path.exists(fig_dir):
        raise SystemExit(f"{fig_dir} exists; results are never overwritten")
    os.makedirs(fig_dir)
    paths = line_figures(res, fig_dir, layers, concepts, cross)
    paths += pca_figures(res, os.path.join(geo_dir, "geometry"), fig_dir, layers, concepts, n_points)
    print(f"{len(paths)} figures in {fig_dir} (layers {layers})", flush=True)
    return paths


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m analysis.probe_geometry", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="results/probing_1p5b_full", help="directory holding the probe runs")
    p.add_argument("--tags", default="s0,s1,s2", help="probe runs under --root (one per training seed)")
    p.add_argument("--from", dest="source", default=None,
                   help="redraw figures from an earlier probe_geometry output (no refit)")
    p.add_argument("--concepts", default="all", help="comma-separated concepts (default: every labelled concept)")
    p.add_argument("--iterations", default="all", help="checkpoint iterations to include (default: every saved one)")
    p.add_argument("--layers", default="auto", help="layers to draw (auto = best probe layer + last); the numbers "
                                                     "are computed for every layer")
    p.add_argument("--cross", default="default", help="cross-concept pairs drawn as lines, e.g. "
                                                       "'dist~target_closer,dist~opt_action' (default: CROSS)")
    p.add_argument("--n-pcs", type=int, default=6)
    p.add_argument("--points", type=int, default=600, help="states drawn per panel")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.n_pcs < 3:
        raise SystemExit("--n-pcs must be >= 3")
    os.makedirs(a.out, exist_ok=True)
    geo_dir = a.source
    if geo_dir is None:
        compute(a.root, a.tags.split(","), a.out, a.concepts, a.iterations, a.n_pcs, a.device)
        geo_dir = a.out
    figures(geo_dir, a.out, a.layers, a.concepts, a.cross, a.points)


if __name__ == "__main__":
    main()
