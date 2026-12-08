"""All-pairs CKA matrix: linear CKA between EVERY two models (base and every checkpoint of every reward and seed),
per layer, with an interactive page to scrub through the layers. Analysis mode "cka_matrix".

    python -m analysis.cka_matrix --root results/probing_1p5b_full --tags s0,s1,s2 --out DIR
    python -m analysis.cka_matrix --from DIR --out DIR2          # redraw from saved numbers

Reads the hidden states of "probe" runs (states.jsonl + hidden/<model>.npy, one run per training seed; the probe
states must be identical across runs, which is checked) and each run's results.json, which names the GRPO run
directory of every reward; the benchmark success of a checkpoint is the greedy eval success rate that training
logged at that iteration (<train run>/metrics.jsonl, 50 unseen rooms). The base model is the same in every run,
so it appears once; its success is the mean of the runs' iteration-0 evals.

Writes:
  cka_matrix.json   models (tag, reward, seed, iteration, success, label) and cka[layer][i][j]
  cka_matrix.html   self-contained page: one square matrix (rows = columns = models), a slider over the layers,
                    ordering by benchmark success, by iteration, or grouped (reward -> seed -> iteration), hover readout of
                    every cell, red -> blue colour scale (fixed 0-1, or from the lowest value up), CSV export
  cka_matrix_L<layer>.png   static versions for a few layers (ordered by success)
  groups_thr<T>.json / .png per layer, the mean CKA over pairs of DIFFERENT models: both >= T% success, both < T%,
                    and one of each (--threshold, default 80; the page recomputes it for any threshold)
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from analysis.probe_geometry import iteration_of, models_of


def _success(train_dir: str) -> dict[int, float]:
    out = {}
    for line in open(os.path.join(train_dir, "metrics.jsonl")):
        r = json.loads(line)
        if r.get("eval"):
            out[int(r["iteration"])] = float(r["eval"]["success_rate"])
    return out


def model_table(root: str, tags: list[str], iterations: str = "all") -> list[dict]:
    """One entry per model: base once, then every <reward>_<it> of every run (tag)."""
    rows, base_success = [], []
    for tag in tags:
        res = json.load(open(os.path.join(root, tag, "results.json")))
        runs = res["runs"]
        succ = {r: _success(d) for r, d in runs.items()}
        base_success += [s[0] for s in succ.values() if 0 in s]
        for m in models_of(os.path.join(root, tag), iterations):
            if m == "base":
                continue
            reward, it = m.split("_")[0], iteration_of(m)
            rows.append({"tag": tag, "model": m, "reward": reward, "seed": tag, "iteration": it,
                         "success": succ.get(reward, {}).get(it)})
    base = {"tag": tags[0], "model": "base", "reward": "base", "seed": "", "iteration": 0,
            "success": float(np.mean(base_success)) if base_success else None}
    rows = [base] + rows
    for r in rows:
        s = "?" if r["success"] is None else f"{100 * r['success']:.0f}%"
        r["label"] = "base · " + s if r["reward"] == "base" else f"{r['reward'][:4]} {r['seed']} · it {r['iteration']} · {s}"
    return rows


def all_pairs_cka(hidden: list[np.ndarray], device: str = "cpu") -> np.ndarray:
    """hidden: M arrays (N, L, H). Returns (L, M, M) linear CKA (Kornblith et al. 2019; = analysis.probes.linear_cka).
    NaN where a layer does not vary over the states: CKA is undefined there. That is layer 0 when every prompt ends in
    the same token (the embedding of the last token is then constant)."""
    import torch

    M, (N, L, _) = len(hidden), hidden[0].shape
    out = np.zeros((L, M, M), np.float32)
    for layer in range(L):
        G = torch.empty((M, N * N), dtype=torch.float32, device=device)
        for i, h in enumerate(hidden):
            X = torch.tensor(np.asarray(h[:, layer], dtype=np.float32), device=device)
            X = X - X.mean(0)
            K = X @ X.T                                   # centred features -> centred Gram matrix
            G[i] = (K / K.norm()).reshape(-1)
        out[layer] = (G @ G.T).clamp(max=1.0).cpu().numpy()
        print(f"layer {layer}: done", flush=True)
    return out


def compute(root: str, tags: list[str], out: str, iterations: str, device: str) -> str:
    out_json = os.path.join(out, "cka_matrix.json")
    if os.path.exists(out_json):
        raise SystemExit(f"{out_json} exists; results are never overwritten")
    t0 = time.time()
    first = os.path.join(root, tags[0], "states.jsonl")
    for tag in tags[1:]:
        if open(first).read() != open(os.path.join(root, tag, "states.jsonl")).read():
            raise SystemExit(f"probe states differ between {tags[0]} and {tag}; CKA across runs needs identical inputs")
    rows = model_table(root, tags, iterations)
    hidden = [np.load(os.path.join(root, r["tag"], "hidden", f"{r['model']}.npy")) for r in rows]
    print(f"{len(rows)} models, hidden {hidden[0].shape} ({time.time() - t0:.0f}s)", flush=True)
    cka = all_pairs_cka(hidden, device)
    res = {"root": root, "tags": tags, "view": json.load(open(os.path.join(root, tags[0], "results.json"))).get("view"),
           "n_states": int(hidden[0].shape[0]), "models": rows, "n_layers": int(cka.shape[0]),
           "cka": np.round(cka, 4).tolist(), "seconds": time.time() - t0}
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(out_json, "w"))
    print(f"wrote {out_json} ({time.time() - t0:.0f}s)", flush=True)
    return out_json


# ---------------------------------------------------------------- outputs
def order_by_success(models: list[dict]) -> list[int]:
    return sorted(range(len(models)), key=lambda i: (models[i]["success"] if models[i]["success"] is not None else -1,
                                                     models[i]["iteration"], models[i]["reward"], models[i]["seed"]))


def order_grouped(models: list[dict]) -> list[int]:
    return sorted(range(len(models)), key=lambda i: (models[i]["reward"] != "base", models[i]["reward"] != "distance",
                                                     models[i]["reward"], models[i]["seed"], models[i]["iteration"]))


def group_means(res: dict, thr: float) -> dict:
    """Per layer: mean CKA over pairs of different models with success >= thr (hh), < thr (ll), one of each (hl)."""
    succ = [m["success"] for m in res["models"]]
    g = np.array(["" if v is None else ("hi" if v >= thr - 1e-9 else "lo") for v in succ])
    C = np.array(res["cka"])
    iu = np.triu_indices(len(succ), 1)
    a, b = g[iu[0]], g[iu[1]]
    masks = {"hh": (a == "hi") & (b == "hi"), "ll": (a == "lo") & (b == "lo"),
             "hl": ((a == "hi") & (b == "lo")) | ((a == "lo") & (b == "hi"))}
    def stat(f, x):  # None for a layer where CKA is undefined
        return round(float(f(x)), 4) if len(x) and np.isfinite(x).all() else None

    out = {"threshold": thr, "n_hi": int((g == "hi").sum()), "n_lo": int((g == "lo").sum()),
           "hi_models": [m["label"] for m, x in zip(res["models"], g) if x == "hi"]}
    for k, mk in masks.items():
        out[k] = {"n_pairs": int(mk.sum()),
                  "mean": [stat(np.mean, C[layer][iu][mk]) for layer in range(len(C))],
                  "sd": [stat(np.std, C[layer][iu][mk]) for layer in range(len(C))]}
    return out


def write_groups(res: dict, out: str, thr: float) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = group_means(res, thr)
    t = round(100 * thr)
    jpath = os.path.join(out, f"groups_thr{t}.json")
    json.dump(g, open(jpath, "w"), indent=1)
    names = {"hh": f">={t}% vs >={t}%", "ll": f"<{t}% vs <{t}%", "hl": f">={t}% vs <{t}%"}
    colors = {"hh": "#6a4ce2", "ll": "#ee7fac", "hl": "#f2a600"}
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for k in ("hh", "ll", "hl"):
        if g[k]["n_pairs"]:
            ax.plot(np.array(g[k]["mean"], dtype=float), color=colors[k], lw=2, label=f"{names[k]} ({g[k]['n_pairs']} pairs)")
    ax.set_xlabel("layer (0 = embeddings)")
    ax.set_ylabel("mean linear CKA")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(f"Mean CKA between different models, grouped by benchmark success ({g['n_hi']} models >= {t}%, "
                 f"{g['n_lo']} below)", fontsize=9, loc="left")
    fig.tight_layout()
    ppath = os.path.join(out, f"groups_thr{t}.png")
    fig.savefig(ppath, dpi=130)
    plt.close(fig)
    last = len(g["hh"]["mean"]) - 1
    print(f"mean CKA, threshold {t}% ({g['n_hi']} models >= , {g['n_lo']} below):")
    for layer in sorted({last // 2, 3 * last // 4, last}):
        print(f"  layer {layer:2d}: " + "  ".join(f"{names[k]} {g[k]['mean'][layer]}" for k in ("hh", "ll", "hl")))
    return [jpath, ppath]


def write_html(res: dict, path: str) -> str:
    template = open(os.path.join(os.path.dirname(__file__), "cka_matrix.html")).read()
    data = {k: res[k] for k in ("models", "n_layers", "cka", "n_states", "view", "tags")}
    data["order_success"] = order_by_success(res["models"])
    data["order_grouped"] = order_grouped(res["models"])
    # </script> cannot occur in numbers / our labels, but escape "<" anyway so the JSON is inert inside <script>
    blob = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    with open(path, "w") as f:
        f.write(template.replace("/*__DATA__*/null", blob))
    return path


def write_pngs(res: dict, out: str, layers: list[int], thr: float = 0.8) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    ramp = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
    cmap = LinearSegmentedColormap.from_list("blue", ramp)
    models = res["models"]
    order = order_by_success(models)
    C = np.array(res["cka"])
    off = C[:, ~np.eye(len(models), dtype=bool)]
    vmin = float(np.floor(np.nanmin(off) * 20) / 20)
    strip = {"base": "#8c8b86", "distance": "#00b894", "semantic": "#f47230"}
    paths = []
    from matplotlib.colors import ListedColormap
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    rewards = list(dict.fromkeys(models[i]["reward"] for i in order))
    rcmap = ListedColormap([strip.get(r, "#6a4ce2") for r in rewards])
    rcode = np.array([rewards.index(models[i]["reward"]) for i in order])
    succ = [models[i]["success"] for i in order]
    cut = next((k for k in range(1, len(succ)) if succ[k - 1] is not None and succ[k] is not None
                and succ[k - 1] < thr - 1e-9 <= succ[k]), None)
    for layer in layers:
        M = C[layer][np.ix_(order, order)]
        n = len(order)
        fig, ax = plt.subplots(figsize=(4.5 + 0.13 * n, 3.4 + 0.13 * n))
        im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=1)
        labels = [models[i]["label"] for i in order]
        div = make_axes_locatable(ax)
        for side in ("left", "top"):  # reward swatches; the labels stay in text ink
            sax = div.append_axes(side, size=0.12, pad=0.02)
            sax.imshow(rcode[:, None] if side == "left" else rcode[None, :], cmap=rcmap, vmin=-0.5,
                       vmax=len(rewards) - 0.5, aspect="auto")
            sax.set_xticks([]), sax.set_yticks([])
            if side == "left":
                sax.set_yticks(range(n), labels, fontsize=6, color="#666666")
            else:
                sax.set_xticks(range(n), labels, rotation=90, fontsize=6, color="#666666")
                sax.xaxis.tick_top()
        ax.set_xticks([]), ax.set_yticks([])
        if cut is not None:
            for f in (ax.axhline, ax.axvline):
                f(cut - 0.5, color="#191919", ls="--", lw=1)
        cax = div.append_axes("right", size=0.15, pad=0.1)
        fig.colorbar(im, cax=cax, label="linear CKA (1 = identical)")
        handles = [plt.Rectangle((0, 0), 1, 1, color=strip.get(r, "#6a4ce2")) for r in rewards]
        fig.legend(handles, rewards, loc="lower left", fontsize=8, frameon=False, ncol=len(rewards))
        fig.suptitle(f"CKA between every two models, layer {layer} ({res.get('view') or ''} view); ordered by "
                     f"benchmark success; dashed = {round(100 * thr)}% success", fontsize=9, x=0.01, ha="left")
        fig.tight_layout()
        p = os.path.join(out, f"cka_matrix_L{layer:02d}.png")
        fig.savefig(p, dpi=130)
        plt.close(fig)
        paths.append(p)
    return paths


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m analysis.cka_matrix", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="results/probing_1p5b_full", help="directory holding the probe runs")
    p.add_argument("--tags", default="s0,s1,s2", help="probe runs under --root (one per training seed)")
    p.add_argument("--from", dest="source", default=None, help="redraw from an earlier cka_matrix output")
    p.add_argument("--iterations", default="all", help="checkpoint iterations to include (default: every saved one)")
    p.add_argument("--png-layers", default="auto", help="layers for the static PNGs (auto = quarter points + last)")
    p.add_argument("--threshold", type=float, default=80, help="success threshold (%%) for the group means")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    src = a.source or a.out
    if a.source is None:
        compute(a.root, a.tags.split(","), a.out, a.iterations, a.device)
    res = json.load(open(os.path.join(src, "cka_matrix.json")))
    html = os.path.join(a.out, "cka_matrix.html")
    if os.path.exists(html) and a.source is not None and os.path.abspath(a.source) != os.path.abspath(a.out):
        raise SystemExit(f"{html} exists; results are never overwritten")
    L = res["n_layers"]
    layers = sorted({L // 4, L // 2, 3 * L // 4, L - 1}) if a.png_layers == "auto" else \
        [int(x) for x in a.png_layers.split(",")]
    print("wrote", write_html(res, html))
    for f in write_pngs(res, a.out, layers, a.threshold / 100) + write_groups(res, a.out, a.threshold / 100):
        print("wrote", f)


if __name__ == "__main__":
    main()
