"""Inputs for analysis/probe_geometry.py from hidden states we already have.

  link     results/probing_fine/<tag>/hidden: add iterations 4, 12, 32 of results/probing/<tag> as links
  partial  results/probing_partial_7b/s<seed>: the 2,400 balanced partial-view states (analysis/full/partial.py run, 5 distance + 5
           semantic seeds, base + iterations 8 and 80) in the probe format. Only layers 13/19/24/28 were extracted; other layers are
           zeros, which probe_geometry skips.
python -m analysis.full.geometry_inputs link|partial
"""

from __future__ import annotations

import os
import sys

import numpy as np

from analysis import probe_data
from training.rewards import ShapedEnv

P5 = "results/representation_analysis_partial5_20261202T163716Z_c630cca"
LAYERS = (13, 19, 24, 28)


def link():
    for tag in ("initial", "seed1", "seed2", "seed3", "seed4"):
        src, dst = f"results/probing/{tag}", f"results/probing_fine/{tag}"
        if open(f"{src}/states.jsonl").read() != open(f"{dst}/states.jsonl").read():
            raise SystemExit(f"states differ for {tag}")
        for r in ("distance", "semantic"):
            for i in (4, 12, 32):
                p = f"{dst}/hidden/{r}_{i}.npy"
                if not os.path.exists(p):
                    os.symlink(os.path.abspath(f"{src}/hidden/{r}_{i}.npy"), p)
        print(tag, sorted(os.listdir(f"{dst}/hidden")))


def partial():
    from analysis.full.analyze import Store

    st = Store(P5)
    rows = st.rows("balanced")
    pids, _ = st.load("base", "balanced", 24)
    states = []
    for p in pids:
        r = rows[p]
        a = r["agent"]
        env = ShapedEnv(probe_data.ENV_ID, "none", full_obs=True)
        env.reset(r["environment_seed"])
        probe_data._place(env, a["x"], a["y"], a["direction"])
        if env.u.mission != r["mission"]:
            raise SystemExit("mission mismatch")
        lab = probe_data.labels_for(env, r["environment_seed"], a["x"], a["y"], a["direction"])
        env.close()
        if lab["dist"] != r["labels"]["ready_distance"] or lab["opt_action"] != r["labels"]["unique_optimal_action"]:
            raise SystemExit(f"label mismatch for {p}")
        states.append({"seed": r["environment_seed"], "agent": [a["x"], a["y"], a["direction"]], "mission": r["mission"],
                       "prompt_id": p, **lab, "target_visible": "visible" if r["labels"]["target_visible"] else "hidden"})
    for s in range(5):
        d = f"results/probing_partial_7b/s{s}"
        os.makedirs(f"{d}/hidden")
        probe_data.save(states, f"{d}/states.jsonl")
        models = {"base": "base", **{f"{r}_{i}": f"partial_{r}_s{s}__iter_{i:04d}" for r in ("distance", "semantic") for i in (8, 80)}}
        for name, cid in models.items():
            h = np.zeros((len(states), 29, 3584), np.float16)
            for L in LAYERS:
                q, X = st.load(cid, "balanced", L)
                if q != pids:
                    raise SystemExit("row order differs")
                h[:, L] = X
            np.save(f"{d}/hidden/{name}.npy", h)
        print(d, sorted(models))


if __name__ == "__main__":
    {"link": link, "partial": partial}[sys.argv[1]]()
