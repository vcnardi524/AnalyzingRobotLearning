"""Representation-level stitching: do one model's READOUTS work on another model's states after rotation + scale?

The in-model swap (stitch.py) has no power here: replacing one token's residual barely moves the decision, because
later layers re-read the prompt. This tests functional equivalence at the representation level instead:

  for every ordered pair (reader A, source B) at layer 24:
    map      B's states -> A's space (orthogonal Procrustes + global scale, fitted on balanced train+val rows)
    concepts A's linear probes (ridge classifiers, train+val) applied to mapped B final-test states;
             score relative to A's probes on A's own states
    decision A's linear readout of action preferences applied to mapped B states; agreement of its top action with
             B's actual top action, relative to A's readout on A's own states
  same-reward vs cross-reward pairs, exact run-level permutation (all ways to split the runs in half)

python -m analysis.full.transfer --root <run dir> --design partial|full --out <new dir>
"""

from __future__ import annotations

import argparse
import os
from itertools import combinations

import numpy as np

from analysis.full.analyze import Store
from analysis.full.ids import write_json
from analysis.full.reward_axis import models_for, reward_of
from analysis.full.stitch import apply_map, fit_map

LABELS = ["target_color", "target_type", "target_direction", "ready_distance_bucket", "route_blocked", "unique_optimal_action"]


def _ridge_classifier(X, y, alpha=1e3):
    from sklearn.linear_model import RidgeClassifier

    mu, sd = X.mean(0), X.std(0) + 1e-6
    m = RidgeClassifier(alpha=alpha).fit((X - mu) / sd, y)
    return lambda Z: m.predict((Z - mu) / sd)


def run(root, design, out, layer=24):
    st = Store(root)
    models, _ = models_for(design)
    rows = st.rows("balanced")
    fit = {m: st.load(m, "balanced", layer, ["train", "validation"]) for m in models}
    test = {m: st.load(m, "balanced", layer, "final_test") for m in models}
    pf, pt = fit[models[0]][0], test[models[0]][0]
    labels = list(LABELS) + (["target_visible"] if "target_visible" in rows[pf[0]]["labels"] else [])

    def lab(pids, name):
        y = np.array([str(rows[p]["labels"][name]) for p in pids])
        keep = np.array([rows[p]["labels"][name] is not None and rows[p]["labels"][name] != "unreachable" for p in pids])
        return y, keep
    # per-model readouts
    probes, own = {}, {}
    for m in models:
        for name in labels:
            y, k = lab(pf, name)
            probes[(m, name)] = _ridge_classifier(fit[m][1][k], y[k])
            yt, kt = lab(pt, name)
            own[(m, name)] = float(np.mean(probes[(m, name)](test[m][1][kt]) == yt[kt]))
    lp = {m: st.logp(m, "balanced") for m in models}

    def prefs(m, pids):
        ids, LP = lp[m]
        ix = {p: i for i, p in enumerate(ids)}
        Y = LP[[ix[p] for p in pids]][:, :4]
        return Y - Y.mean(1, keepdims=True)
    readout, top_own = {}, {}
    for m in models:
        X = fit[m][1].astype(np.float64)
        mu = X.mean(0)
        Y = prefs(m, pf)
        W = np.linalg.solve((X - mu).T @ (X - mu) + 1e3 * np.eye(X.shape[1]), (X - mu).T @ (Y - Y.mean(0)))
        readout[m] = (mu, W, Y.mean(0))
        pred = ((test[m][1] - mu) @ W + Y.mean(0)).argmax(1)
        top_own[m] = float(np.mean(pred == prefs(m, pt).argmax(1)))
    # transfer through the rotation
    res = {}
    for a in models:          # reader
        for b in models:      # source of the states
            if a == b:
                continue
            mp = fit_map(fit[b][1], fit[a][1])
            Zb = apply_map(mp, test[b][1])
            conc = []
            for name in labels:
                yt, kt = lab(pt, name)
                conc.append(np.mean(probes[(a, name)](Zb[kt]) == yt[kt]) / max(own[(a, name)], 1e-9))
            mu, W, c = readout[a]
            dec = np.mean(((Zb - mu) @ W + c).argmax(1) == prefs(b, pt).argmax(1)) / max(top_own[a], 1e-9)
            res[(a, b)] = {"concepts_relative": float(np.mean(conc)), "decision_relative": float(dec),
                           "per_concept": {n: float(v) for n, v in zip(labels, conc)}}
        print(f"reader {a} done", flush=True)

    def perm(key):
        V = {}
        for a, b in combinations(models, 2):
            V[(a, b)] = (res[(a, b)][key] + res[(b, a)][key]) / 2  # symmetric pair score
        def gap(grp):
            s = [v for (x, y), v in V.items() if (x in grp) == (y in grp)]
            c = [v for (x, y), v in V.items() if (x in grp) != (y in grp)]
            return float(np.mean(s) - np.mean(c)), float(np.mean(s)), float(np.mean(c))
        g, s, c = gap({m for m in models if reward_of(m) == "distance"})
        null = [gap(set(x))[0] for x in combinations(models, len(models) // 2)]
        return {"same": s, "cross": c, "gap": g, "p": float(np.mean([n >= g - 1e-12 for n in null]))}
    summ = {"concepts": perm("concepts_relative"), "decision": perm("decision_relative")}
    per_concept = {}
    for name in labels:
        for (a, b), r in res.items():
            r[f"c_{name}"] = r["per_concept"][name]
        per_concept[name] = perm(f"c_{name}")
    os.makedirs(out, exist_ok=True)
    write_json(os.path.join(out, "result.json"), {"summary": summ, "per_concept": per_concept,
                                                  "own_probe_accuracy": {f"{m}|{n}": v for (m, n), v in own.items()},
                                                  "own_readout_agreement": top_own})
    lines = [f"# Representation-level transfer ({design} view, layer {layer})", "",
             "Reader A's probes / action readout applied to source B's states rotated into A's space; scores relative to "
             "A on its own states (1.0 = no loss).", "", "| readout | same reward | cross reward | gap | p |", "|---|---|---|---|---|"]
    for k, r in [("all concepts (mean)", summ["concepts"]), ("decision readout", summ["decision"])] + \
            [(f"concept: {n}", r) for n, r in per_concept.items()]:
        lines.append(f"| {k} | {r['same']:.3f} | {r['cross']:.3f} | {r['gap']:+.3f} | {r['p']:.3f} |")
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m analysis.full.transfer")
    p.add_argument("--root", required=True)
    p.add_argument("--design", choices=["partial", "full"], required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    run(a.root, a.design, a.out)


if __name__ == "__main__":
    main()
