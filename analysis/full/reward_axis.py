"""Shift or same solution? Where the reward difference lives (CPU, saved activations + action scores only).

For a set of independently trained distance and semantic models (5 + 5), every test compares same-reward pairs with
cross-reward pairs and gets its p-value from an exact run-level permutation (every way to split the runs in half):

  1  decisions     top-action agreement and action-distribution similarity (-Jensen-Shannon) on balanced states
  2  layers        linear CKA per layer (13 / 19 / 24 / 28)
  3  timing        the same at iteration 8 (when available)
  4  updates       cosine between training updates h - h_base
  5  decision      CKA inside the subspace that carries the action readout (12 pooled ridge directions) vs the rest
     subspace
  6  visibility    (partial view) CKA within target-visible / out-of-view states; share of variance on the
     axis         "target visible vs out of view" axis per model; reward gap after removing that one axis, and,
                  as controls, after removing the largest principal component or other label axes

python -m analysis.full.reward_axis --root <run dir> --design partial|full --out <new dir>
"""

from __future__ import annotations

import argparse
import os
from itertools import combinations

import numpy as np

from analysis.full.analyze import Store, cka
from analysis.full.ids import write_json

A4 = ("TURN_LEFT", "TURN_RIGHT", "MOVE_FORWARD", "PICKUP")


def reward_of(c):
    return "distance" if "distance" in c else "semantic"


def perm_gap(models, val):
    """Mean same-reward minus mean cross-reward value; exact run-level permutation p (one-sided, gap >= observed)."""
    V = {(a, b): val(a, b) for a, b in combinations(models, 2)}

    def gap(grp):
        s = [v for (a, b), v in V.items() if (a in grp) == (b in grp)]
        c = [v for (a, b), v in V.items() if (a in grp) != (b in grp)]
        return float(np.mean(s) - np.mean(c)), float(np.mean(s)), float(np.mean(c))
    g, s, c = gap({m for m in models if reward_of(m) == "distance"})
    null = [gap(set(x))[0] for x in combinations(models, len(models) // 2)]
    return {"same": s, "cross": c, "gap": g, "p": float(np.mean([n >= g - 1e-12 for n in null])), "n_perm": len(null)}


def models_for(design):
    if design == "partial":
        final = [f"partial_{r}_s{s}__iter_0080" for r in ("distance", "semantic") for s in range(5)]
        return final, [m.replace("__iter_0080", "__iter_0008") for m in final]
    return [f"{r}{x}__iter_0032" for r in ("distance", "semantic") for x in ("", "_seed1", "_seed2", "_seed3", "_seed4")], None


def run(root, design, out):
    st = Store(root)
    final, early = models_for(design)
    res, lines = {}, [f"# Shift or same solution? ({design} view, {len(final)} models)", "",
                      "Same-reward vs cross-reward pairs; p = exact run-level permutation "
                      f"({len(list(combinations(final, len(final) // 2)))} relabelings).", ""]

    def add(key, r, label):
        res[key] = r
        lines.append(f"| {label} | {r['same']:.3f} | {r['cross']:.3f} | {r['gap']:+.3f} | {r['p']:.3f} |")
    lines += ["| test | same reward | cross reward | gap | p |", "|---|---|---|---|---|"]

    # 1 decisions
    lp = {m: st.logp(m, "balanced") for m in final}
    acts = {m: np.argmax(lp[m][1][:, :4], 1) for m in final}

    def softmax(x):
        e = np.exp(x - x.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)
    probs = {m: softmax(lp[m][1][:, :4]) for m in final}

    def neg_js(a, b):
        P, Q = probs[a], probs[b]
        M = (P + Q) / 2
        kl = lambda X, Y: (X * np.log((X + 1e-12) / (Y + 1e-12))).sum(1)  # noqa: E731
        return float(-np.mean((kl(P, M) + kl(Q, M)) / 2))
    add("decisions_top_action_agreement", perm_gap(final, lambda a, b: float(np.mean(acts[a] == acts[b]))), "1 same top action")
    add("decisions_neg_js", perm_gap(final, neg_js), "1 action distributions (-JS)")
    # 2 layers
    for L in (13, 19, 24, 28):
        X = {m: st.load(m, "balanced", L, "final_test")[1] for m in final}
        add(f"cka_layer{L}", perm_gap(final, lambda a, b: cka(X[a], X[b])), f"2 CKA layer {L}")
    # 3 timing
    if early:
        X = {m: st.load(m, "balanced", 24, "final_test")[1] for m in early}
        add("cka_layer24_iter8", perm_gap(early, lambda a, b: cka(X[a], X[b])), "3 CKA layer 24, iteration 8")
    # 4 updates
    base = st.load("base", "balanced", 24, "final_test")[1]
    U = {m: st.load(m, "balanced", 24, "final_test")[1] - base for m in final}
    add("update_cosine", perm_gap(final, lambda a, b: float((U[a] * U[b]).sum() / np.sqrt((U[a] ** 2).sum() * (U[b] ** 2).sum()))),
        "4 training-update cosine")
    # 5 decision subspace
    tr = {m: st.load(m, "balanced", 24, ["train", "validation"]) for m in final}
    te = {m: st.load(m, "balanced", 24, "final_test") for m in final}

    def prefs(m, pids):
        ids, LP = lp[m]
        ix = {p: i for i, p in enumerate(ids)}
        Y = LP[[ix[p] for p in pids]][:, :4]
        return Y - Y.mean(1, keepdims=True)
    Ws = []
    for m in final:
        X = tr[m][1].astype(np.float64)
        Xc = X - X.mean(0)
        Y = prefs(m, tr[m][0])
        Ws.append(np.linalg.solve(Xc.T @ Xc + 1e3 * np.eye(X.shape[1]), Xc.T @ (Y - Y.mean(0))))
    D = np.linalg.svd(np.hstack(Ws), full_matrices=False)[0][:, :12]
    frac = float(np.mean([((te[m][1] - te[m][1].mean(0)) @ D).var(0).sum() / (te[m][1] - te[m][1].mean(0)).var(0).sum()
                          for m in final]))
    res["decision_subspace_variance_share"] = frac
    for part, proj in (("inside", lambda X: X @ D), ("outside", lambda X: X - (X @ D) @ D.T)):
        Xp = {m: proj(te[m][1].astype(np.float64)) for m in final}
        add(f"cka_decision_subspace_{part}", perm_gap(final, lambda a, b: cka(Xp[a], Xp[b])),
            f"5 CKA {part} the decision subspace")
    # 6 visibility axis (partial view only: in the full view the target is always visible)
    if design == "partial":
        rows = st.rows("balanced")
        pids = te[final[0]][0]
        vis = np.array([bool(rows[p]["labels"]["target_visible"]) for p in pids])
        for lab, mask in (("visible", vis), ("out_of_view", ~vis)):
            Xs = {m: te[m][1][mask] for m in final}
            add(f"cka_within_target_{lab}", perm_gap(final, lambda a, b: cka(Xs[a], Xs[b])),
                f"6 CKA within target-{lab.replace('_', ' ')} states (n={int(mask.sum())})")

        def label_axis(m, lab, val):
            p_, X = te[m] if m in te else st.load(m, "balanced", 24, "final_test")
            y = np.array([rows[p]["labels"][lab] == val for p in p_])
            d = X[y].mean(0) - X[~y].mean(0)
            return d / np.linalg.norm(d)

        def share(m):
            p_, X = st.load(m, "balanced", 24, "final_test")
            Xc = X - X.mean(0)
            u = label_axis(m, "target_visible", True) if m in te else (lambda d: d / np.linalg.norm(d))(
                X[np.array([bool(rows[p]["labels"]["target_visible"]) for p in p_])].mean(0)
                - X[~np.array([bool(rows[p]["labels"]["target_visible"]) for p in p_])].mean(0))
            return float(((Xc @ u) ** 2).sum() / (Xc ** 2).sum())
        from scipy.stats import mannwhitneyu

        shares = {}
        for tag, ms in (("iteration 80", final), ("iteration 8", early or []), ("base", ["base"])):
            v = {m: share(m) for m in ms}
            shares[tag] = v
        d = [shares["iteration 80"][m] for m in final if reward_of(m) == "distance"]
        s = [shares["iteration 80"][m] for m in final if reward_of(m) == "semantic"]
        res["visibility_axis_variance_share"] = {"per_model": shares, "distance_mean": float(np.mean(d)),
                                                 "semantic_mean": float(np.mean(s)), "mann_whitney_p": float(mannwhitneyu(d, s).pvalue)}
        lines += ["", f"Share of layer-24 variance on the 'target visible vs out of view' axis: base "
                  f"{shares['base']['base']:.2f}; iteration 8 distance {np.mean([shares['iteration 8'][m] for m in early if reward_of(m) == 'distance']):.2f}"
                  f" / semantic {np.mean([shares['iteration 8'][m] for m in early if reward_of(m) == 'semantic']):.2f}; "
                  f"iteration 80 distance **{np.mean(d):.2f}** / semantic **{np.mean(s):.2f}** (Mann-Whitney p = "
                  f"{res['visibility_axis_variance_share']['mann_whitney_p']:.3f}).", "",
                  "Per model (iteration 80): " + ", ".join(f"{m.replace('partial_', '').replace('__iter_0080', '')} "
                                                           f"{shares['iteration 80'][m]:.2f}" for m in final), "",
                  "| removed from every model (layer 24) | gap | p |", "|---|---|---|"]

        def top_pc(m):
            X = te[m][1]
            return np.linalg.svd(X - X.mean(0), full_matrices=False)[2][0]
        for name, axis in (("target visible vs out of view", lambda m: label_axis(m, "target_visible", True)),
                           ("largest principal component (control)", top_pc),
                           ("front cell holds a target (control)", lambda m: label_axis(m, "front_match", "target")),
                           ("route blocked (control)", lambda m: label_axis(m, "route_blocked", True))):
            Xr = {}
            for m in final:
                Xc = te[m][1] - te[m][1].mean(0)
                u = axis(m)
                Xr[m] = Xc - np.outer(Xc @ u, u)
            r = perm_gap(final, lambda a, b: cka(Xr[a], Xr[b]))
            res[f"gap_after_removing::{name}"] = r
            lines.append(f"| {name} | {r['gap']:+.3f} | {r['p']:.3f} |")
    lines += ["", f"Decision subspace = 12 pooled ridge directions predicting the 4 action preferences; it holds "
              f"{100 * frac:.1f}% of the layer-24 variance."]
    os.makedirs(out, exist_ok=True)
    write_json(os.path.join(out, "result.json"), res)
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m analysis.full.reward_axis")
    p.add_argument("--root", required=True)
    p.add_argument("--design", choices=["partial", "full"], required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    run(a.root, a.design, a.out)


if __name__ == "__main__":
    main()
