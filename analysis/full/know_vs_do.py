"""Does the representation hold what the policy fails to use? (CPU, saved activations and action scores)

  blocked  states whose direct route is blocked AND where "walk as if the other objects were not there" (the straight-line
           action) differs from the true optimal action. Policy: which of the two does its top action match? Representation: a
           linear probe (train rooms, distant states) for 'the route is blocked', scored only between states at the SAME distance,
           next to a word-pattern baseline. (A probe for the correct detour action was dropped: it lost to guessing one action.)
  hints    wording dataset (300 rooms x 3 wordings): probes fitted and tested WITHIN one wording, 5-fold over rooms. Is the target's
           direction / the optimal action in the representation at all when the prompt gives only coordinates?

python -m analysis.full.know_vs_do --out <dir>
"""

from __future__ import annotations

import argparse
import os

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import analysis.full.state as S
from analysis.full.analyze import Store
from analysis.full.conclusive import FULL, FULLRUNS, P5, PARTIAL
from analysis.full.ids import write_json

A4 = ["TURN_LEFT", "TURN_RIGHT", "MOVE_FORWARD", "PICKUP"]
LAYERS = (13, 19, 24, 28)


def straight_actions(rec):
    """Optimal first actions if every non-target object were absent."""
    env = S.env_for(rec)
    typ, col = S.parse_mission(rec["mission"])
    tgt = {(o["x"], o["y"]) for o in rec["objects"] if S._match(typ, col, o)}
    other = {(o["x"], o["y"]) for o in rec["objects"]} - tgt
    x, y, d = rec["agent"]["x"], rec["agent"]["y"], rec["agent"]["direction"]
    dx, dy = S.FWD[d]
    if (x + dx, y + dy) in tgt:
        env.close()
        return {"PICKUP"}
    cand = {"TURN_LEFT": (x, y, (d - 1) % 4), "TURN_RIGHT": (x, y, (d + 1) % 4)}
    if (x + dx, y + dy) in other or S._passable(env.u.grid, x + dx, y + dy):
        cand["MOVE_FORWARD"] = (x + dx, y + dy, d)
    dist = {a: S.bfs(env, tgt, start=st, cleared=other)[0] for a, st in cand.items()}
    env.close()
    best = min(v for v in dist.values() if v is not None)
    return {a for a, v in dist.items() if v == best}


def ridge(X, y, alpha=1e3):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    m = RidgeClassifier(alpha=alpha, class_weight="balanced").fit((X - mu) / sd, y)
    return lambda Z: m.predict((Z - mu) / sd), lambda Z: m.decision_function((Z - mu) / sd)


def ci(v):
    v = np.asarray(v, float)
    return [float(v.mean())] + ([float(v.mean() + s * stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))) for s in (-1, 1)] if len(v) > 1 else [])


def f(v):
    return f"{v[0]:.2f}" + (f" [{v[1]:.2f}, {v[2]:.2f}]" if len(v) == 3 else "")


def same_distance_auc(score, blocked, rd):
    """AUC of 'blocked' inside each distance value, weighted by the smaller class: distance itself cannot help."""
    v, w = [], []
    for k in np.unique(rd[blocked]):
        m = rd == k
        n = min(blocked[m].sum(), (~blocked[m]).sum())
        if n >= 5:
            v.append(roc_auc_score(blocked[m], score[m]))
            w.append(n)
    return float(np.average(v, weights=w))


def blocked():
    from sklearn.feature_extraction.text import TfidfVectorizer

    res, L = {}, ["## Obstacles: is 'the route is blocked' in the representation, and does the policy act on it?", ""]
    for view, root, runs, it in (("full", FULL, FULLRUNS, 32), ("partial", P5, PARTIAL, 80)):
        st = Store(root)
        rows = st.rows("balanced")
        ptr, _ = st.load("base", "balanced", 24, "train")
        pte, _ = st.load("base", "balanced", 24, ["validation", "final_test"])
        lab = lambda ps, k: np.array([rows[p]["labels"][k] for p in ps])  # noqa: E731
        btr, bte = lab(ptr, "route_blocked").astype(bool), lab(pte, "route_blocked").astype(bool)
        ote = lab(pte, "unique_optimal_action")
        rtr, rd = lab(ptr, "ready_distance").astype(float), lab(pte, "ready_distance").astype(float)
        far = rtr >= rd[bte].min()  # probes are fitted on distant states only, so they cannot just learn "far"
        strg = [straight_actions(rows[p]) for p in pte]
        conflict = np.array([b and o not in s for b, o, s in zip(bte, ote, strg)])
        openm = ~bte & (rd >= rd[bte].min())
        txt = lambda ps: [rows[p]["messages"][1]["content"] for p in ps]  # noqa: E731
        vec = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"[^\s]+").fit(txt(ptr))
        text_auc = same_distance_auc(LogisticRegression(max_iter=3000, class_weight="balanced").fit(
            vec.transform(np.array(txt(ptr))[far]), btr[far]).decision_function(vec.transform(txt(pte))), bte, rd)
        res[f"{view}|text_baseline_auc"] = text_auc
        L += [f"**{view} view**: {len(pte)} held-out states, {int(bte.sum())} blocked; in {int(conflict.sum())} of those the straight-line action is wrong.", "",
              "| | untrained | after RL (10 runs) |", "|---|---|---|"]
        for who, ms in (("untrained", ["base"]), ("after RL", [f"{r}__iter_{it:04d}" for r in runs])):
            q = {k: [] for k in ("right_blocked", "straight_blocked", "right_open")}
            auc = {l: [] for l in LAYERS}
            for m in ms:
                ids, lp = st.logp(m, "balanced")
                ix = {p: i for i, p in enumerate(ids)}
                a = np.array(A4)[lp[[ix[p] for p in pte]][:, :4].argmax(1)]
                q["right_blocked"].append(np.mean(a[conflict] == ote[conflict]))
                q["straight_blocked"].append(np.mean([x in s for x, s, c in zip(a, strg, conflict) if c]))
                q["right_open"].append(np.mean(a[openm] == ote[openm]))
                for l in LAYERS:
                    Xtr, Xte = st.load(m, "balanced", l, "train")[1], st.load(m, "balanced", l, ["validation", "final_test"])[1]
                    auc[l].append(same_distance_auc(ridge(Xtr[far], btr[far])[1](Xte), bte, rd))
            res[f"{view}|{who}"] = {**{k: ci(v) for k, v in q.items()}, "auc_same_distance": {str(l): ci(v) for l, v in auc.items()}}
        u, t = res[f"{view}|untrained"], res[f"{view}|after RL"]
        for k, name in (("right_open", "policy: right action, route open (similar distances)"), ("right_blocked", "policy: right action, straight line is wrong"),
                        ("straight_blocked", "policy: takes the straight-line action anyway")):
            L.append(f"| {name} | {f(u[k])} | {f(t[k])} |")
        for l in LAYERS:
            L.append(f"| layer {l}: 'blocked' readable, AUC at equal distance | {f(u['auc_same_distance'][str(l)])} | {f(t['auc_same_distance'][str(l)])} |")
        L += [f"| word patterns in the prompt (TF-IDF), same test | {text_auc:.2f} | |", ""]
        print(view, "done", flush=True)
    return res, L


def hints():
    st = Store(FULL)
    rows = st.rows("wording")
    res, L = {}, ["## Hints: is the answer in the representation without them? (full view)", "",
                  "Balanced accuracy of probes fitted and tested within one wording (5-fold over 300 rooms); chance is 0.25.", "",
                  "| concept | layer | model | all hints | coordinates only |", "|---|---|---|---|---|"]
    seeds = sorted({r["environment_seed"] for r in rows.values()})
    fold = {s: i % 5 for i, s in enumerate(seeds)}
    for key in ("target_direction", "unique_optimal_action"):
        for l in (19, 24):
            for who, ms in (("untrained", ["base"]), ("after RL", [f"{r}__iter_0032" for r in FULLRUNS])):
                out = {}
                for v in ("normal_full_text", "coordinates_only"):
                    sc = []
                    for m in ms:
                        ids, X = st.load(m, "wording", l)
                        k = [i for i, p in enumerate(ids) if rows[p]["variant"] == v]
                        Xv, y = X[k], np.array([rows[ids[i]]["labels"][key] for i in k])
                        g = np.array([fold[rows[ids[i]]["environment_seed"]] for i in k])
                        pred = np.empty(len(y), object)
                        for j in range(5):
                            pred[g == j] = ridge(Xv[g != j], y[g != j])[0](Xv[g == j])
                        sc.append(balanced_accuracy_score(y, pred.astype(str)))
                    out[v] = ci(sc)
                res[f"{key}|{l}|{who}"] = out
                L.append(f"| {key} | {l} | {who} | {f(out['normal_full_text'])} | {f(out['coordinates_only'])} |")
    return res, L + [""]


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m analysis.full.know_vs_do")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    allL, allr = [], {}
    for name, fn in (("blocked", blocked), ("hints", hints)):
        allr[name], L = fn()
        allL += L
        print("\n".join(L), flush=True)
    write_json(os.path.join(a.out, "result.json"), allr)
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(allL) + "\n")


if __name__ == "__main__":
    main()
