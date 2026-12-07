"""Factorial comparison of trained runs: is a representation difference due to the REWARD, or to seed/sampling?

    python -m analysis.compare --design main|strong|noise|branching [--out results/report]

Every design is a table of runs with factor labels (reward, family = training seed or warm-up, sampling,
replicate). All runs are probed on the SAME 2,445 states, last prompt token, so their hidden states are directly
comparable (same base model -> same coordinates). For each design and layer this computes:

  similarity of every pair of runs, from three angles
    cka      linear CKA of hidden states (rotation-invariant geometry)
    rsa      Spearman correlation of the two runs' state x state dissimilarity matrices (which states a run treats
             as similar; also rotation-invariant), on the held-out rooms
    overlap  overlap of the top-16 directions of the RL update (H_run - H_base)
  -> mean similarity by "which factors differ" (e.g. only sampling, only reward, family)
  -> test: same-level pairs more similar than different-level pairs? permutation of labels within families

  signature reliability (run-averaged; the most direct test)
    For every unit that contains both levels of a factor (main: a training seed; branching: a family x sampling
    cell) the signature is U = mean update(level A) - mean update(level B), a (states x 3584) field. If the factor
    has a consistent effect, signatures from disjoint units agree: reliability = correlation between the averaged
    signatures of the two halves of every balanced split of units. Null: random sign flips of each U (= swapping
    labels within units). Positive control: the training-stage signature (late - early checkpoint).

  probe scores per run (layers 20/24/28, all concepts) and the factor effect on them (within-family permutation).

Writes <out>/<design>.json and figures; analysis/report.py turns everything into REPORT.md.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import time
from dataclasses import dataclass, field

import numpy as np

from analysis import probe_data
from analysis.probes import probe, seed_split

P = "results/probing"
LAYERS = (13, 19, 24, 28)


@dataclass
class Run:
    name: str
    path: str
    factors: dict = field(default_factory=dict)


def _r(name, path, **f):
    return Run(name, path, f)


def design(name: str, iteration: int | None, root: str = P, tags: list[str] | None = None) -> dict:
    """Runs (+ positive-control runs) and how to test them. root/tags: where the main design's probing dirs
    are (default: the 7B runs, results/probing/{initial,seed1..4})."""
    if name in ("main", "strong"):
        tags = tags or (["initial", "seed1", "seed2", "seed3", "seed4"] if name == "main" else
                        ["strong_seed0", "strong_seed1", "strong_seed2"])
        it = iteration or 32
        runs, ctrl = [], []
        for k, t in enumerate(tags):
            for rw in ("distance", "semantic"):
                runs.append(_r(f"{rw}_s{k}", f"{root}/{t}/hidden/{rw}_{it}.npy", reward=rw, family=k))
                ctrl.append(_r(f"{rw}_s{k}_it4", f"{root}/{t}/hidden/{rw}_4.npy", reward=rw, family=k, stage="early"))
        return {"runs": runs, "tests": {"reward": ("distance", "semantic")}, "unit": ["family"],
                "scope": "across_family", "stage_control": ctrl, "iteration": it}
    if name == "noise":
        runs = [_r(f"{rw}_s2", f"{P}/seed2/hidden/{rw}_32.npy", reward=rw, family=2, replicate="orig") for rw in ("distance", "semantic")]
        runs += [_r(f"{rw}_s2_rep", f"{P}/noise/hidden/{rw}_seed2_rep_32.npy", reward=rw, family=2, replicate="rep")
                 for rw in ("distance", "semantic")]
        runs += [_r(f"{rw}_s3", f"{P}/seed3/hidden/{rw}_32.npy", reward=rw, family=3, replicate="orig") for rw in ("distance", "semantic")]
        return {"runs": runs, "tests": {}, "unit": ["family"], "scope": "all", "iteration": 32}
    if name == "branching":
        it = iteration or 40
        runs, ctrl = [], []
        for fam in (0, 1):
            for cond in ("distance", "semantic", "sparse"):
                for s in (0, 1):
                    nm = f"branch_f{fam}_{cond}_r{s}"
                    runs.append(_r(nm, f"{P}/branching/hidden/{nm}_{it}.npy", reward=cond, family=fam, sampling=s,
                                   density="sparse" if cond == "sparse" else "dense"))
                    ctrl.append(_r(nm + "_start", f"{P}/branching/hidden/warm_f{fam}_8.npy", reward=cond, family=fam,
                                   sampling=s, stage="early"))
        return {"runs": runs, "tests": {"reward": ("distance", "semantic"), "density": ("dense", "sparse")},
                "unit": ["family", "sampling"], "scope": "within_family", "stage_control": ctrl, "iteration": it}
    raise ValueError(name)


# ---------------------------------------------------------------- similarity measures
def centered_gram(X):
    Xc = X - X.mean(0, keepdims=True)
    return Xc @ Xc.T


def cka_from_grams(K, L):
    return float((K * L).sum() / np.sqrt((K * K).sum() * (L * L).sum()))


def rdm_ranks(X):
    """Ranks of the upper triangle of the cosine-distance RDM of centered rows."""
    Xc = X - X.mean(0, keepdims=True)
    Xn = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-8)
    D = 1 - Xn @ Xn.T
    v = D[np.triu_indices(len(D), 1)]
    r = np.empty_like(v)
    r[np.argsort(v)] = np.arange(len(v), dtype=v.dtype)
    return r


def spearman_from_ranks(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def top_basis(D, k=16):
    Xc = D - D.mean(0, keepdims=True)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    return vt[:k].T


def subspace_overlap(U, V):
    return float(np.linalg.norm(U.T @ V) ** 2 / U.shape[1])


# ---------------------------------------------------------------- statistics
def differing(a: Run, b: Run, keys) -> tuple:
    return tuple(sorted(k for k in keys if a.factors.get(k) != b.factors.get(k)))


def labelings(runs, factor, max_n=2000, seed=0):
    """Label assignments that permute `factor` within each family (exhaustive if small, else random)."""
    fams = sorted({r.factors["family"] for r in runs})
    per_fam = []
    for f in fams:
        idx = [i for i, r in enumerate(runs) if r.factors["family"] == f]
        labs = [runs[i].factors[factor] for i in idx]
        perms = sorted(set(itertools.permutations(labs)))
        per_fam.append((idx, perms))
    total = int(np.prod([len(p) for _, p in per_fam]))
    rng = random.Random(seed)
    combos = itertools.product(*[p for _, p in per_fam]) if total <= max_n else \
        (tuple(rng.choice(p) for _, p in per_fam) for _ in range(max_n))
    for combo in combos:
        lab = [None] * len(runs)
        for (idx, _), perm in zip(per_fam, combo):
            for i, v in zip(idx, perm):
                lab[i] = v
        yield lab


def similarity_test(runs, sims: dict, factor, levels, scope):
    """mean sim(same level) - mean sim(different level) over in-scope pairs; within-family permutation p."""
    keep = [i for i, r in enumerate(runs) if r.factors[factor] in levels]
    sub = [runs[i] for i in keep]

    def in_scope(a, b):
        same_fam = a.factors["family"] == b.factors["family"]
        return {"within_family": same_fam, "across_family": not same_fam, "all": True}[scope]

    pairs = [(x, y) for x, y in itertools.combinations(range(len(sub)), 2) if in_scope(sub[x], sub[y])]

    def stat(lab):
        same = [sims[(keep[x], keep[y])] for x, y in pairs if lab[x] == lab[y]]
        diff = [sims[(keep[x], keep[y])] for x, y in pairs if lab[x] != lab[y]]
        if not same or not diff:
            return None, None, None
        return float(np.mean(same) - np.mean(diff)), float(np.mean(same)), float(np.mean(diff))

    obs, same, diff = stat([r.factors[factor] for r in sub])
    null = [s for s in (stat(lab)[0] for lab in labelings(sub, factor)) if s is not None]
    p = float(np.mean([n >= obs - 1e-12 for n in null])) if obs is not None and null else None
    return {"same_level": same, "different_level": diff, "diff": obs, "p_perm": p, "n_perm": len(null)}


def signature_reliability(units: list, n_null=500, seed=0) -> dict:
    """units: list of (N x d) signature fields. Mean correlation between the averaged signatures of the two halves
    over all balanced splits; null from random sign flips of each unit."""
    n = len(units)
    if n < 2:
        return {"reliability": None}
    flat = [u.ravel().astype(np.float64) for u in units]
    flat = [f - f.mean() for f in flat]
    G = np.array([[a @ b for b in flat] for a in flat])  # all needed inner products

    def rel(signs):
        vals = []
        for half in itertools.combinations(range(n), n // 2):
            if n % 2 == 0 and 0 not in half:
                continue  # each split once
            other = [i for i in range(n) if i not in half]
            w1 = np.zeros(n)
            w2 = np.zeros(n)
            w1[list(half)] = signs[list(half)] / len(half)
            w2[other] = signs[other] / len(other)
            vals.append(float(w1 @ G @ w2 / np.sqrt((w1 @ G @ w1) * (w2 @ G @ w2))))
        return float(np.mean(vals))

    obs = rel(np.ones(n))
    rng = np.random.default_rng(seed)
    if 2 ** n <= n_null:
        flips = [np.array(s) for s in itertools.product([1, -1], repeat=n)]
    else:
        flips = [rng.choice([1, -1], size=n) for _ in range(n_null)]
    null = [rel(f) for f in flips if not (np.all(f == 1) or np.all(f == -1))]
    return {"reliability": obs, "null_mean": float(np.mean(null)), "null_95": float(np.percentile(null, 95)),
            "p_perm": float((1 + sum(x >= obs - 1e-12 for x in null)) / (1 + len(null))), "n_units": n}


def unit_signatures(runs, D, factor, levels, unit_keys):
    """One signature per unit containing both levels: mean D(level A) - mean D(level B)."""
    units = {}
    for i, r in enumerate(runs):
        units.setdefault(tuple(r.factors.get(k) for k in unit_keys), []).append(i)
    out = []
    for idx in units.values():
        a = [D[i] for i in idx if runs[i].factors.get(factor) in levels[:1] or runs[i].factors.get(factor) == levels[0]]
        b = [D[i] for i in idx if runs[i].factors.get(factor) == levels[1]]
        if a and b:
            out.append(np.mean(a, 0) - np.mean(b, 0))
    return out


# ---------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--design", required=True, choices=["main", "strong", "noise", "branching"])
    p.add_argument("--iteration", type=int, default=None)
    p.add_argument("--layers", default=",".join(map(str, LAYERS)))
    p.add_argument("--no-probes", action="store_true")
    p.add_argument("--root", default=P, help="main/strong: directory holding the probing dirs")
    p.add_argument("--tags", default=None, help="main/strong: comma-separated probing dirs under --root "
                                                "(default: the 7B ones); states and base come from the first")
    p.add_argument("--out", default="results/report")
    a = p.parse_args(argv)
    t0 = time.time()
    tags = a.tags.split(",") if a.tags else None
    des = design(a.design, a.iteration, a.root, tags)
    ref = f"{a.root}/{tags[0]}" if tags else f"{P}/initial"
    runs = [r for r in des["runs"] if os.path.exists(r.path)]
    missing = [r.name for r in des["runs"] if not os.path.exists(r.path)]
    if missing:
        print(f"WARNING: missing hidden states for {missing}", flush=True)
    if len(runs) < 2:
        raise SystemExit("fewer than 2 runs available")
    ctrl = [r for r in des.get("stage_control", []) if os.path.exists(r.path)]
    states = probe_data.load(f"{ref}/states.jsonl")
    seeds = np.array([s["seed"] for s in states])
    test_rows = seeds % 5 == 0
    base = np.load(f"{ref}/hidden/base.npy", mmap_mode="r")
    factor_keys = sorted({k for r in runs for k in r.factors})
    layers = [int(x) for x in a.layers.split(",")]
    print(f"design {a.design}: {len(runs)} runs, factors {factor_keys}, layers {layers}", flush=True)

    res = {"design": a.design, "iteration": des["iteration"], "runs": [{"name": r.name, **r.factors} for r in runs],
           "missing": missing, "layers": {}}
    for layer in layers:
        hb = np.asarray(base[:, layer], dtype=np.float32)
        H = [np.asarray(np.load(r.path, mmap_mode="r")[:, layer], dtype=np.float32) for r in runs]
        D = [h - hb for h in H]
        grams = [centered_gram(h) for h in H]
        ranks = [rdm_ranks(h[test_rows]) for h in H]
        bases = [top_basis(d) for d in D]
        sims = {"cka": {}, "rsa": {}, "overlap": {}}
        pairs_out = []
        for i, j in itertools.combinations(range(len(runs)), 2):
            sims["cka"][(i, j)] = cka_from_grams(grams[i], grams[j])
            sims["rsa"][(i, j)] = spearman_from_ranks(ranks[i], ranks[j])
            sims["overlap"][(i, j)] = subspace_overlap(bases[i], bases[j])
            pairs_out.append({"a": runs[i].name, "b": runs[j].name, "differ": list(differing(runs[i], runs[j], factor_keys)),
                              **{m: sims[m][(i, j)] for m in sims}})
        by_cat = {}
        for pr in pairs_out:
            by_cat.setdefault("+".join(pr["differ"]) or "nothing", []).append(pr)
        rec = {"pairs": pairs_out,
               "by_category": {c: {m: {"mean": float(np.mean([x[m] for x in v])), "sd": float(np.std([x[m] for x in v])),
                                       "n": len(v)} for m in sims} for c, v in by_cat.items()},
               "tests": {}, "reliability": {}}
        for factor, levels in des["tests"].items():
            rec["tests"][factor] = {m: similarity_test(runs, sims[m], factor, levels, des["scope"]) for m in sims}
            rec["reliability"][factor] = signature_reliability(unit_signatures(runs, D, factor, levels, des["unit"]))
        if ctrl:  # positive control: training-stage signature, late minus early, one per unit
            Dc = {r.name: np.asarray(np.load(r.path, mmap_mode="r")[:, layer], dtype=np.float32) - hb for r in ctrl}
            stage_units = {}
            for r, d in zip(runs, D):
                early = next((c for c in ctrl if c.factors.get("family") == r.factors.get("family")
                              and c.factors.get("reward") == r.factors.get("reward")
                              and c.factors.get("sampling") == r.factors.get("sampling")), None)
                if early is not None:
                    key = tuple(r.factors.get(k) for k in des["unit"])
                    stage_units.setdefault(key, []).append(d - Dc[early.name])
            rec["reliability"]["stage_control"] = signature_reliability([np.mean(v, 0) for v in stage_units.values()])
        res["layers"][layer] = rec
        print(f"layer {layer}: " + "  ".join(
            f"{f}: rel {rec['reliability'][f]['reliability']:.3f} (p {rec['reliability'][f]['p_perm']:.3f})"
            for f in rec["reliability"] if rec["reliability"][f].get("reliability") is not None)
            + "  " + "  ".join(f"{f}/{m} same {t['same_level']:.3f} diff {t['different_level']:.3f} p {t['p_perm']:.2f}"
                               for f, tt in rec["tests"].items() for m, t in tt.items() if t["diff"] is not None)
            + f"  ({time.time() - t0:.0f}s)", flush=True)

    if not a.no_probes:
        states, concepts = probe_data.with_all_labels(states)
        train, val, test = seed_split(seeds)
        scores = {}
        for r in runs:
            h = np.load(r.path, mmap_mode="r")
            scores[r.name] = {}
            for c, meta in concepts.items():
                keep = np.array([s[c] is not None for s in states])
                y = [s[c] for s in states if s[c] is not None]
                scores[r.name][c] = float(np.mean([
                    probe(np.asarray(h[keep, layer], dtype=np.float32), y, meta["kind"], meta.get("classes"),
                          train[keep], val[keep], test[keep], device="cpu")["test"] for layer in (20, 24, 28)]))
            print(f"probes {r.name} ({time.time() - t0:.0f}s)", flush=True)
        res["probes"] = scores
        res["probe_tests"] = {}
        for factor, levels in des["tests"].items():
            sub = [r for r in runs if r.factors[factor] in levels]
            for c in concepts:
                def stat(lab):
                    A = [scores[r.name][c] for r, l in zip(sub, lab) if l == levels[0]]
                    B = [scores[r.name][c] for r, l in zip(sub, lab) if l == levels[1]]
                    return float(np.mean(A) - np.mean(B))
                obs = stat([r.factors[factor] for r in sub])
                null = [stat(lab) for lab in labelings(sub, factor)]
                res["probe_tests"][f"{factor}|{c}"] = {"diff": obs, "p_perm": float(np.mean([abs(n) >= abs(obs) - 1e-12 for n in null]))}
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.design}.json")
    json.dump(res, open(path, "w"), indent=1)
    print("wrote", path, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
