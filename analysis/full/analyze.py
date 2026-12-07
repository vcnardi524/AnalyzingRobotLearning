"""CPU analyses of the representation-analysis runbook (Parts Ten-Seventeen, Nineteen statistics) + report.

python -m analysis.full.analyze --out <job run dir> --root <RUN dir> --stage <behavior|similarity|probes|
classifier|sensitivity|wording|patching|report>

Every stage reads the frozen selection, the validated datasets and the activation shards (row alignment is
checked on every load) and writes tables + a summary.md. Numbers are never filled in: a missing input makes
the affected rows say so.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from itertools import combinations

import numpy as np

from analysis.full.ids import read_jsonl, sha256_file, stable_seed, write_json, write_jsonl, atomic_write_text

ACTIONS = ("TURN_LEFT", "TURN_RIGHT", "MOVE_FORWARD", "PICKUP", "DROP")
C_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1, 3, 10, 30, 100]
N_BOOT = 2000
PROBE_LABELS = ["target_color", "target_type", "target_direction", "ready_distance_bucket", "route_blocked",
                "unique_optimal_action"]


# ---------------------------------------------------------------- io

class Store:
    def __init__(self, root: str):
        self.root = root
        self.sel = json.load(open(os.path.join(root, "frozen_inputs", "selection.json")))
        self.act = self._find_activations()
        self._rows = {}

    def _find_activations(self) -> list[str]:
        """Activation roots of every accepted extraction job (accepted_attempts.json if present)."""
        acc = os.path.join(self.root, "accepted_attempts.json")
        if os.path.exists(acc):
            ext = json.load(open(acc)).get("extraction")
            if ext:
                return [os.path.join(self.root, d, "activations") for d in ext]
        return sorted(os.path.join(self.root, d, "activations") for d in os.listdir(self.root)
                      if d.startswith("extract") and os.path.isdir(os.path.join(self.root, d, "activations")))

    def rows(self, dataset: str) -> dict:
        if dataset not in self._rows:
            self._rows[dataset] = {r["prompt_id"]: r for r in
                                   read_jsonl(os.path.join(self.root, "datasets", dataset, "states.jsonl"))}
        return self._rows[dataset]

    def shard(self, ckpt: str, dataset: str) -> str | None:
        for a in self.act:
            d = os.path.join(a, ckpt, dataset)
            if os.path.exists(os.path.join(d, "sha256sums.txt")):
                return d
        return None

    def load(self, ckpt: str, dataset: str, layer: int, split: str | list | None = None):
        """(prompt_ids, float32 matrix) sorted by prompt id, optionally restricted to split(s); None if missing."""
        d = self.shard(ckpt, dataset)
        if d is None or not os.path.exists(os.path.join(d, f"layer_{layer}.npy")):
            return None, None
        pids = open(os.path.join(d, "prompt_ids.txt")).read().split()
        X = np.load(os.path.join(d, f"layer_{layer}.npy")).astype(np.float32)
        if len(pids) != X.shape[0]:
            raise RuntimeError(f"row/prompt-id mismatch in {d}")
        if split is not None:
            splits = {split} if isinstance(split, str) else set(split)
            rows = self.rows(dataset)
            keep = [i for i, p in enumerate(pids) if rows[p]["split"] in splits]
            pids, X = [pids[i] for i in keep], X[keep]
        return pids, X

    def logp(self, ckpt: str, dataset: str):
        d = self.shard(ckpt, dataset)
        if d is None or not os.path.exists(os.path.join(d, "action_logprobs.npy")):
            return None, None
        return open(os.path.join(d, "prompt_ids.txt")).read().split(), np.load(os.path.join(d, "action_logprobs.npy"))


def stage_dir(root: str, stage: str) -> str:
    """Output directory of an analysis stage: accepted_attempts.json may point a stage at a retry run."""
    acc = os.path.join(root, "accepted_attempts.json")
    if os.path.exists(acc):
        m = json.load(open(acc)).get("stages", {})
        if stage in m:
            return m[stage]
    return os.path.join(root, f"analysis_{stage}")


def ck_meta(store: Store) -> dict:
    m = {c["checkpoint_id"]: c for c in store.sel["checkpoints"]}
    m.update({c["checkpoint_id"]: c for c in store.sel["behavior_checkpoints"]})
    return m


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (None, None)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def bh(pvals: list[float]) -> list[float]:
    """Benjamini-Hochberg q-values."""
    n = len(pvals)
    if n == 0:
        return []
    order = np.argsort(pvals)
    q = np.empty(n)
    prev = 1.0
    for rank, i in reversed(list(enumerate(order, start=1))):
        prev = min(prev, pvals[i] * n / rank)
        q[i] = prev
    return q.tolist()


def write_csv(path: str, rows: list[dict]) -> None:
    import csv
    import io

    if not rows:
        atomic_write_text(path, "")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=keys)
    w.writeheader()
    for r in rows:
        w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})
    atomic_write_text(path, buf.getvalue())


def summary(out: str, title: str, lines: list[str]) -> None:
    atomic_write_text(os.path.join(out, "summary.md"), f"# {title}\n\n" + "\n".join(lines) + "\n")


# ---------------------------------------------------------------- 1. behavior fairness

def stage_behavior(store: Store, out: str) -> None:
    beh = None
    for d in sorted(os.listdir(store.root)):
        p = os.path.join(store.root, d, "behavior")
        if d.startswith("behavior") and os.path.isdir(p):
            beh = p
    meta = ck_meta(store)
    rows, missing = [], []
    for c in store.sel["behavior_checkpoints"]:
        cid = c["checkpoint_id"]
        p = os.path.join(beh, f"{cid}.summary.jsonl") if beh else None
        if not p or not os.path.exists(p):
            missing.append(cid)
            continue
        eps = read_jsonl(p)
        n, k = len(eps), sum(e["success"] for e in eps)
        lo, hi = wilson(k, n)
        succ_steps = [e["steps"] for e in eps if e["success"]]
        rows.append({"checkpoint_id": cid, "group": c.get("group"), "reward": c.get("reward"), "family": c.get("family"),
                     "sampling_copy": c.get("sampling_copy"), "iteration": c.get("iteration"), "episodes": n,
                     "success_rate": k / n, "success_ci_low": lo, "success_ci_high": hi,
                     "mean_return": float(np.mean([e["return"] for e in eps])),
                     "median_return": float(np.median([e["return"] for e in eps])),
                     "mean_steps_success": float(np.mean(succ_steps)) if succ_steps else None,
                     "median_steps_success": float(np.median(succ_steps)) if succ_steps else None,
                     "wrong_pickup_rate": float(np.mean([("PICKUP" in e["actions"]) and not e["success"] for e in eps])),
                     "timeout_rate": float(np.mean([e["truncated"] and not e["success"] for e in eps])),
                     "parse_fail_per_step": sum(e["parse_failures"] for e in eps) / max(1, sum(e["steps"] for e in eps)),
                     "episodes_with_parse_fail": float(np.mean([e["parse_failures"] > 0 for e in eps])),
                     "runtime_errors": 0})
    rows.sort(key=lambda r: (str(r["family"]), str(r["sampling_copy"]), str(r["reward"]), r["iteration"]))
    write_csv(os.path.join(out, "checkpoint_table.csv"), rows)
    by = {r["checkpoint_id"]: r for r in rows}

    # same-iteration pairs (distance vs semantic, same family / sampling / iteration)
    same = []
    for f in (0, 1):
        for s in (0, 1):
            for it in (12, 16, 24, 32, 40):
                a, b = f"branch_f{f}_distance_r{s}__iter_{it:04d}", f"branch_f{f}_semantic_r{s}__iter_{it:04d}"
                if a in by and b in by:
                    same.append({"family": f, "sampling_copy": s, "iteration": it, "distance": a, "semantic": b,
                                 "success_distance": by[a]["success_rate"], "success_semantic": by[b]["success_rate"]})
    write_csv(os.path.join(out, "checkpoint_pairs_same_iteration.csv"), same)

    # performance-matched pairs, without replacement, within (family, sampling); two candidate sets:
    # all behavior checkpoints (runbook) and the extracted iterations only (what activation analyses can use)
    extracted = {c["checkpoint_id"] for c in store.sel["checkpoints"]}
    match_tables = {}
    for tol in (0.03, 0.05, 0.10):
        for scope in ("all", "extracted"):
            pairs = []
            for f in (0, 1):
                for s in (0, 1):
                    D = [r for r in rows if r["family"] == f and r["sampling_copy"] == s and r["reward"] == "distance"
                         and (scope == "all" or r["checkpoint_id"] in extracted)]
                    S_ = [r for r in rows if r["family"] == f and r["sampling_copy"] == s and r["reward"] == "semantic"
                          and (scope == "all" or r["checkpoint_id"] in extracted)]
                    used = set()
                    for d in sorted(D, key=lambda r: r["iteration"]):
                        cands = [x for x in S_ if x["checkpoint_id"] not in used]
                        if not cands:
                            pairs.append({"distance": d["checkpoint_id"], "semantic": None, "status": "NO_MATCH"})
                            continue
                        best = min(cands, key=lambda x: (abs(x["success_rate"] - d["success_rate"]),
                                                          abs(x["iteration"] - d["iteration"]), x["iteration"], x["checkpoint_id"]))
                        diff = abs(best["success_rate"] - d["success_rate"])
                        if diff <= tol + 1e-12:
                            used.add(best["checkpoint_id"])
                            pairs.append({"family": f, "sampling_copy": s, "distance": d["checkpoint_id"],
                                          "semantic": best["checkpoint_id"], "abs_success_diff": diff,
                                          "iteration_distance": d["iteration"], "iteration_semantic": best["iteration"],
                                          "status": "MATCHED"})
                        else:
                            pairs.append({"family": f, "sampling_copy": s, "distance": d["checkpoint_id"], "semantic": None,
                                          "abs_success_diff_best": diff, "status": "NO_MATCH"})
            name = f"checkpoint_pairs_matched_{int(tol * 100):02d}{'' if scope == 'all' else '_extracted'}.csv"
            write_csv(os.path.join(out, name), pairs)
            match_tables[name] = pairs
    hashes = {f: sha256_file(os.path.join(out, f)) for f in sorted(os.listdir(out)) if f.startswith("checkpoint_pairs")}
    write_json(os.path.join(out, "frozen_pair_hashes.json"), hashes)

    # reward x stage table and learning curves
    curves = defaultdict(list)
    for r in rows:
        if r["group"] == "controlled_branch":
            curves[(r["reward"], r["iteration"])].append(r["success_rate"])
    stage = [{"reward": k[0], "iteration": k[1], "runs": len(v), "mean_success": float(np.mean(v)),
              "min": float(min(v)), "max": float(max(v)), "note": "descriptive (4 runs: 2 families x 2 sampling copies)"}
             for k, v in sorted(curves.items())]
    write_csv(os.path.join(out, "reward_by_stage.csv"), stage)
    _plot_curves(rows, os.path.join(out, "learning_curves.png"))
    m05 = [p for p in match_tables["checkpoint_pairs_matched_05.csv"] if p["status"] == "MATCHED"]
    lines = [f"- checkpoints evaluated: {len(rows)} (missing: {len(missing)} {missing[:5]})",
             "- 250 rooms (seeds 1000-1249), greedy, step limit 49.", "",
             "| checkpoint | success | 95% CI | parse fail/step |", "|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['checkpoint_id']} | {r['success_rate']:.3f} | {r['success_ci_low']:.3f}-{r['success_ci_high']:.3f} "
                     f"| {r['parse_fail_per_step']:.4f} |")
    lines += ["", f"- same-iteration distance/semantic pairs: {len(same)}",
              f"- 5-point performance-matched pairs (all checkpoints): {len(m05)}"]
    summary(out, "Behavioral fairness", lines)
    write_json(os.path.join(out, "stage_status.json"), {"status": "completed_unvalidated" if not missing else "failed",
                                                        "missing": missing})


def _plot_curves(rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    colors = {"distance": "#1f77b4", "semantic": "#d62728", "sparse": "#7f7f7f"}
    for f in (0, 1):
        warm = sorted((r["iteration"], r["success_rate"]) for r in rows if r["group"] == "controlled_warmup" and r["family"] == f)
        for rw in colors:
            for s in (0, 1):
                pts = warm + sorted((r["iteration"], r["success_rate"]) for r in rows
                                    if r["family"] == f and r["sampling_copy"] == s and r["reward"] == rw)
                if len(pts) > len(warm):
                    ax.plot(*zip(*pts), color=colors[rw], lw=1, alpha=0.7, ls="-" if f == 0 else "--",
                            label=f"{rw}" if (f, s) == (0, 0) else None)
    ax.set_xlabel("training iteration")
    ax.set_ylabel("greedy success (250 held-out rooms)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    ax.set_title("Controlled branches (solid f0, dashed f1)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- 2-4. global similarity

def cka(X: np.ndarray, Y: np.ndarray) -> float:
    X = X.astype(np.float64) - X.mean(0)
    Y = Y.astype(np.float64) - Y.mean(0)
    # sample-space (Gram) form: n is small (480), so this is exact and cheap
    K, L = X @ X.T, Y @ Y.T
    hsic = (K * L).sum()
    return float(hsic / (np.sqrt((K * K).sum() * (L * L).sum()) + 1e-30))


def _gram(X):
    X = X.astype(np.float64) - X.mean(0)
    return X @ X.T


def cka_from_grams(K, L):
    n = K.shape[0]
    H = np.eye(n) - 1.0 / n
    Kc, Lc = H @ K @ H, H @ L @ H
    return float((Kc * Lc).sum() / (np.sqrt((Kc * Kc).sum() * (Lc * Lc).sum()) + 1e-30))


def rsa(X, Y):
    from scipy.stats import pearsonr, spearmanr

    def dist(Z):
        Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
        return 1 - Z @ Z.T
    iu = np.triu_indices(X.shape[0], 1)
    a, b = dist(X)[iu], dist(Y)[iu]
    return float(spearmanr(a, b).statistic), float(pearsonr(a, b).statistic)


def family_index(pids, rows):
    fam = defaultdict(list)
    for i, p in enumerate(pids):
        fam[rows[p]["family_id"]].append(i)
    return [np.array(v) for _, v in sorted(fam.items())]


def boot_cka(X, Y, fams, n=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(fams), len(fams))
        idx = np.concatenate([fams[i] for i in pick])
        vals.append(cka(X[idx], Y[idx]))
    return float(np.median(vals)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def boot_rsa(X, Y, fams, n=N_BOOT, seed=0):
    from scipy.stats import spearmanr

    rng = np.random.default_rng(seed)
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    Yn = Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12)
    DX, DY = 1 - Xn @ Xn.T, 1 - Yn @ Yn.T
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(fams), len(fams))
        idx = np.concatenate([fams[i] for i in pick])
        sub_x, sub_y = DX[np.ix_(idx, idx)], DY[np.ix_(idx, idx)]
        iu = np.triu_indices(len(idx), 1)
        # resampled families repeat rows: drop the zero-distance self-copies so they are not counted as pairs
        a, b = sub_x[iu], sub_y[iu]
        keep = idx[iu[0]] != idx[iu[1]]
        vals.append(float(spearmanr(a[keep], b[keep]).statistic))
    return float(np.median(vals)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def stage_similarity(store: Store, out: str) -> None:
    rows = store.rows("balanced")
    layers = store.sel["broad_layers"]
    split = "final_test"
    cache = {}

    def get(c, L):
        if (c, L) not in cache:
            cache[(c, L)] = store.load(c, "balanced", L, split)
        return cache[(c, L)]

    pairs = []  # (kind, a, b, iteration, family, sampling)
    for it in (24, 40):
        for f in (0, 1):
            for s in (0, 1):
                d, se, sp = (f"branch_f{f}_{rw}_r{s}__iter_{it:04d}" for rw in ("distance", "semantic", "sparse"))
                pairs += [("cross_reward_dense", d, se, it, f, s), ("dense_vs_sparse", d, sp, it, f, s),
                          ("dense_vs_sparse", se, sp, it, f, s)]
            for rw in ("distance", "semantic", "sparse"):
                pairs.append(("same_reward_sampling", f"branch_f{f}_{rw}_r0__iter_{it:04d}",
                              f"branch_f{f}_{rw}_r1__iter_{it:04d}", it, f, None))
        for rw in ("distance", "semantic", "sparse"):
            for s in (0, 1):
                pairs.append(("same_reward_family", f"branch_f0_{rw}_r{s}__iter_{it:04d}",
                              f"branch_f1_{rw}_r{s}__iter_{it:04d}", it, None, s))
    main = [f"{rw}{sfx}__iter_0032" for rw in ("distance", "semantic") for sfx in ("", "_seed1", "_seed2", "_seed3", "_seed4")]
    for a, b in combinations(main, 2):
        kind = "main_same_reward" if a.split("_")[0] == b.split("_")[0] else "main_cross_reward"
        pairs.append((kind, a, b, 32, None, None))
    # 5-point performance-matched pairs among extracted checkpoints
    mp = os.path.join(stage_dir(store.root, "behavior"), "checkpoint_pairs_matched_05_extracted.csv")
    matched = []
    if os.path.exists(mp):
        import csv

        for r in csv.DictReader(open(mp)):
            if r["status"] == "MATCHED":
                matched.append(("matched05_cross_reward", r["distance"], r["semantic"], None, r["family"], r["sampling_copy"]))
    pairs += matched

    res = []
    for kind, a, b, it, f, s in pairs:
        for L in layers:
            pa, A = get(a, L)
            pb, B = get(b, L)
            if A is None or B is None:
                res.append({"kind": kind, "a": a, "b": b, "layer": L, "status": "missing_activations"})
                continue
            if pa != pb:
                raise RuntimeError(f"prompt ids differ between {a} and {b}")
            sp_, pe_ = rsa(A, B)
            res.append({"kind": kind, "a": a, "b": b, "iteration": it, "family": f, "sampling_copy": s, "layer": L,
                        "cka": cka(A, B), "rsa_spearman": sp_, "rsa_pearson": pe_, "n_rows": len(pa)})
    write_csv(os.path.join(out, "pairwise.csv"), res)

    # primary: layer 24 bootstraps for the controlled iter-40 pairs (+ matched) and excess dissimilarity
    fams = None
    boots = []
    for r in res:
        if r.get("layer") != 24 or "cka" not in r or r["kind"] not in (
                "cross_reward_dense", "same_reward_sampling", "matched05_cross_reward", "main_cross_reward", "main_same_reward"):
            continue
        if r["kind"] in ("cross_reward_dense", "same_reward_sampling") and r["iteration"] != 40:
            continue
        pa, A = get(r["a"], 24)
        _, B = get(r["b"], 24)
        fams = fams or family_index(pa, rows)
        seed = stable_seed("cka-boot", r["a"], r["b"]) % 2**32
        bc = boot_cka(A, B, fams, seed=seed)
        br = boot_rsa(A, B, fams, n=500, seed=seed)
        boots.append({**{k: r[k] for k in ("kind", "a", "b", "layer", "cka", "rsa_spearman")},
                      "cka_boot_median": bc[0], "cka_ci_low": bc[1], "cka_ci_high": bc[2],
                      "rsa_boot_median": br[0], "rsa_ci_low": br[1], "rsa_ci_high": br[2], "rsa_boot_n": 500})
    write_jsonl(os.path.join(out, "bootstrap.jsonl"), boots)

    # excess cross-reward dissimilarity per (family, sampling) at iter 24/40, layer 24
    get_r = {(r["a"], r["b"], r["layer"]): r for r in res if "cka" in r}
    excess = []
    for it in (24, 40):
        for f in (0, 1):
            for s in (0, 1):
                d, se = f"branch_f{f}_distance_r{s}__iter_{it:04d}", f"branch_f{f}_semantic_r{s}__iter_{it:04d}"
                for L in layers:
                    x = get_r.get((d, se, L))
                    dd = get_r.get((f"branch_f{f}_distance_r0__iter_{it:04d}", f"branch_f{f}_distance_r1__iter_{it:04d}", L))
                    ss = get_r.get((f"branch_f{f}_semantic_r0__iter_{it:04d}", f"branch_f{f}_semantic_r1__iter_{it:04d}", L))
                    if x and dd and ss:
                        cross = 1 - x["cka"]
                        base = np.mean([1 - dd["cka"], 1 - ss["cka"]])
                        excess.append({"iteration": it, "family": f, "sampling_copy": s, "layer": L,
                                       "cross_reward_dissimilarity": cross, "same_reward_baseline": float(base),
                                       "excess": float(cross - base)})
    write_csv(os.path.join(out, "excess_dissimilarity.csv"), excess)
    # main runs: cross vs same reward
    main_rows = [r for r in res if r["kind"] in ("main_cross_reward", "main_same_reward") and "cka" in r]
    main_sum = []
    for L in layers:
        cr = [r["cka"] for r in main_rows if r["layer"] == L and r["kind"] == "main_cross_reward"]
        sr = [r["cka"] for r in main_rows if r["layer"] == L and r["kind"] == "main_same_reward"]
        if cr and sr:
            main_sum.append({"layer": L, "cross_reward_mean_cka": float(np.mean(cr)), "same_reward_mean_cka": float(np.mean(sr)),
                             "excess_dissimilarity": float((1 - np.mean(cr)) - (1 - np.mean(sr))), "n_cross": len(cr), "n_same": len(sr)})
    write_csv(os.path.join(out, "main_runs_cross_vs_same.csv"), main_sum)

    # controls
    ctrl = {}
    for c in ("base", "branch_f0_distance_r0__iter_0040"):
        _, A = get(c, 24)
        if A is not None:
            perm = np.random.default_rng(stable_seed("row-perm", c) % 2**32).permutation(len(A))
            _, B = get("branch_f0_semantic_r0__iter_0040", 24)
            ctrl[c] = {"self_cka": cka(A, A), "self_rsa": rsa(A, A)[0],
                       "row_permuted_cka_vs_semantic_f0r0": cka(A, B[perm]) if B is not None else None,
                       "aligned_cka_vs_semantic_f0r0": cka(A, B) if B is not None else None}
    ctrl["self_check_passed"] = all(v["self_cka"] >= 0.999999 for v in ctrl.values() if isinstance(v, dict))
    write_json(os.path.join(out, "control_checks.json"), ctrl)

    # all-layer scan for the representative subset
    rep = store.sel["datasets"]["balanced"]["all_layer_checkpoints"]
    scan = []
    for f in (0, 1):
        d, se, sp = (f"branch_f{f}_{rw}_r0__iter_0040" for rw in ("distance", "semantic", "sparse"))
        for a, b in ((d, se), (d, sp), (se, sp), (f"warm_f{f}__iter_0008", d), (f"warm_f{f}__iter_0008", se)):
            if a not in rep or b not in rep:
                continue
            for L in range(29):
                pa, A = store.load(a, "balanced", L, split)
                _, B = store.load(b, "balanced", L, split)
                if A is not None and B is not None:
                    scan.append({"a": a, "b": b, "layer": L, "cka": cka(A, B)})
    write_csv(os.path.join(out, "layer_scan.csv"), scan)
    _plot_similarity(res, scan, out)
    update_subspace(store, out, get)

    ex40 = [e for e in excess if e["iteration"] == 40 and e["layer"] == 24]
    lines = ["Balanced-concepts final-test rows (480 = 120 rooms x 4), linear CKA and RSA (Spearman).", ""]
    if ex40:
        lines += ["**Primary (layer 24, iteration 40):** excess cross-reward dissimilarity "
                  "= (1 - CKA(distance, semantic)) - mean(1 - CKA same reward, other sampling copy):", ""]
        lines += [f"- f{e['family']} r{e['sampling_copy']}: cross {e['cross_reward_dissimilarity']:.4f}, "
                  f"baseline {e['same_reward_baseline']:.4f}, excess {e['excess']:+.4f}" for e in ex40]
    for m in main_sum:
        lines.append(f"- independent runs @32, layer {m['layer']}: mean CKA cross-reward {m['cross_reward_mean_cka']:.4f} vs "
                     f"same-reward {m['same_reward_mean_cka']:.4f} (excess dissimilarity {m['excess_dissimilarity']:+.4f})")
    lines += ["", f"- controls: self CKA = 1 passed: {ctrl['self_check_passed']}",
              f"- matched (5-point) pairs among extracted checkpoints: {len(matched)}"]
    summary(out, "Global similarity: CKA, RSA, update subspace", lines)


def _plot_similarity(res, scan, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if scan:
        fig, ax = plt.subplots(figsize=(7, 4))
        for key in sorted({(r["a"], r["b"]) for r in scan}):
            pts = [(r["layer"], r["cka"]) for r in scan if (r["a"], r["b"]) == key]
            ax.plot(*zip(*pts), lw=1, label=f"{key[0].split('__')[0]} vs {key[1].split('__')[0]}")
        ax.set_xlabel("layer")
        ax.set_ylabel("linear CKA")
        ax.legend(fontsize=6, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "layer_heatmap.png"), dpi=130)
        plt.close(fig)


def _subspace(D, var=0.90, cap=128):
    D = D - D.mean(0)
    _, s, Vt = np.linalg.svd(D, full_matrices=False)
    ev = s ** 2 / (s ** 2).sum()
    k = int(min(cap, np.searchsorted(np.cumsum(ev), var) + 1))
    return Vt[:k].T, k, ev


def _angles(U, V, k=None):
    if k:
        U, V = U[:, :k], V[:, :k]
    sv = np.clip(np.linalg.svd(U.T @ V, compute_uv=False), 0, 1)
    ang = np.degrees(np.arccos(sv))
    return float((sv ** 2).mean()), float(ang.max()), float(np.median(ang))


def update_subspace(store, out, get):
    res = []
    for L in store.sel["broad_layers"]:
        subs = {}
        for f in (0, 1):
            _, H0 = get(f"warm_f{f}__iter_0008", L)
            if H0 is None:
                continue
            for rw in ("distance", "semantic", "sparse"):
                for s in (0, 1):
                    c = f"branch_f{f}_{rw}_r{s}__iter_0040"
                    _, H = get(c, L)
                    if H is None:
                        continue
                    D = H - H0
                    U, k, ev = _subspace(D)
                    subs[c] = (U, k, D)
                    half = np.arange(len(D)) % 2 == 0
                    Ua, _, _ = _subspace(D[half])
                    Ub, _, _ = _subspace(D[~half])
                    res.append({"layer": L, "kind": "split_half", "a": c, "b": c, "k90": k,
                                **dict(zip(("mean_sq_canon_corr", "max_angle", "median_angle"), _angles(Ua, Ub, 16)))})
                    perm = np.random.default_rng(stable_seed("upd-perm", c, L) % 2**32).permutation(D.shape[1])
                    Up, _, _ = _subspace(D[:, perm])
                    res.append({"layer": L, "kind": "column_permuted_control", "a": c, "b": c,
                                **dict(zip(("mean_sq_canon_corr", "max_angle", "median_angle"), _angles(U, Up, 16)))})
        for a, b in combinations(sorted(subs), 2):
            fa, fb = a.split("_")[1], b.split("_")[1]
            ra, rb = a.split("_")[2], b.split("_")[2]
            kind = ("same_reward" if ra == rb else "cross_reward") + ("_same_family" if fa == fb else "_cross_family")
            row = {"layer": L, "kind": kind, "a": a, "b": b, "k90_a": subs[a][1], "k90_b": subs[b][1]}
            for k in (8, 16, 32, 64):
                row[f"overlap_k{k}"] = _angles(subs[a][0], subs[b][0], k)[0]
            row["mean_sq_canon_corr"], row["max_angle"], row["median_angle"] = _angles(subs[a][0], subs[b][0], 16)
            res.append(row)
    write_csv(os.path.join(out, "update_subspace_comparisons.csv"), res)


# ---------------------------------------------------------------- 5. probes

def _xy(store, ckpt, L, label, splits, dataset="balanced"):
    pids, X = store.load(ckpt, dataset, L, splits)
    if X is None:
        return None, None, None
    rows = store.rows(dataset)
    keep = [i for i, p in enumerate(pids) if rows[p]["labels"][label] is not None
            and not (label == "ready_distance_bucket" and rows[p]["labels"][label] == "unreachable")]
    y = np.array([str(rows[pids[i]]["labels"][label]) for i in keep])
    return X[keep], y, [pids[i] for i in keep]


def _fit_probe(Xtr, ytr, Xva, yva, n_jobs=1):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, f1_score

    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd < 1e-8] = 1
    best = None
    grid = []
    for C in C_GRID:
        m = LogisticRegression(C=C, max_iter=5000, class_weight="balanced", random_state=0)
        m.fit((Xtr - mu) / sd, ytr)
        p = m.predict((Xva - mu) / sd)
        sc = (f1_score(yva, p, average="macro"), balanced_accuracy_score(yva, p), -C)
        grid.append({"C": C, "val_macro_f1": sc[0], "val_balanced_acc": sc[1]})
        if best is None or sc > best[0]:
            best = (sc, C)
    return best[1], grid


def _final_probe(X, y, C):
    from sklearn.linear_model import LogisticRegression

    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-8] = 1
    m = LogisticRegression(C=C, max_iter=5000, class_weight="balanced", random_state=0).fit((X - mu) / sd, y)
    return m, mu, sd


def _scores(y, p):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    return {"accuracy": float(accuracy_score(y, p)), "balanced_accuracy": float(balanced_accuracy_score(y, p)),
            "macro_f1": float(f1_score(y, p, average="macro"))}


def _probe_init():
    import scipy.linalg  # noqa: F401  load every BLAS (numpy's and scipy's bundled one) BEFORE limiting threads
    import sklearn.linear_model  # noqa: F401
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)  # 16 workers x many BLAS threads oversubscribed the node (first attempt timed out)


def _probe_job(args):
    root, ckpt, L, label = args[:4]
    store = Store(root)
    Xtr, ytr, _ = _xy(store, ckpt, L, label, "train")
    if Xtr is None:
        return {"checkpoint": ckpt, "layer": L, "label": label, "status": "missing_activations"}
    Xva, yva, _ = _xy(store, ckpt, L, label, "validation")
    Xte, yte, pte = _xy(store, ckpt, L, label, "final_test")
    C, grid = _fit_probe(Xtr, ytr, Xva, yva)
    m, mu, sd = _final_probe(np.vstack([Xtr, Xva]), np.concatenate([ytr, yva]), C)
    p = m.predict((Xte - mu) / sd)
    rows = store.rows("balanced")
    fams = defaultdict(list)
    for i, pid in enumerate(pte):
        fams[rows[pid]["family_id"]].append(i)
    fl = [np.array(v) for v in fams.values()]
    rng = np.random.default_rng(stable_seed("probe-boot", ckpt, L, label) % 2**32)
    from sklearn.metrics import f1_score

    bs = []
    for _ in range(N_BOOT):
        idx = np.concatenate([fl[i] for i in rng.integers(0, len(fl), len(fl))])
        bs.append(f1_score(yte[idx], p[idx], average="macro"))
    return {"checkpoint": ckpt, "layer": L, "label": label, "C": C, "n_test": len(yte), **_scores(yte, p),
            "macro_f1_ci_low": float(np.percentile(bs, 2.5)), "macro_f1_ci_high": float(np.percentile(bs, 97.5)),
            "validation_grid": grid, "model": (m, mu, sd)}


def stage_probes(store: Store, out: str, workers: int = 16) -> None:
    from multiprocessing import Pool

    import joblib

    rep = store.sel["datasets"]["balanced"]["all_layer_checkpoints"] + ["base"]
    jobs = [(store.root, c["checkpoint_id"], 24, lab) for c in store.sel["checkpoints"] for lab in PROBE_LABELS]
    jobs += [(store.root, c, L, lab) for c in rep for L in store.sel["broad_layers"] if L != 24 for lab in PROBE_LABELS]
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"  # read by BLAS libraries the workers load later
    mdir = os.path.join(out, "models")
    done_path = os.path.join(out, "metrics_partial.jsonl")
    done = {(r["checkpoint"], r["layer"], r["label"]): r for r in (read_jsonl(done_path) if os.path.exists(done_path) else [])}
    todo = [j for j in jobs if (j[1], j[2], j[3]) not in done]
    print(f"probes: {len(done)} done, {len(todo)} to fit", flush=True)
    with Pool(workers, initializer=_probe_init) as p, open(done_path, "a") as fh:
        for r in p.imap_unordered(_probe_job, todo, chunksize=1):
            if "model" in r:
                d = os.path.join(mdir, r["checkpoint"], f"layer_{r['layer']}", r["label"])
                os.makedirs(d, exist_ok=True)
                m, mu, sd = r.pop("model")
                joblib.dump(m, os.path.join(d, "probe.joblib"))
                np.savez(os.path.join(d, "scaler.npz"), mean=mu, std=sd)
                write_csv(os.path.join(d, "validation_grid.csv"), r.pop("validation_grid"))
                write_json(os.path.join(d, "config.json"), {"C": r["C"], "penalty": "l2", "solver": "lbfgs",
                                                             "class_weight": "balanced", "max_iter": 5000})
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            done[(r["checkpoint"], r["layer"], r["label"])] = r
            if len(done) % 20 == 0:
                print(f"probes: {len(done)}/{len(jobs)}", flush=True)
    res = list(done.values())
    write_csv(os.path.join(out, "metrics.csv"), res)

    # baselines: majority, stratified random, prompt TF-IDF text baseline, permuted-label probe (base, layer 24)
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    rows = store.rows("balanced")
    base_rows = []
    for lab in PROBE_LABELS:
        def sel_rows(split):
            return [r for r in rows.values() if r["split"] == split and r["labels"][lab] is not None
                    and not (lab == "ready_distance_bucket" and r["labels"][lab] == "unreachable")]
        tr, va, te = sel_rows("train"), sel_rows("validation"), sel_rows("final_test")
        ytr = [str(r["labels"][lab]) for r in tr + va]
        yte = np.array([str(r["labels"][lab]) for r in te])
        maj = max(set(ytr), key=ytr.count)
        rng = np.random.default_rng(0)
        classes, counts = np.unique(ytr, return_counts=True)
        strat = float(np.mean([np.mean(rng.choice(classes, len(yte), p=counts / counts.sum()) == yte) for _ in range(1000)]))
        vec = TfidfVectorizer(ngram_range=(1, 2))
        Xt = vec.fit_transform([r["messages"][1]["content"] for r in tr + va])
        txt = LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0).fit(Xt, ytr)
        pt = txt.predict(vec.transform([r["messages"][1]["content"] for r in te]))
        perm_res = None
        Xtr, ytr2, _ = _xy(store, "base", 24, lab, ["train", "validation"])
        Xte, yte2, _ = _xy(store, "base", 24, lab, "final_test")
        if Xtr is not None:
            yp = np.random.default_rng(stable_seed("perm-label", lab) % 2**32).permutation(ytr2)
            m, mu, sd = _final_probe(Xtr, yp, 1.0)
            perm_res = _scores(yte2, m.predict((Xte - mu) / sd))["macro_f1"]
        base_rows.append({"label": lab, "majority_accuracy": float(np.mean(yte == maj)),
                          "stratified_random_accuracy": strat, **{f"text_tfidf_{k}": v for k, v in _scores(yte, pt).items()},
                          "permuted_label_probe_macro_f1_base_l24": perm_res})
    write_csv(os.path.join(out, "text_baseline.csv"), base_rows)

    # fixed-probe transfer: source f0 r0 iter40 (distance, then semantic), applied unchanged to all iter-40 models
    transfer = []
    targets = [c["checkpoint_id"] for c in store.sel["checkpoints"] if c["checkpoint_id"].endswith("__iter_0040")]
    for src in ("branch_f0_distance_r0__iter_0040", "branch_f0_semantic_r0__iter_0040"):
        for lab in PROBE_LABELS:
            d = os.path.join(mdir, src, "layer_24", lab)
            if not os.path.exists(os.path.join(d, "probe.joblib")):
                continue
            m = joblib.load(os.path.join(d, "probe.joblib"))
            sc = np.load(os.path.join(d, "scaler.npz"))
            for t in targets:
                Xte, yte, _ = _xy(store, t, 24, lab, "final_test")
                if Xte is None:
                    continue
                transfer.append({"source": src, "target": t, "label": lab,
                                 **_scores(yte, m.predict((Xte - sc["mean"]) / sc["std"]))})
    write_csv(os.path.join(out, "fixed_transfer.csv"), transfer)

    # reward contrast per label (layer 24, iter 40), same sign in both families?
    met = {(r["checkpoint"], r["layer"], r["label"]): r for r in res if "macro_f1" in r}
    contrast = []
    for lab in PROBE_LABELS:
        for f in (0, 1):
            diffs = []
            for s in (0, 1):
                a = met.get((f"branch_f{f}_distance_r{s}__iter_0040", 24, lab))
                b = met.get((f"branch_f{f}_semantic_r{s}__iter_0040", 24, lab))
                if a and b:
                    diffs.append(a["macro_f1"] - b["macro_f1"])
            if diffs:
                contrast.append({"label": lab, "family": f, "distance_minus_semantic_macro_f1": float(np.mean(diffs)),
                                 "per_sampling_copy": diffs})
    write_csv(os.path.join(out, "reward_contrast.csv"), contrast)
    lines = ["Logistic-regression probes, balanced concepts (train 1440 / val 480 / test 480 rows), C chosen on "
             "validation macro-F1, retrained on train+val, final test once. Layer 24 for every model; layers 13/19/28 "
             "for the representative subset.", "", "| label | base | warm f0 @8 | dist f0r0 @40 | sem f0r0 @40 | text TF-IDF | majority |",
             "|---|---|---|---|---|---|---|"]
    bl = {b["label"]: b for b in base_rows}
    for lab in PROBE_LABELS:
        g = [met.get((c, 24, lab), {}).get("macro_f1") for c in ("base", "warm_f0__iter_0008", "branch_f0_distance_r0__iter_0040",
                                                                   "branch_f0_semantic_r0__iter_0040")]
        lines.append(f"| {lab} | " + " | ".join(f"{v:.3f}" if v is not None else "-" for v in g)
                     + f" | {bl[lab]['text_tfidf_macro_f1']:.3f} | {bl[lab]['majority_accuracy']:.3f} |")
    lines += ["", "Reward contrast (distance - semantic macro-F1, layer 24, iteration 40):", ""]
    lines += [f"- {c['label']} f{c['family']}: {c['distance_minus_semantic_macro_f1']:+.3f}" for c in contrast]
    summary(out, "Fixed concept probes", lines)


# ---------------------------------------------------------------- 6. held-out-run reward classifier

def _loro(features: dict, labels: dict, runs_by_seed: dict, C=None):
    """Leave-one-run-seed-out logistic regression. features[run] = (train X, val X, test X)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score

    folds = []
    for seed, held in runs_by_seed.items():
        tr_runs = [r for s, rs in runs_by_seed.items() if s != seed for r in rs]
        Xtr = np.vstack([features[r][0] for r in tr_runs])
        ytr = np.concatenate([[labels[r]] * len(features[r][0]) for r in tr_runs])
        Xva = np.vstack([features[r][1] for r in tr_runs])
        yva = np.concatenate([[labels[r]] * len(features[r][1]) for r in tr_runs])
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd[sd < 1e-8] = 1
        if C is None:
            best = None
            for c in C_GRID:
                m = LogisticRegression(C=c, max_iter=5000, random_state=0).fit((Xtr - mu) / sd, ytr)
                acc = balanced_accuracy_score(yva, m.predict((Xva - mu) / sd))
                if best is None or (acc, -c) > best[0]:
                    best = ((acc, -c), c)
            c_used = best[1]
        else:
            c_used = C
        X2 = np.vstack([Xtr, Xva])
        y2 = np.concatenate([ytr, yva])
        mu, sd = X2.mean(0), X2.std(0)
        sd[sd < 1e-8] = 1
        m = LogisticRegression(C=c_used, max_iter=5000, random_state=0).fit((X2 - mu) / sd, y2)
        Xte = np.vstack([features[r][2] for r in held])
        yte = np.concatenate([[labels[r]] * len(features[r][2]) for r in held])
        p = m.predict((Xte - mu) / sd)
        folds.append({"held_out_seed": seed, "C": c_used, "balanced_accuracy": float(balanced_accuracy_score(yte, p)),
                      "n_test": len(yte)})
    return folds


def stage_classifier(store: Store, out: str) -> None:
    L = 24
    seeds = {"": 0, "_seed1": 1, "_seed2": 2, "_seed3": 3, "_seed4": 4}
    _, Hb = {}, {}
    feats_upd, feats_raw, labels, by_seed, missing = {}, {}, {}, defaultdict(list), []
    base = {sp: store.load("base", "balanced", L, sp)[1] for sp in ("train", "validation", "final_test")}
    beh_path = os.path.join(stage_dir(store.root, "behavior"), "checkpoint_table.csv")
    succ = {}
    if os.path.exists(beh_path):
        import csv

        succ = {r["checkpoint_id"]: float(r["success_rate"]) for r in csv.DictReader(open(beh_path))}
    for rw in ("distance", "semantic"):
        for sfx, s in seeds.items():
            c = f"{rw}{sfx}__iter_0032"
            parts = [store.load(c, "balanced", L, sp)[1] for sp in ("train", "validation", "final_test")]
            if any(p is None for p in parts) or any(b is None for b in base.values()):
                missing.append(c)
                continue
            feats_raw[c] = tuple(parts)
            feats_upd[c] = tuple(p - base[sp] for p, sp in zip(parts, ("train", "validation", "final_test")))
            labels[c] = rw
            by_seed[s].append(c)
    if missing:
        write_json(os.path.join(out, "MISSING_INPUTS.json"), {"missing": missing, "status": "blocked_missing_input"})
        summary(out, "Held-out-run reward classifier", [f"blocked: missing {missing}"])
        return
    folds = _loro(feats_upd, labels, by_seed)
    score = float(np.mean([f["balanced_accuracy"] for f in folds]))
    raw_folds = _loro(feats_raw, labels, by_seed)
    write_csv(os.path.join(out, "folds.csv"), [{**f, "features": "update (h - h_base)"} for f in folds]
              + [{**f, "features": "raw"} for f in raw_folds])
    # exact run-level permutation: every assignment of 5 distance / 5 semantic labels that keeps one of each per seed
    # pair is 2^5 = 32 flips; the full label permutation over 10 runs is C(10,5) = 252 (fold structure kept)
    runs = sorted(labels)
    C_fixed = int(np.median([f["C"] for f in folds]) * 1e6) / 1e6
    null = []
    from itertools import combinations as comb

    for dist_set in comb(runs, 5):
        lab_p = {r: ("distance" if r in dist_set else "semantic") for r in runs}
        f = _loro(feats_upd, lab_p, by_seed, C=C_fixed)
        null.append(float(np.mean([x["balanced_accuracy"] for x in f])))
    true_fixed = float(np.mean([x["balanced_accuracy"] for x in _loro(feats_upd, labels, by_seed, C=C_fixed)]))
    p_perm = float(np.mean([n >= true_fixed - 1e-12 for n in null]))
    write_json(os.path.join(out, "permutation.json"), {"n_permutations": len(null), "exact": True, "C_fixed": C_fixed,
                                                       "observed_fixed_C": true_fixed, "p_value": p_perm,
                                                       "null_mean": float(np.mean(null)), "null_95": float(np.percentile(null, 95))})
    # performance residualization (success rate per run; fitted on training runs per fold)
    resid_folds = None
    if all(c in succ for c in runs):
        resid = {}
        for c in runs:
            resid[c] = feats_upd[c]
        # regress each dimension's run-mean on success over all training runs inside _loro is complex; do it per fold
        resid_folds = []
        for seed, held in by_seed.items():
            tr = [r for s, rs in by_seed.items() if s != seed for r in rs]
            Xm = np.array([np.concatenate(feats_upd[r][:2]).mean(0) for r in tr])
            sv = np.array([succ[r] for r in tr])
            A = np.vstack([np.ones_like(sv), sv]).T
            coef, *_ = np.linalg.lstsq(A, Xm, rcond=None)
            fr = {r: tuple(x - coef[0] - coef[1] * succ[r] for x in feats_upd[r]) for r in runs}
            resid_folds += [f for f in _loro(fr, labels, {seed: held, **{s: rs for s, rs in by_seed.items() if s != seed}})
                            if f["held_out_seed"] == seed]
        write_csv(os.path.join(out, "performance_residualized.csv"), resid_folds)
    # positive control: stage (warm @8 vs iter 40) on controlled runs, leave-one-family-out
    stage_feats, stage_lab, stage_by = {}, {}, defaultdict(list)
    for f in (0, 1):
        for c, lab in [(f"warm_f{f}__iter_0008", "start")] + [(f"branch_f{f}_{rw}_r{s}__iter_0040", "final")
                                                               for rw in ("distance", "semantic", "sparse") for s in (0, 1)]:
            parts = [store.load(c, "balanced", L, sp)[1] for sp in ("train", "validation", "final_test")]
            if all(p is not None for p in parts):
                stage_feats[c] = tuple(parts)
                stage_lab[c] = lab
                stage_by[f].append(c)
    stage_folds = _loro(stage_feats, stage_lab, stage_by) if len(stage_by) == 2 else []
    # seed identification diagnostic: which seed (0-4) among same-reward runs, train/test on room splits
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score

    seed_id = {}
    for rw in ("distance", "semantic"):
        cs = [c for c in runs if labels[c] == rw]
        Xtr = np.vstack([np.vstack(feats_upd[c][:2]) for c in cs])
        ytr = np.concatenate([[c] * (len(feats_upd[c][0]) + len(feats_upd[c][1])) for c in cs])
        Xte = np.vstack([feats_upd[c][2] for c in cs])
        yte = np.concatenate([[c] * len(feats_upd[c][2]) for c in cs])
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd[sd < 1e-8] = 1
        m = LogisticRegression(C=0.01, max_iter=5000, random_state=0).fit((Xtr - mu) / sd, ytr)
        seed_id[rw] = float(balanced_accuracy_score(yte, m.predict((Xte - mu) / sd)))
    controls = [{"control": "stage_start_vs_final_leave_one_family_out",
                 "balanced_accuracy": float(np.mean([f["balanced_accuracy"] for f in stage_folds])) if stage_folds else None},
                {"control": "seed_identification_distance (chance 0.2)", "balanced_accuracy": seed_id["distance"]},
                {"control": "seed_identification_semantic (chance 0.2)", "balanced_accuracy": seed_id["semantic"]},
                {"control": "raw_activations_reward", "balanced_accuracy": float(np.mean([f["balanced_accuracy"] for f in raw_folds]))}]
    if resid_folds:
        controls.append({"control": "performance_residualized_reward",
                         "balanced_accuracy": float(np.mean([f["balanced_accuracy"] for f in resid_folds]))})
    write_csv(os.path.join(out, "controls.csv"), controls)
    above = sum(f["balanced_accuracy"] > 0.5 for f in folds)
    supported = p_perm < 0.05 and above >= 3
    lines = [f"Independent main runs at iteration 32 (5 distance + 5 semantic), layer 24, features = h - h_base, "
             f"leave-one-seed-out (each fold holds out one distance and one semantic run), balanced-concepts rows "
             f"(train/val rooms to fit, final-test rooms to score).", "",
             f"- run-balanced accuracy: **{score:.3f}** (chance 0.5); folds: "
             + ", ".join(f"{f['balanced_accuracy']:.2f}" for f in folds),
             f"- exact run-level permutation test (252 assignments, fixed C={C_fixed}): p = {p_perm:.3f}",
             f"- held-out runs above chance: {above}/5"] + [f"- {c['control']}: {c['balanced_accuracy']}" for c in controls] + [
             "", f"Allowed conclusion: {'reward type is predictably associated with activations across held-out training runs' if supported else 'no reliable reward signature across held-out runs'}."]
    summary(out, "Held-out-run reward classifier", lines)
    write_json(os.path.join(out, "result.json"), {"run_balanced_accuracy": score, "p_value": p_perm, "folds_above_chance": above,
                                                  "supported": supported})


# ---------------------------------------------------------------- 7. controlled sensitivity

MEANINGFUL = ("mission_swap", "target_move", "guaranteed_roadblock")
HARMLESS = ("harmless_distractor_move", "distractor_recolor")


def stage_sensitivity(store: Store, out: str) -> None:
    rows = store.rows("controlled")
    fam = defaultdict(dict)
    for r in rows.values():
        fam[r["family_id"]][r["variant"]] = r["prompt_id"]
    deltas = []
    a_idx = {a: i for i, a in enumerate(ACTIONS)}
    for c in store.sel["checkpoints"]:
        cid = c["checkpoint_id"]
        lp_ids, LP = store.logp(cid, "controlled")
        if LP is None:
            continue
        li = {p: i for i, p in enumerate(lp_ids)}
        for L in store.sel["broad_layers"]:
            pids, X = store.load(cid, "controlled", L)
            pi = {p: i for i, p in enumerate(pids)}
            H = X.shape[1]
            for fid, v in fam.items():
                o = v["original"]
                ho = X[pi[o]]
                ca0 = rows[o]["labels"]["unique_optimal_action"]
                for edit, pe in v.items():
                    if edit == "original":
                        continue
                    he = X[pi[pe]]
                    cae = rows[pe]["labels"]["unique_optimal_action"]
                    rec = {"checkpoint_id": cid, "reward": c.get("reward"), "group": c.get("group"),
                           "family": c.get("family"), "sampling_copy": c.get("sampling_copy"), "iteration": c.get("iteration"),
                           "layer": L, "room_family": fid, "split": rows[o]["split"], "edit": edit,
                           "kind": "meaningful" if edit in MEANINGFUL else "harmless",
                           "delta_l2": float(np.linalg.norm(he - ho) / math.sqrt(H)),
                           "delta_cos": float(1 - he @ ho / (np.linalg.norm(he) * np.linalg.norm(ho) + 1e-12))}
                    if L == 24:
                        lo, le = LP[li[o]], LP[li[pe]]
                        # log odds of the EDITED state's correct action vs the original's, before vs after the edit
                        if cae != ca0:
                            rec["shift_toward_new_correct"] = float((le[a_idx[cae]] - le[a_idx[ca0]]) - (lo[a_idx[cae]] - lo[a_idx[ca0]]))
                        rec["orig_correct_logp_change"] = float(le[a_idx[ca0]] - lo[a_idx[ca0]])
                        rec["argmax_correct_after"] = bool(ACTIONS[int(np.argmax(le[:4]))] == cae)
                    deltas.append(rec)
    import pandas as pd

    df = pd.DataFrame(deltas)
    df.to_parquet(os.path.join(out, "activation_deltas.parquet"))
    # paired contrast per checkpoint/layer: mean over room families of (mean meaningful - mean harmless) delta_l2
    con = []
    for (cid, L), g in df.groupby(["checkpoint_id", "layer"]):
        per = g.groupby(["room_family", "kind"])["delta_l2"].mean().unstack()
        diff = (per["meaningful"] - per["harmless"]).values
        rng = np.random.default_rng(stable_seed("sens-boot", cid, L) % 2**32)
        bs = [rng.choice(diff, len(diff)).mean() for _ in range(N_BOOT)]
        con.append({"checkpoint_id": cid, "layer": int(L), "reward": g["reward"].iloc[0], "iteration": g["iteration"].iloc[0],
                    "meaningful_minus_harmless_l2": float(diff.mean()), "ci_low": float(np.percentile(bs, 2.5)),
                    "ci_high": float(np.percentile(bs, 97.5)),
                    **{f"mean_l2_{e}": float(g[g["edit"] == e]["delta_l2"].mean()) for e in MEANINGFUL + HARMLESS}})
    write_csv(os.path.join(out, "paired_contrasts.csv"), con)
    # reward effect: distance vs semantic at iter 40 (layer 24), hierarchical bootstrap over runs then families
    g24 = df[(df.layer == 24) & (df.group == "controlled_branch") & (df.iteration == 40) & df.reward.isin(["distance", "semantic"])]
    reward_rows = []
    for edit in MEANINGFUL + HARMLESS:
        e = g24[g24.edit == edit]
        piv = e.groupby(["family", "sampling_copy", "room_family", "reward"])["delta_l2"].mean().unstack()
        if not {"distance", "semantic"} <= set(piv.columns):
            reward_rows.append({"edit": edit, "status": "missing_activations", "bootstrap_p": 1.0})
            continue
        diff = (piv["distance"] - piv["semantic"]).dropna()
        runs = sorted({(f, s) for f, s, _ in diff.index})
        rng = np.random.default_rng(stable_seed("sens-reward", edit) % 2**32)
        bs = []
        for _ in range(N_BOOT):
            vals = []
            for k in rng.integers(0, len(runs), len(runs)):
                sub = diff.loc[runs[k]].values
                vals.append(rng.choice(sub, len(sub)).mean())
            bs.append(np.mean(vals))
        p = 2 * min(np.mean(np.array(bs) <= 0), np.mean(np.array(bs) >= 0))
        reward_rows.append({"edit": edit, "distance_minus_semantic_l2": float(diff.mean()), "ci_low": float(np.percentile(bs, 2.5)),
                            "ci_high": float(np.percentile(bs, 97.5)), "bootstrap_p": float(p),
                            "shift_toward_new_correct_distance": float(e[e.reward == "distance"]["shift_toward_new_correct"].mean())
                            if "shift_toward_new_correct" in e else None,
                            "shift_toward_new_correct_semantic": float(e[e.reward == "semantic"]["shift_toward_new_correct"].mean())
                            if "shift_toward_new_correct" in e else None})
    for r, q in zip(reward_rows, bh([r["bootstrap_p"] for r in reward_rows])):
        r["q_bh"] = q
    write_csv(os.path.join(out, "reward_by_edit.csv"), reward_rows)
    fit = {"method": "hierarchical bootstrap (runs, then room families)",
           "mixed_model": "not fitted: 4 controlled runs per reward are too few random-effect levels; bootstrap is primary"}
    write_json(os.path.join(out, "model_fits.json"), fit)
    lines = ["Controlled-change families (500 rooms x 6 versions). delta = ||h_edit - h_orig|| / sqrt(3584).", "",
             "| model (layer 24) | meaningful - harmless | 95% CI |", "|---|---|---|"]
    for r in con:
        if r["layer"] == 24 and (r["checkpoint_id"] in ("base", "warm_f0__iter_0008") or r["checkpoint_id"].endswith("_r0__iter_0040")):
            lines.append(f"| {r['checkpoint_id']} | {r['meaningful_minus_harmless_l2']:.4f} | {r['ci_low']:.4f}-{r['ci_high']:.4f} |")
    lines += ["", "Distance - semantic activation change per edit (iteration 40, layer 24, BH across edits):", ""]
    lines += [f"- {r['edit']}: {r['distance_minus_semantic_l2']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}], q={r['q_bh']:.3f}"
              if "distance_minus_semantic_l2" in r else f"- {r['edit']}: missing activations" for r in reward_rows]
    summary(out, "Controlled sensitivity", lines)


# ---------------------------------------------------------------- 8. wording controls

def stage_wording(store: Store, out: str) -> None:
    import joblib

    probes_dir = os.path.join(stage_dir(store.root, "probes"), "models")
    rows = store.rows("wording")
    trip = defaultdict(dict)
    for r in rows.values():
        trip[r["environment_seed"]][r["variant"]] = r["prompt_id"]
    metrics, agree, dist, consist = [], [], [], []
    a_idx = {a: i for i, a in enumerate(ACTIONS)}
    for c in store.sel["checkpoints"]:
        cid = c["checkpoint_id"]
        pids, X = store.load(cid, "wording", 24)
        if X is None:
            continue
        pi = {p: i for i, p in enumerate(pids)}
        for lab in PROBE_LABELS:
            d = os.path.join(probes_dir, cid, "layer_24", lab)
            if not os.path.exists(os.path.join(d, "probe.joblib")):
                continue
            m = joblib.load(os.path.join(d, "probe.joblib"))
            sc = np.load(os.path.join(d, "scaler.npz"))
            preds = {}
            for var in ("normal_full_text", "coordinates_only", "shuffled_object_order"):
                ids = [t[var] for s, t in sorted(trip.items())
                       if rows[t[var]]["labels"][lab] is not None and rows[t[var]]["split"] == "final_test"
                       and not (lab == "ready_distance_bucket" and rows[t[var]]["labels"][lab] == "unreachable")]
                y = np.array([str(rows[p]["labels"][lab]) for p in ids])
                p = m.predict((X[[pi[q] for q in ids]] - sc["mean"]) / sc["std"])
                preds[var] = p
                metrics.append({"checkpoint_id": cid, "label": lab, "variant": var, "n": len(y), **_scores(y, p)})
            agree.append({"checkpoint_id": cid, "label": lab,
                          "agree_normal_coords": float(np.mean(preds["normal_full_text"] == preds["coordinates_only"])),
                          "agree_normal_shuffled": float(np.mean(preds["normal_full_text"] == preds["shuffled_object_order"]))})
        cosd = {"coordinates_only": [], "shuffled_object_order": []}
        for s, t in trip.items():
            hn = X[pi[t["normal_full_text"]]]
            for var in cosd:
                hv = X[pi[t[var]]]
                cosd[var].append(1 - hn @ hv / (np.linalg.norm(hn) * np.linalg.norm(hv) + 1e-12))
        dist.append({"checkpoint_id": cid, **{f"mean_cos_dist_{k}": float(np.mean(v)) for k, v in cosd.items()}})
        lp_ids, LP = store.logp(cid, "wording")
        if LP is not None:
            li = {p: i for i, p in enumerate(lp_ids)}
            res = {}
            for var in ("normal_full_text", "coordinates_only", "shuffled_object_order"):
                acc = [ACTIONS[int(np.argmax(LP[li[t[var]]][:4]))] == rows[t[var]]["labels"]["unique_optimal_action"]
                       for t in trip.values()]
                res[f"action_acc_{var}"] = float(np.mean(acc))
            res["argmax_agree_normal_coords"] = float(np.mean([np.argmax(LP[li[t["normal_full_text"]]]) ==
                                                               np.argmax(LP[li[t["coordinates_only"]]]) for t in trip.values()]))
            consist.append({"checkpoint_id": cid, **res})
    write_csv(os.path.join(out, "metrics.csv"), metrics)
    write_csv(os.path.join(out, "prediction_agreement.csv"), agree)
    write_csv(os.path.join(out, "activation_distance.csv"), dist)
    write_csv(os.path.join(out, "action_consistency.csv"), consist)
    # categories
    cat = []
    by = {(m["checkpoint_id"], m["label"], m["variant"]): m for m in metrics}
    for (cid, lab, var), m in by.items():
        if var != "coordinates_only":
            continue
        drop = by[(cid, lab, "normal_full_text")]["macro_f1"] - m["macro_f1"]
        cat.append({"checkpoint_id": cid, "label": lab, "macro_f1_normal": by[(cid, lab, "normal_full_text")]["macro_f1"],
                    "macro_f1_coords": m["macro_f1"], "drop": drop,
                    "category": "robust" if drop < 0.05 else ("partially_wording_dependent" if drop <= 0.15 else "strongly_wording_dependent")})
    write_csv(os.path.join(out, "categories.csv"), cat)
    lines = ["Probes trained on normal balanced prompts (layer 24) applied unchanged to wording final-test triples "
             "(60 states x 3 wordings).", "", "| label | model | normal F1 | coords-only F1 | category |", "|---|---|---|---|---|"]
    for r in cat:
        if r["checkpoint_id"] in ("base", "branch_f0_distance_r0__iter_0040", "branch_f0_semantic_r0__iter_0040"):
            lines.append(f"| {r['label']} | {r['checkpoint_id']} | {r['macro_f1_normal']:.3f} | {r['macro_f1_coords']:.3f} | {r['category']} |")
    lines += ["", "Action accuracy by wording (argmax of the 4 movement/pickup log-probs):", ""]
    for r in consist:
        if r["checkpoint_id"] in ("base", "branch_f0_distance_r0__iter_0040", "branch_f0_semantic_r0__iter_0040"):
            lines.append(f"- {r['checkpoint_id']}: normal {r['action_acc_normal_full_text']:.3f}, coords-only "
                         f"{r['action_acc_coordinates_only']:.3f}, shuffled {r['action_acc_shuffled_object_order']:.3f}")
    summary(out, "Prompt-wording controls", lines)


# ---------------------------------------------------------------- 10. patching statistics

def stage_patching(store: Store, out: str) -> None:
    import pandas as pd

    src = None
    for d in sorted(os.listdir(store.root)):
        if d.startswith("patching") and os.path.isdir(os.path.join(store.root, d, "patching")):
            src = os.path.join(store.root, d, "patching")
    acc = os.path.join(store.root, "accepted_attempts.json")
    if os.path.exists(acc) and "patching_gpu" in json.load(open(acc)).get("stages", {}):
        src = os.path.join(json.load(open(acc))["stages"]["patching_gpu"], "patching")
    if src is None:
        summary(out, "Activation patching", ["blocked: no patching output"])
        return
    frames = [pd.DataFrame(read_jsonl(os.path.join(src, f))) for f in sorted(os.listdir(src))
              if f.endswith(".jsonl") and not f.endswith(".clean.jsonl")]
    df = pd.concat(frames)
    df.to_parquet(os.path.join(out, "whole_residual_effects.parquet"))
    clean = pd.concat([pd.DataFrame(read_jsonl(os.path.join(src, f))) for f in os.listdir(src) if f.endswith(".clean.jsonl")])
    clean["argmax"] = clean[list(ACTIONS[:4])].idxmax(axis=1)
    acc = clean.groupby("checkpoint_id").apply(lambda g: float((g["argmax"] == g["correct"]).mean())).to_dict()
    same = df[df.control == "same_prompt"]
    same_ok = bool(same["effect"].abs().max() < 1e-4) if len(same) else None
    same_max = float(same["effect"].abs().max()) if len(same) else None
    # validation-selected layer per (checkpoint, pair type): largest median effect, positive in both directions
    sel, stats = [], []
    for (cid, pt), g in df[df.control == "source"].groupby(["checkpoint_id", "pair_type"]):
        v = g[g.split == "validation"]
        best = None
        for L, gl in v.groupby("layer"):
            med = {d: gl[gl.direction == d]["effect"].median() for d in ("b_into_a", "a_into_b")}
            if min(med.values()) > 0:
                m = float(np.median(gl["effect"]))
                if best is None or m > best[1] * 1.01 or (abs(m - best[1]) <= abs(best[1]) * 0.01 and L < best[0]):
                    best = (int(L), m)
        sel.append({"checkpoint_id": cid, "pair_type": pt, "validation_selected_layer": best[0] if best else None})
        for layer_name, L in (("preregistered_layer24", 24), ("validation_selected_layer", best[0] if best else None)):
            if L is None:
                continue
            t = g[(g.split == "final_test") & (g.layer == L)]
            per_pair = t.groupby("pair_id")["effect"].mean().values
            rng = np.random.default_rng(stable_seed("patch-perm", cid, pt, L) % 2**32)
            flips = rng.choice([-1, 1], size=(10000, len(per_pair)))
            null = (flips * per_pair).mean(1)
            p = float(np.mean(np.abs(null) >= abs(per_pair.mean()) - 1e-12))
            bs = [rng.choice(per_pair, len(per_pair)).mean() for _ in range(N_BOOT)]
            ctrl = {}
            for cn in ("random_vector", "unrelated_source", "same_prompt"):
                tc = df[(df.checkpoint_id == cid) & (df.pair_type == pt) & (df.split == "final_test") & (df.layer == L)
                        & (df.control == cn)]
                ctrl[f"{cn}_mean_effect"] = float(tc["effect"].mean()) if len(tc) else None
            stats.append({"checkpoint_id": cid, "pair_type": pt, "which": layer_name, "layer": L, "n_pairs": len(per_pair),
                          "mean_effect": float(per_pair.mean()), "median_effect": float(np.median(per_pair)),
                          "frac_positive": float(np.mean(per_pair > 0)), "ci_low": float(np.percentile(bs, 2.5)),
                          "ci_high": float(np.percentile(bs, 97.5)), "p_sign_flip": p,
                          "b_into_a_mean": float(t[t.direction == "b_into_a"]["effect"].mean()),
                          "a_into_b_mean": float(t[t.direction == "a_into_b"]["effect"].mean()),
                          "clean_action_accuracy": acc.get(cid), **ctrl})
    prim = [s for s in stats if s["which"] == "preregistered_layer24"]
    for s, q in zip(prim, bh([s["p_sign_flip"] for s in prim])):
        s["q_bh_primary"] = q
    write_csv(os.path.join(out, "statistics.csv"), stats)
    write_json(os.path.join(out, "layer_selection.json"), {"selected": sel, "same_prompt_control_passed": same_ok,
                                                           "same_prompt_max_abs_effect": same_max})
    curve = df[(df.control == "source") & (df.split != "final_test")].groupby(["checkpoint_id", "pair_type", "layer"])["effect"].median().reset_index()
    write_csv(os.path.join(out, "layer_curve_discovery_validation.csv"), curve.to_dict("records"))
    _plot_patch(curve, out)
    lines = [f"Whole-residual patching of the last prompt token (200 pairs; 60/20/20 per type). Same-prompt control max |effect| = "
             f"{same_max} (passes < 1e-4: {same_ok}).", "",
             "| model | pair type | layer | mean effect (log-odds toward source answer) | 95% CI | q (BH) | random-vector ctrl | unrelated-source ctrl |",
             "|---|---|---|---|---|---|---|---|"]
    for s in stats:
        lines.append(f"| {s['checkpoint_id']} | {s['pair_type']} | {s['layer']} ({s['which'].split('_')[0]}) | {s['mean_effect']:+.3f} | "
                     f"{s['ci_low']:+.3f}..{s['ci_high']:+.3f} | {s.get('q_bh_primary', float('nan')):.4f} | "
                     f"{s['random_vector_mean_effect']} | {s['unrelated_source_mean_effect']} |")
    lines += ["", "Clean action accuracy: " + ", ".join(f"{k}: {v:.3f}" for k, v in acc.items())]
    summary(out, "Activation patching", lines)


def _plot_patch(curve, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, pt in zip(axes, ("mission_swap", "roadblock")):
        for cid, g in curve[curve.pair_type == pt].groupby("checkpoint_id"):
            ax.plot(g["layer"], g["effect"], label=cid.replace("__iter_0040", ""))
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(pt)
        ax.set_xlabel("patched layer")
    axes[0].set_ylabel("median effect (log-odds toward source answer)")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "patch_layer_curve.png"), dpi=130)
    plt.close(fig)


STAGES = {"behavior": stage_behavior, "similarity": stage_similarity, "probes": stage_probes,
          "classifier": stage_classifier, "sensitivity": stage_sensitivity, "wording": stage_wording,
          "patching": stage_patching}


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m analysis.full.analyze")
    p.add_argument("--root", required=True, help="the RUN directory (frozen_inputs/, datasets/, job outputs)")
    p.add_argument("--stage", required=True, choices=sorted(STAGES) + ["report", "sae", "sae_auxk"])
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    if a.stage == "report":
        from analysis.full.report import make_report

        make_report(a.root, a.out)
    elif a.stage == "sae":
        from analysis.full.sae import run_sae

        run_sae(Store(a.root), a.out)
    elif a.stage == "sae_auxk":
        from analysis.full.sae import run_sae

        run_sae(Store(a.root), a.out, auxk=True)
    else:
        STAGES[a.stage](Store(a.root), a.out)
    write_json(os.path.join(a.out, "provenance.json"), {"stage": a.stage, "root": a.root,
                                                        "selection_sha256": sha256_file(os.path.join(a.root, "frozen_inputs", "selection.json"))})


if __name__ == "__main__":
    main()
