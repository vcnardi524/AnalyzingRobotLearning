"""Representation analysis for the PARTIAL-VIEW runs (pickupdist_7b_partial = distance, _partial_semantic = semantic).

Design: 3 distance + 3 semantic runs (seeds 0-2), each trained independently from the base model, on the partial
text view with a 4-step history. Probe prompts are step-0 prompts (empty history) built with ARL_PROMPT_FORMAT=
partial_text. Reuses the runbook machinery (analysis/full) where the design allows:

  plan        frozen selection: base + every run at iteration 8 and at the FINAL common iteration (largest
              checkpoint-schedule iteration that all 6 runs saved), chosen by rule before results are read
  behavior    250 held-out rooms, greedy, partial prompt
  similarity  CKA / RSA: cross-reward vs same-reward pairs (layer 13/19/24/28), bootstrap at layer 24
  classifier  leave-one-seed-out reward classifier (update features h - h_base), exact run-level permutation
  probes      concept probes per model at layer 24 (+ target_visible), reward contrast across seeds
  sensitivity controlled edits split into VISIBLE (prompt changes) and INVISIBLE (prompt identical) edits
  patching    whole-residual patching statistics on 2 distance + 2 semantic models
Not run here: wording (the partial view has no coordinate form) and the SAE (data too small, see the full-view run).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from itertools import combinations

import numpy as np

from analysis.full.analyze import (C_GRID, N_BOOT, PROBE_LABELS, Store, _final_probe, _fit_probe, _loro, _scores, bh,
                                   boot_cka, boot_rsa, cka, family_index, rsa, summary, wilson, write_csv)
from analysis.full.ids import read_jsonl, sha256_file, stable_seed, write_json

ACTIONS = ("TURN_LEFT", "TURN_RIGHT", "MOVE_FORWARD", "PICKUP", "DROP")
ROOTS = {"distance": "results/pickupdist_7b_partial", "semantic": "results/pickupdist_7b_partial_semantic"}
EXTRA_ROOTS = ("results/pickupdist_7b_partial_seeds",)  # seeds 3-4 of both rewards
# seeds in the analysis: 0-2 for the first (3 vs 3) run directory; set ARL_PARTIAL_SEEDS=0-4 for 5 vs 5
_S = os.environ.get("ARL_PARTIAL_SEEDS", "0-2")
SEEDS = tuple(range(int(_S.split("-")[0]), int(_S.split("-")[1]) + 1))


def run_dir(reward, s):
    for root in (ROOTS[reward],) + EXTRA_ROOTS:
        d = os.path.join(root, run_name(reward, s))
        if os.path.isdir(os.path.join(d, "checkpoints")):
            return d
    return os.path.join(ROOTS[reward], run_name(reward, s))
BROAD = [13, 19, 24, 28]
ENV = {"obs_format": "text", "history_format": "pairs", "history_len": 4}


def run_name(reward, s):
    return f"partial_{reward}_s{s}"


# ---------------------------------------------------------------- plan

def build_plan(out: str) -> dict:
    d = os.path.join(out, "frozen_inputs")
    if os.path.exists(os.path.join(d, "selection.json")):
        raise SystemExit("frozen selection exists; never overwritten")
    kept = {}
    for rw, root in ROOTS.items():
        for s in SEEDS:
            cd = os.path.join(run_dir(rw, s), "checkpoints")
            kept[(rw, s)] = {int(n[5:]) for n in os.listdir(cd) if n.startswith("iter_")} if os.path.isdir(cd) else set()
    missing = [f"{rw}_s{s}" for (rw, s), v in kept.items() if not v]
    if missing:
        raise SystemExit(f"runs without checkpoints: {missing}")
    common = set.intersection(*kept.values())
    final = max(common)
    iters = sorted({8, final} & common)

    def ck(rw, s, it):
        cdir = os.path.abspath(os.path.join(run_dir(rw, s), "checkpoints", f"iter_{it:04d}"))
        return {"checkpoint_id": f"{run_name(rw, s)}__iter_{it:04d}", "checkpoint_directory": cdir,
                "adapter_model_sha256": sha256_file(os.path.join(cdir, "adapter_model.safetensors")),
                "group": "partial_independent", "reward": rw, "seed": s, "iteration": it,
                "family": None, "sampling_copy": None, "run_name": run_name(rw, s)}

    base = {"checkpoint_id": "base", "checkpoint_directory": None, "adapter_model_sha256": None, "group": "base",
            "reward": None, "seed": None, "iteration": 0, "family": None, "sampling_copy": None}
    cks = [base] + [ck(rw, s, it) for rw in ROOTS for s in SEEDS for it in iters]
    ids = [c["checkpoint_id"] for c in cks]
    plan = {"schema_version": 1, "design": "partial_independent", "seeds": list(SEEDS), "prompt_format": "partial_text", "env": ENV,
            "final_iteration": final, "iterations": iters, "selection_rule": "final = largest checkpoint iteration "
            "saved by all 6 runs; 8 = early reference", "broad_layers": BROAD, "primary_layer": 24,
            "checkpoints": cks,
            "datasets": {"balanced": {"checkpoints": ids, "layers": BROAD, "score_actions": True},
                         "controlled": {"checkpoints": ids, "layers": BROAD, "score_actions": True}},
            "audit_dataset": "balanced",
            "behavior_checkpoints": cks,
            "patching_checkpoints": [ck(rw, s, final) for rw in ROOTS for s in (0, 1)]}
    os.makedirs(d, exist_ok=True)
    write_json(os.path.join(d, "selection.json"), plan)
    write_json(os.path.join(d, "file_hashes.json"),
               {"selection.json": sha256_file(os.path.join(d, "selection.json")),
                **{f"datasets/{n}/states.jsonl": sha256_file(os.path.join(out, "datasets", n, "states.jsonl"))
                   for n in ("balanced", "controlled", "patching", "behavior")}})
    print(f"frozen: final iteration {final}, iterations {iters}, {len(cks)} models")
    return plan


# ---------------------------------------------------------------- helpers

def _final_ids(sel, reward):
    return [f"{run_name(reward, s)}__iter_{sel['final_iteration']:04d}" for s in SEEDS]


def stage_behavior(store, out):
    beh = os.path.join(store.root, "behavior_eval", "behavior")
    rows = []
    for c in store.sel["behavior_checkpoints"]:
        p = os.path.join(beh, f"{c['checkpoint_id']}.summary.jsonl")
        if not os.path.exists(p):
            continue
        eps = read_jsonl(p)
        k, n = sum(e["success"] for e in eps), len(eps)
        lo, hi = wilson(k, n)
        rows.append({"checkpoint_id": c["checkpoint_id"], "reward": c["reward"], "seed": c["seed"],
                     "iteration": c["iteration"], "success_rate": k / n, "ci_low": lo, "ci_high": hi,
                     "parse_fail_per_step": sum(e["parse_failures"] for e in eps) / max(1, sum(e["steps"] for e in eps))})
    write_csv(os.path.join(out, "checkpoint_table.csv"), rows)
    lines = ["250 held-out rooms (seeds 1000-1249), greedy, partial prompt with 4-step history.", "",
             "| model | success | 95% CI | parse fail/step |", "|---|---|---|---|"]
    lines += [f"| {r['checkpoint_id']} | {r['success_rate']:.3f} | {r['ci_low']:.3f}-{r['ci_high']:.3f} | "
              f"{r['parse_fail_per_step']:.4f} |" for r in rows]
    fin = store.sel["final_iteration"]
    for rw in ROOTS:
        v = [r["success_rate"] for r in rows if r["reward"] == rw and r["iteration"] == fin]
        if v:
            lines.append(f"\n- {rw} @ {fin}: mean success {np.mean(v):.3f} (seeds: {', '.join(f'{x:.2f}' for x in v)})")
    summary(out, "Behavior (partial view)", lines)


def stage_similarity(store, out):
    sel, rows = store.sel, store.rows("balanced")
    D, S = _final_ids(sel, "distance"), _final_ids(sel, "semantic")
    pairs = [("same_reward", a, b) for g in (D, S) for a, b in combinations(g, 2)]
    pairs += [("cross_reward", a, b) for a in D for b in S]
    pairs += [("base_vs_trained", "base", c) for c in D + S]
    res, cache = [], {}

    def get(c, L):
        if (c, L) not in cache:
            cache[(c, L)] = store.load(c, "balanced", L, "final_test")
        return cache[(c, L)]
    for kind, a, b in pairs:
        for L in sel["broad_layers"]:
            pa, A = get(a, L)
            pb, B = get(b, L)
            if A is None or B is None:
                res.append({"kind": kind, "a": a, "b": b, "layer": L, "status": "missing"})
                continue
            assert pa == pb
            sp, pe = rsa(A, B)
            res.append({"kind": kind, "a": a, "b": b, "layer": L, "cka": cka(A, B), "rsa_spearman": sp, "rsa_pearson": pe})
    write_csv(os.path.join(out, "pairwise.csv"), res)
    summ, boots = [], []
    for L in sel["broad_layers"]:
        cr = [r["cka"] for r in res if r["layer"] == L and r["kind"] == "cross_reward" and "cka" in r]
        sr = [r["cka"] for r in res if r["layer"] == L and r["kind"] == "same_reward" and "cka" in r]
        bt = [r["cka"] for r in res if r["layer"] == L and r["kind"] == "base_vs_trained" and "cka" in r]
        if cr and sr:
            summ.append({"layer": L, "cross_reward_cka": float(np.mean(cr)), "same_reward_cka": float(np.mean(sr)),
                         "excess_cross_reward_dissimilarity": float((1 - np.mean(cr)) - (1 - np.mean(sr))),
                         "base_vs_trained_cka": float(np.mean(bt)) if bt else None})
    # bootstrap of the layer-24 cross-minus-same difference over room families (all pairs re-evaluated per draw)
    pids, _ = get(D[0], 24)
    fams = family_index(pids, rows)
    mats = {c: get(c, 24)[1] for c in D + S}
    rng = np.random.default_rng(stable_seed("partial-cka-boot") % 2**32)
    diffs = []
    for _ in range(500):
        idx = np.concatenate([fams[i] for i in rng.integers(0, len(fams), len(fams))])
        cr = np.mean([cka(mats[a][idx], mats[b][idx]) for a in D for b in S])
        sr = np.mean([cka(mats[a][idx], mats[b][idx]) for g in (D, S) for a, b in combinations(g, 2)])
        diffs.append((1 - cr) - (1 - sr))
    boot = {"layer": 24, "excess_median": float(np.median(diffs)), "ci_low": float(np.percentile(diffs, 2.5)),
            "ci_high": float(np.percentile(diffs, 97.5)), "n_boot": 500}
    write_json(os.path.join(out, "bootstrap_excess_layer24.json"), boot)
    write_csv(os.path.join(out, "cross_vs_same.csv"), summ)
    _, A = get("base", 24)
    ctrl = {"self_cka": cka(A, A), "self_rsa": rsa(A, A)[0]}
    write_json(os.path.join(out, "control_checks.json"), ctrl)
    lines = [f"Balanced final-test rows (480), final iteration {sel['final_iteration']}, {len(SEEDS)} distance + {len(SEEDS)} semantic runs.", "",
             "| layer | cross-reward CKA | same-reward CKA | excess dissimilarity | base vs trained CKA |", "|---|---|---|---|---|"]
    lines += [f"| {s['layer']} | {s['cross_reward_cka']:.4f} | {s['same_reward_cka']:.4f} | "
              f"{s['excess_cross_reward_dissimilarity']:+.4f} | {s['base_vs_trained_cka']:.4f} |" for s in summ]
    lines += ["", f"- layer-24 excess, family bootstrap: {boot['excess_median']:+.4f} [{boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}]",
              f"- self-CKA control: {ctrl['self_cka']:.6f}"]
    summary(out, "Global similarity (partial view)", lines)
    write_json(os.path.join(out, "result.json"), {**boot, "summary": summ})


def stage_classifier(store, out):
    sel, L = store.sel, 24
    base = {sp: store.load("base", "balanced", L, sp)[1] for sp in ("train", "validation", "final_test")}
    feats, raw, labels, by_seed = {}, {}, {}, defaultdict(list)
    for rw in ROOTS:
        for s in SEEDS:
            c = f"{run_name(rw, s)}__iter_{sel['final_iteration']:04d}"
            parts = [store.load(c, "balanced", L, sp)[1] for sp in ("train", "validation", "final_test")]
            raw[c] = tuple(parts)
            feats[c] = tuple(p - base[sp] for p, sp in zip(parts, ("train", "validation", "final_test")))
            labels[c] = rw
            by_seed[s].append(c)
    folds = _loro(feats, labels, by_seed)
    score = float(np.mean([f["balanced_accuracy"] for f in folds]))
    runs = sorted(labels)
    C_fixed = float(np.median([f["C"] for f in folds]))
    true_fixed = float(np.mean([f["balanced_accuracy"] for f in _loro(feats, labels, by_seed, C=C_fixed)]))
    null = []
    for dist in combinations(runs, len(runs) // 2):  # every way to label half the runs "distance"
        lab = {r: ("distance" if r in dist else "semantic") for r in runs}
        null.append(float(np.mean([f["balanced_accuracy"] for f in _loro(feats, lab, by_seed, C=C_fixed)])))
    p = float(np.mean([n >= true_fixed - 1e-12 for n in null]))
    # stage control: iteration 8 vs final, leave-one-seed-out (raw activations)
    st_feats, st_lab, st_by = {}, {}, defaultdict(list)
    for rw in ROOTS:
        for s in SEEDS:
            for it, lab in ((8, "early"), (sel["final_iteration"], "final")):
                c = f"{run_name(rw, s)}__iter_{it:04d}"
                parts = [store.load(c, "balanced", L, sp)[1] for sp in ("train", "validation", "final_test")]
                if all(x is not None for x in parts):
                    st_feats[c], st_lab[c] = tuple(parts), lab
                    st_by[s].append(c)
    stage_folds = _loro(st_feats, st_lab, st_by) if 8 in sel["iterations"] and sel["final_iteration"] != 8 else []
    raw_folds = _loro(raw, labels, by_seed)
    write_csv(os.path.join(out, "folds.csv"), [{**f, "features": "update"} for f in folds] +
              [{**f, "features": "raw"} for f in raw_folds] + [{**f, "features": "stage_control"} for f in stage_folds])
    res = {"run_balanced_accuracy": score, "p_value_exact": p, "n_permutations": len(null), "min_possible_p": 1 / len(null),
           "raw_accuracy": float(np.mean([f["balanced_accuracy"] for f in raw_folds])),
           "stage_control_accuracy": float(np.mean([f["balanced_accuracy"] for f in stage_folds])) if stage_folds else None,
           "supported": p < 0.05 and sum(f["balanced_accuracy"] > 0.5 for f in folds) >= 3}
    write_json(os.path.join(out, "result.json"), res)
    summary(out, "Held-out-run reward classifier (partial view)", [
        f"{len(SEEDS)} distance + {len(SEEDS)} semantic runs at iteration {sel['final_iteration']}, layer 24, features h - h_base, leave-one-seed-out.", "",
        f"- run-balanced accuracy: **{score:.3f}** (chance 0.5); folds " + ", ".join(f"{f['balanced_accuracy']:.2f}" for f in folds),
        f"- exact run-level permutation ({len(null)} assignments): p = {p:.3f} (smallest possible p = {1 / len(null):.3f})",
        f"- raw activations: {res['raw_accuracy']:.3f}; stage control (iteration 8 vs final): {res['stage_control_accuracy']}",
        "", f"Note: with {len(SEEDS)} runs per reward the permutation test cannot go below p = {1 / len(null):.3f}."])


def stage_probes(store, out):
    import joblib

    from analysis.full.analyze import _probe_init, _xy
    from multiprocessing import Pool

    labels = PROBE_LABELS + ["target_visible"]
    jobs = [(store.root, c["checkpoint_id"], 24, lab) for c in store.sel["checkpoints"] for lab in labels]
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    with Pool(16, initializer=_probe_init) as p:
        res = p.map(_probe_one, jobs, chunksize=1)
    write_csv(os.path.join(out, "metrics.csv"), res)
    met = {(r["checkpoint"], r["label"]): r for r in res if "macro_f1" in r}
    fin = store.sel["final_iteration"]
    contrast = []
    for lab in labels:
        d = [met[(f"{run_name('distance', s)}__iter_{fin:04d}", lab)]["macro_f1"] for s in SEEDS]
        se = [met[(f"{run_name('semantic', s)}__iter_{fin:04d}", lab)]["macro_f1"] for s in SEEDS]
        diffs = [a - b for a, b in zip(d, se)]
        contrast.append({"label": lab, "distance_mean": float(np.mean(d)), "semantic_mean": float(np.mean(se)),
                         "per_seed_diff": diffs, "same_sign_all_seeds": len({np.sign(x) for x in diffs}) == 1,
                         "base": met[("base", lab)]["macro_f1"]})
    write_csv(os.path.join(out, "reward_contrast.csv"), contrast)
    lines = [f"Logistic probes at layer 24 (train 1440 / val 480 / test 480), iteration {fin}.", "",
             f"| label | base | distance ({len(SEEDS)} seeds) | semantic ({len(SEEDS)} seeds) | per-seed distance - semantic | consistent sign |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {c['label']} | {c['base']:.3f} | {c['distance_mean']:.3f} | {c['semantic_mean']:.3f} | "
              + ", ".join(f"{x:+.3f}" for x in c["per_seed_diff"]) + f" | {'yes' if c['same_sign_all_seeds'] else 'no'} |"
              for c in contrast]
    summary(out, "Concept probes (partial view)", lines)


def _probe_one(args):
    root, ckpt, L, label = args
    from analysis.full.analyze import _xy

    store = Store(root)
    Xtr, ytr, _ = _xy(store, ckpt, L, label, "train")
    if Xtr is None:
        return {"checkpoint": ckpt, "label": label, "status": "missing"}
    Xva, yva, _ = _xy(store, ckpt, L, label, "validation")
    Xte, yte, _ = _xy(store, ckpt, L, label, "final_test")
    C, _ = _fit_probe(Xtr, ytr, Xva, yva)
    m, mu, sd = _final_probe(np.vstack([Xtr, Xva]), np.concatenate([ytr, yva]), C)
    return {"checkpoint": ckpt, "layer": L, "label": label, "C": C, **_scores(yte, m.predict((Xte - mu) / sd))}


def stage_sensitivity(store, out):
    rows = store.rows("controlled")
    fam = defaultdict(dict)
    for r in rows.values():
        fam[r["family_id"]][r["variant"]] = r["prompt_id"]
    out_rows = []
    for c in store.sel["checkpoints"]:
        pids, X = store.load(c["checkpoint_id"], "controlled", 24)
        if X is None:
            continue
        pi = {p: i for i, p in enumerate(pids)}
        for fid, v in fam.items():
            o = v["original"]
            for edit, pe in v.items():
                if edit == "original":
                    continue
                visible = rows[pe]["prompt_text_sha256"] != rows[o]["prompt_text_sha256"]
                d = float(np.linalg.norm(X[pi[pe]] - X[pi[o]]) / math.sqrt(X.shape[1]))
                out_rows.append({"checkpoint_id": c["checkpoint_id"], "reward": c["reward"], "seed": c["seed"],
                                 "iteration": c["iteration"], "room_family": fid, "edit": edit, "visible": visible,
                                 "kind": "meaningful" if edit in ("mission_swap", "target_move", "guaranteed_roadblock") else "harmless",
                                 "delta_l2": d})
    import pandas as pd

    df = pd.DataFrame(out_rows)
    df.to_parquet(os.path.join(out, "activation_deltas.parquet"))
    tab = df.groupby(["checkpoint_id", "edit", "visible"])["delta_l2"].mean().reset_index()
    write_csv(os.path.join(out, "mean_delta_by_edit.csv"), tab.to_dict("records"))
    fin = store.sel["final_iteration"]
    lines = ["Activation change ||h_edit - h_orig|| / sqrt(3584), layer 24. Invisible edits leave the prompt identical, "
             "so their change is exactly 0 by construction (a check, not a finding).", "",
             f"| edit (visible only) | base | distance ({len(SEEDS)} seeds) | semantic ({len(SEEDS)} seeds) | distance - semantic, per seed |",
             "|---|---|---|---|---|"]
    vis = df[df.visible]
    for edit in ("mission_swap", "target_move", "guaranteed_roadblock", "harmless_distractor_move", "distractor_recolor"):
        e = vis[vis.edit == edit]
        b = e[e.checkpoint_id == "base"]["delta_l2"].mean()
        dd = [e[e.checkpoint_id == f"{run_name('distance', s)}__iter_{fin:04d}"]["delta_l2"].mean() for s in SEEDS]
        ss = [e[e.checkpoint_id == f"{run_name('semantic', s)}__iter_{fin:04d}"]["delta_l2"].mean() for s in SEEDS]
        lines.append(f"| {edit} | {b:.3f} | {np.mean(dd):.3f} | {np.mean(ss):.3f} | "
                     + ", ".join(f"{a - c:+.3f}" for a, c in zip(dd, ss)) + " |")
    inv = df[~df.visible]["delta_l2"].abs().max() if (~df.visible).any() else None
    lines += ["", f"- invisible edits: max |change| = {inv} (expected 0)"]
    summary(out, "Controlled edits (partial view)", lines)


def stage_report(root, out):
    parts = []
    for s in ("behavior", "similarity", "cknna", "classifier", "probes", "sensitivity", "patching"):
        p = os.path.join(root, f"analysis_{s}", "summary.md")
        parts.append(open(p).read() if os.path.exists(p) else f"# {s}\n\n_not run_\n")
    sim = json.load(open(os.path.join(root, "analysis_similarity", "result.json"))) if os.path.exists(
        os.path.join(root, "analysis_similarity", "result.json")) else None
    cls = json.load(open(os.path.join(root, "analysis_classifier", "result.json"))) if os.path.exists(
        os.path.join(root, "analysis_classifier", "result.json")) else None
    head = ["# Partial-view representation analysis", "",
            f"{len(SEEDS)} distance + {len(SEEDS)} semantic GRPO runs on the partial text view (4-step history), probed at the decision token.", ""]
    if sim and cls:
        reward_mark = (sim["ci_low"] > 0) and cls["supported"]
        head += [f"**Answer: {'the reward leaves a detectable mark' if reward_mark else 'no reliable reward-specific mark'}** "
                 f"(CKA excess {sim['excess_median']:+.4f} [{sim['ci_low']:+.4f}, {sim['ci_high']:+.4f}]; "
                 f"held-out-run classifier {cls['run_balanced_accuracy']:.2f}, p = {cls['p_value_exact']:.2f}).", ""]
    with open(os.path.join(out, "REPORT.md"), "w") as f:
        f.write("\n".join(head) + "\n\n" + "\n\n".join(parts))


STAGES = {"behavior": stage_behavior, "similarity": stage_similarity, "classifier": stage_classifier,
          "probes": stage_probes, "sensitivity": stage_sensitivity}


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m analysis.full.partial")
    p.add_argument("--root", required=True)
    p.add_argument("--stage", required=True, choices=sorted(STAGES) + ["plan", "patching", "report", "cknna"])
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    global SEEDS
    sel_path = os.path.join(a.root, "frozen_inputs", "selection.json")
    if a.stage != "plan" and os.path.exists(sel_path):
        SEEDS = tuple(json.load(open(sel_path)).get("seeds", SEEDS))  # the frozen plan decides the seeds
    if a.stage == "plan":
        build_plan(a.root)
    elif a.stage == "cknna":
        from analysis.full.cknna import run as run_cknna

        run_cknna(a.root, "partial", a.out)
    elif a.stage == "report":
        stage_report(a.root, a.out)
    elif a.stage == "patching":
        from analysis.full.analyze import stage_patching

        stage_patching(Store(a.root), a.out)
    else:
        STAGES[a.stage](Store(a.root), a.out)


if __name__ == "__main__":
    main()
