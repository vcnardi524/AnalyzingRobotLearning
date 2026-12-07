"""Frozen checkpoint / extraction selection (runbook Parts Eight and Nine), written BEFORE any model is run.

This is the "manageable" matrix: the runbook's full 64-checkpoint x every-dataset extraction is cut to the
checkpoints the primary endpoints need. Behavior still covers every controlled checkpoint so that
performance matching has the whole time course.
"""

from __future__ import annotations

import os
import time

from analysis.full.ids import read_jsonl, sha256_file, write_json

BROAD = [13, 19, 24, 28]
ALL = list(range(29))
MAIN = [f"{rw}{sfx}" for rw in ("distance", "semantic") for sfx in ("", "_seed1", "_seed2", "_seed3", "_seed4")]
BRANCHES = [f"branch_f{f}_{rw}_r{s}" for f in (0, 1) for rw in ("distance", "semantic", "sparse") for s in (0, 1)]


def build_plan(out: str) -> dict:
    inv = {r["checkpoint_id"]: r for r in read_jsonl(os.path.join(out, "manifests", "checkpoints.jsonl"))}
    base = {"checkpoint_id": "base", "checkpoint_directory": None, "adapter_model_sha256": None, "group": "base",
            "reward": None, "family": None, "sampling_copy": None, "iteration": 0}

    def ck(cid):
        r = inv[cid]
        return {k: r[k] for k in ("checkpoint_id", "checkpoint_directory", "adapter_model_sha256", "group", "reward",
                                  "family", "sampling_copy", "iteration", "run_name")}

    warm8 = [f"warm_f{f}__iter_0008" for f in (0, 1)]
    br = [f"{b}__iter_{i:04d}" for b in BRANCHES for i in (24, 40)]
    main32 = [f"{m}__iter_0032" for m in MAIN]
    extract_ids = ["base"] + warm8 + br + main32
    checkpoints = [base] + [ck(c) for c in extract_ids[1:]]
    representative = warm8 + [f"branch_f{f}_{rw}_r0__iter_0040" for f in (0, 1) for rw in ("distance", "semantic", "sparse")]
    sae_ids = ["base"] + warm8 + [f"{b}__iter_0040" for b in BRANCHES]
    behavior_ids = (["base"] + [f"warm_f{f}__iter_{i:04d}" for f in (0, 1) for i in (4, 8)]
                    + [f"{b}__iter_{i:04d}" for b in BRANCHES for i in (12, 16, 24, 32, 40)] + main32)
    patch_ids = [f"branch_f{f}_{rw}_r0__iter_0040" for f in (0, 1) for rw in ("distance", "semantic")]
    plan = {
        "schema_version": 1,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_commit": "9736269999c719b54892cc046757e35531ba3fc3",
        "primary_layer": 24, "broad_layers": BROAD, "all_layers": ALL,
        "checkpoints": checkpoints,
        "datasets": {
            "balanced": {"checkpoints": extract_ids, "layers": BROAD, "layers_all": ALL,
                         "all_layer_checkpoints": representative, "score_actions": True},
            "controlled": {"checkpoints": extract_ids, "layers": BROAD, "score_actions": True},
            "wording": {"checkpoints": extract_ids, "layers": BROAD, "score_actions": True},
            "fixed_sae": {"checkpoints": sae_ids, "layers": [24], "score_actions": False},
        },
        "audit_dataset": "balanced",
        "behavior_checkpoints": [base] + [ck(c) for c in behavior_ids[1:]],
        "patching_checkpoints": [ck(c) for c in patch_ids],
        "sae_discovery_checkpoints": ["warm_f0__iter_0008"] + [f"branch_f0_{rw}_r{s}__iter_0040"
                                                              for rw in ("distance", "semantic", "sparse") for s in (0, 1)],
        "sae_replication_checkpoints": ["warm_f1__iter_0008"] + [f"branch_f1_{rw}_r{s}__iter_0040"
                                                                for rw in ("distance", "semantic", "sparse") for s in (0, 1)],
        "endpoints": {
            "primary": ["cka_distance_vs_semantic_layer24_iter40_vs_same_reward_baseline",
                        "cka_distance_vs_semantic_layer24_performance_matched_05",
                        "fixed_probe_cross_family_transfer_layer24",
                        "heldout_run_reward_classifier_layer24_iter32",
                        "fixed_sae_reward_feature_replication_f0_to_f1",
                        "patching_log_odds_final_test_layer24"],
            "secondary": ["rsa", "update_subspace", "probes_all_concepts_broad_layers", "controlled_sensitivity",
                          "wording_robustness", "performance_matched_03_10"],
            "exploratory": ["validation_selected_patch_layer", "sae_concept_features", "all_layer_scans"],
        },
        "deviations": {
            "reduced_extraction_matrix": "Activations for base, warm-ups @8, branches @24/@40 and the 10 independent "
                                         "runs @32 (37 models) instead of all 64 controlled checkpoints; behavior covers "
                                         "all 64 + base + main.",
            "sae_checkpoints": "SAE bank encoded for base, warm-ups @8 and branches @40 (f0 discovery, f1 replication).",
            "reproduction_extraction": "The reproduction dataset is compared at the state level (semantic_exact); its "
                                       "hidden states already exist in results/probing/initial and are not re-extracted.",
        },
    }
    d = os.path.join(out, "frozen_inputs")
    os.makedirs(d, exist_ok=True)
    if os.path.exists(os.path.join(d, "selection.json")):
        raise SystemExit("frozen_inputs/selection.json exists; frozen inputs are never overwritten")
    write_json(os.path.join(d, "selection.json"), plan)
    hashes = {"selection.json": sha256_file(os.path.join(d, "selection.json"))}
    for name in ("balanced", "controlled", "wording", "fixed_sae", "patching", "behavior"):
        p = os.path.join(out, "datasets", name, "states.jsonl")
        hashes[f"datasets/{name}/states.jsonl"] = sha256_file(p)
    hashes["datasets/patching/pairs.jsonl"] = sha256_file(os.path.join(out, "datasets", "patching", "pairs.jsonl"))
    write_json(os.path.join(d, "file_hashes.json"), hashes)
    return plan
