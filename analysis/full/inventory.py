"""Checkpoint inventory (runbook Part Four). Read-only: checkpoints are hashed, never modified."""

from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from analysis.full.ids import sha256_file, write_json, write_jsonl

BRANCH = re.compile(r"^branch_f(\d)_(distance|semantic|sparse)_r(\d)$")
WARM = re.compile(r"^warm_f(\d)$")
CONTROLLED_ITERS = (12, 16, 24, 32, 40)


def _group(run: str) -> str:
    if BRANCH.match(run):
        return "controlled_branch"
    if WARM.match(run):
        return "controlled_warmup"
    if "strong" in run:
        return "strong_shaping"
    if run.endswith("_rep"):
        return "noise_floor_rerun"
    if re.match(r"^(distance|semantic)(_seed\d)?$", run):
        return "independent_main"
    return "other"


def _record(run_dir: str, ckpt_dir: str) -> dict:
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    g = cfg.get("grpo", {})
    run = os.path.basename(run_dir).removeprefix("pickupdist_7b_")
    it = int(os.path.basename(ckpt_dir)[5:])
    shaping = g.get("shaping")
    reward = "sparse" if shaping == "none" else shaping
    m = BRANCH.match(run) or WARM.match(run)
    family = int(m.group(1)) if m else None
    sampling = int(BRANCH.match(run).group(3)) if BRANCH.match(run) else None
    notes = []
    git = open(os.path.join(run_dir, "git.txt")).read().split()[0] if os.path.exists(os.path.join(run_dir, "git.txt")) else None
    if git is None:
        notes.append("git.txt absent: training commit unknown")
    eval_path = os.path.join(run_dir, "eval", f"iter_{it:04d}.jsonl")
    rec = {
        "schema_version": 1,
        "checkpoint_id": f"{run}__iter_{it:04d}",
        "run_name": run,
        "group": _group(run),
        "run_directory": os.path.abspath(run_dir),
        "checkpoint_directory": os.path.abspath(ckpt_dir),
        "iteration": it,
        "reward": reward,
        "reward_density": None if reward is None else ("sparse" if reward == "sparse" else "dense"),
        "family": family,
        "sampling_copy": sampling,
        "training_seed": cfg.get("seed"),
        "sampling_seed_offset": g.get("sampling_seed_offset"),
        "init_from": g.get("init_from"),
        "init_iteration": g.get("init_iteration"),
        "shaping_coefficient": g.get("shaping_coef"),
        "advantage_mode": g.get("advantage_mode"),
        "train_seed_start": g.get("train_seed_start"),
        "base_model": cfg.get("model", {}).get("id"),
        "base_revision": cfg.get("model", {}).get("revision"),
        "obs_format": cfg.get("env", {}).get("obs_format"),
        "history_format": cfg.get("env", {}).get("history_format"),
        "training_git_commit": git,
        "config_path": os.path.abspath(os.path.join(run_dir, "config.json")),
        "metrics_path": os.path.abspath(os.path.join(run_dir, "metrics.jsonl")),
        "eval_path": os.path.abspath(eval_path) if os.path.exists(eval_path) else None,
        "load_validation": "pending",
        "notes": notes,
    }
    if rec["base_revision"] is None:
        rec["notes"].append("base revision not pinned in config; resolved from the local HF cache at load time")
    if rec["eval_path"] is None:
        rec["notes"].append("no greedy eval file for this iteration")
    return rec


def _hash(rec: dict) -> dict:
    d = rec["checkpoint_directory"]
    rec["adapter_config_sha256"] = sha256_file(os.path.join(d, "adapter_config.json"))
    rec["adapter_model_sha256"] = sha256_file(os.path.join(d, "adapter_model.safetensors"))
    rec["adapter_model_bytes"] = os.path.getsize(os.path.join(d, "adapter_model.safetensors"))
    return rec


def run_inventory(roots: list[str], out: str, hash_files: bool = True) -> int:
    os.makedirs(out, exist_ok=True)
    recs, latest = [], []
    for root in roots:
        if not os.path.isdir(root):
            continue
        for run in sorted(os.listdir(root)):
            rd = os.path.join(root, run)
            cdir = os.path.join(rd, "checkpoints")
            if not os.path.isdir(cdir) or not os.path.exists(os.path.join(rd, "config.json")):
                continue
            for c in sorted(os.listdir(cdir)):
                cd = os.path.join(cdir, c)
                if not (os.path.exists(os.path.join(cd, "adapter_model.safetensors"))
                        and os.path.exists(os.path.join(cd, "adapter_config.json"))):
                    continue
                if c == "latest":
                    latest.append(os.path.abspath(cd))
                    continue
                if c.startswith("iter_"):
                    recs.append(_record(rd, cd))
    if hash_files:
        with ThreadPoolExecutor(8) as ex:
            recs = list(ex.map(_hash, recs))
    write_jsonl(os.path.join(out, "checkpoints.jsonl"), recs)

    # required controlled matrix: warm f0/f1 @ 4, 8 + 12 branches @ 12..40 = 64 unique adapters
    have = {r["checkpoint_id"] for r in recs}
    required = [f"warm_f{f}__iter_{i:04d}" for f in (0, 1) for i in (4, 8)]
    required += [f"branch_f{f}_{rw}_r{s}__iter_{i:04d}" for f in (0, 1) for rw in ("distance", "semantic", "sparse")
                 for s in (0, 1) for i in CONTROLLED_ITERS]
    main = [f"{rw}{sfx}__iter_0032" for rw in ("distance", "semantic") for sfx in ("", "_seed1", "_seed2", "_seed3", "_seed4")]
    missing = {"controlled_matrix": [c for c in required if c not in have],
               "independent_main_iter32": [c for c in main if c not in have]}
    write_json(os.path.join(out, "checkpoint_missing.json"), missing)

    dup = defaultdict(list)
    for r in recs:
        if "adapter_model_sha256" in r:
            dup[r["adapter_model_sha256"]].append(r["checkpoint_id"])
    write_json(os.path.join(out, "checkpoint_duplicate_hashes.json"), {h: v for h, v in dup.items() if len(v) > 1})
    overlap = sorted({r["checkpoint_id"] for r in recs if (r["train_seed_start"] or 100000) < 100000})
    summary = {"n_checkpoints": len(recs), "n_latest_recorded": len(latest), "roots": roots,
               "by_group": dict(Counter(r["group"] for r in recs)),
               "by_reward": dict(Counter(str(r["reward"]) for r in recs)),
               "by_family": dict(Counter(str(r["family"]) for r in recs)),
               "by_sampling_copy": dict(Counter(str(r["sampling_copy"]) for r in recs)),
               "by_iteration": dict(sorted(Counter(r["iteration"] for r in recs).items())),
               "by_load_status": dict(Counter(r["load_validation"] for r in recs)),
               "controlled_matrix_required": len(required), "controlled_matrix_present": len(required) - len(missing["controlled_matrix"]),
               "unique_adapter_hashes": len(dup), "runs_with_training_seeds_below_100000": overlap,
               "latest_dirs": latest}
    write_json(os.path.join(out, "checkpoint_summary.json"), summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "latest_dirs"}, indent=1))
    return 0 if not missing["controlled_matrix"] and not missing["independent_main_iter32"] else 3
