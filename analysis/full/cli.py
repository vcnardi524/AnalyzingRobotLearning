"""Single entry point for the representation-analysis runbook stages.

Exit codes (runbook Part Twenty-One): 0 ok, 2 bad arguments, 3 missing input, 4 validation failed,
5 runtime/GPU failure, 6 partial result, 7 hash mismatch.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import traceback

from analysis.full.ids import write_json


def _log(out: str, stage: str, event: str, **kw) -> None:
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    rec = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "stage": stage, "event": event,
           "host": socket.gethostname(), "pid": os.getpid(), **kw}
    with open(os.path.join(out, "logs", f"{stage}.jsonl"), "a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
    with open(os.path.join(out, "logs", f"{stage}.log"), "a") as f:
        f.write(f"{rec['utc']} {event} {json.dumps(kw, sort_keys=True)}\n")
    print(f"[{stage}] {event} {kw if kw else ''}", flush=True)


def _provenance(out: str, stage: str, args) -> None:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.splitlines()
    write_json(os.path.join(out, "manifests", f"provenance_{stage}.json"),
               {"argv": sys.argv, "args": vars(args), "git_commit": commit, "dirty": dirty,
                "python": sys.version, "host": socket.gethostname(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
                "start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})


def cmd_build_datasets(args) -> int:
    from analysis.full import datasets as D

    root = os.path.join(args.output, "datasets")
    names = args.only or list(D.BUILDERS)
    for name in names:
        d = os.path.join(root, name)
        if os.path.exists(os.path.join(d, "manifest.json")):
            _log(args.output, "datasets", "skip_existing", dataset=name)
            continue
        os.makedirs(d, exist_ok=True)
        t = time.time()
        if name == "reproduction":
            man = D.build_reproduction(d, args.reference)
        else:
            man = D.BUILDERS[name](d)
        _log(args.output, "datasets", "built", dataset=name, rows=man["rows"], status=man.get("status"),
             seconds=round(time.time() - t, 1))
    return 0


def cmd_validate_datasets(args) -> int:
    from analysis.full.validation import split_registry, validate_dataset

    root = os.path.join(args.output, "datasets")
    reps = {}
    for name in args.only or ["reproduction", "behavior", "balanced", "controlled", "wording", "fixed_sae", "patching"]:
        d = os.path.join(root, name)
        if not os.path.exists(os.path.join(d, "manifest.json")):
            reps[name] = {"status": "blocked_missing_input"}
            continue
        reps[name] = validate_dataset(name, d)
        _log(args.output, "validate", "dataset", dataset=name, status=reps[name]["status"],
             failed=reps[name].get("failed_checks"))
    reg = split_registry(root)
    summary = {"datasets": {k: {"status": v["status"], "failed_checks": v.get("failed_checks", [])}
                            for k, v in reps.items()},
               "seed_clashes": reg["clashes"][:50], "training_seed_overlap": reg["training_seed_overlap"][:50]}
    write_json(os.path.join(root, "validation_summary.json"), summary)
    ok = all(v["status"] == "validated" for v in reps.values()) and not reg["clashes"]
    return 0 if ok else 4


def cmd_inventory(args) -> int:
    from analysis.full.inventory import run_inventory

    return run_inventory(args.roots, os.path.join(args.output, "manifests"), hash_files=not args.no_hash)


def cmd_freeze_plan(args) -> int:
    from analysis.full.plan import build_plan

    plan = build_plan(args.output)
    _log(args.output, "freeze", "frozen", checkpoints=len(plan["checkpoints"]),
         behavior=len(plan["behavior_checkpoints"]), patching=len(plan["patching_checkpoints"]))
    return 0


COMMANDS = {"build-datasets": cmd_build_datasets, "validate-datasets": cmd_validate_datasets,
            "inventory": cmd_inventory, "freeze-plan": cmd_freeze_plan}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m analysis.full")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in COMMANDS:
        sp = sub.add_parser(name)
        sp.add_argument("--output", required=True, help="the run directory results/representation_analysis_shriaan_<RUN_ID>")
        sp.add_argument("--only", action="append", help="restrict to these datasets (repeatable)")
        sp.add_argument("--dry-run", action="store_true")
        if name == "build-datasets":
            sp.add_argument("--reference", default="results/probing/initial/states.jsonl")
        if name == "inventory":
            sp.add_argument("--roots", nargs="+", default=["results/grpo"])
            sp.add_argument("--no-hash", action="store_true")
    args = p.parse_args(argv)
    if args.dry_run:
        print(f"would run {args.cmd} into {args.output}")
        return 0
    stage = args.cmd
    _provenance(args.output, stage, args)
    try:
        return COMMANDS[stage](args)
    except FileNotFoundError as e:
        _log(args.output, stage, "missing_input", error=str(e), traceback=traceback.format_exc())
        return 3
    except Exception as e:  # noqa: BLE001 - every failure is logged with its traceback, never swallowed
        _log(args.output, stage, "error", error=repr(e), traceback=traceback.format_exc())
        return 5
