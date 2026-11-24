"""The one run file. Every experiment -- evaluation, GRPO training, probing -- goes through here.

    ./run.sh <experiment>   validates experiments/<experiment>.json, writes one job spec per Slurm job
                            (results/<experiment>/_jobs/<job>_<time>/spec.json: every setting resolved,
                            one entry per run), and the job runs

    python -m runner.run --spec results/<experiment>/_jobs/<job>_<time>/spec.json

What this file does, in order:
  1. unpack the spec: the task, the resolved settings, one entry (and results directory) per run;
  2. record the run: <run_dir>/run_info.json gets one entry per job attempt (spec, host, GPU, Slurm job,
     package versions, git), written BEFORE the task starts and completed with the exit code and duration
     when it ends, so a crash or a time-limit kill still leaves a record;
  3. find the task package: <task>/__init__.py and <task>/__main__.py must exist (evaluation/, training/,
     analysis/), and __main__.py must define run_job(spec) -> exit code;
  4. run it, and exit with its exit code (0 = everything ran; otherwise see the task's __main__.py).

Each task package can also be run directly for debugging (python -m evaluation --help, or
python -m <task> --spec <spec.json>); only this file records run_info.json.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import platform
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from runner.config import TASKS

REPO = Path(__file__).resolve().parent.parent
PACKAGES = ("minigrid", "gymnasium", "numpy", "torch", "transformers", "vllm", "peft")


# ---------------------------------------------------------------- run information
def git_info() -> dict:
    """Commit + whether tracked files differ. GPU nodes may have no git; run.sh also records git.txt at submit."""
    def run(*cmd):
        try:
            return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, cwd=REPO).strip()
        except Exception:
            return None
    return {"commit": run("git", "rev-parse", "HEAD"), "dirty": bool(run("git", "status", "--porcelain"))}


def package_versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for pkg in PACKAGES:
        try:
            out[pkg] = version(pkg)
        except Exception:
            out[pkg] = None
    return out


def gpu_info() -> str | None:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _update_run_info(run_dir: str, attempt: dict, new: bool) -> None:
    """run_info.json = {"attempts": [...]}: a resumed training run keeps the record of every job."""
    path = os.path.join(run_dir, "run_info.json")
    info = {"attempts": []}
    if os.path.exists(path):
        try:
            info = json.load(open(path))
        except (OSError, json.JSONDecodeError):
            pass
    if new or not info["attempts"]:
        info["attempts"].append(attempt)
    else:
        info["attempts"][-1] = attempt
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(info, f, indent=2)
    os.replace(tmp, path)


def start_record(spec: dict, spec_path: str) -> dict:
    attempt = {
        "status": "running",
        "started_utc": _now(),
        "experiment": spec["experiment"], "task": spec["task"], "job": spec["job"], "resume": spec.get("resume", False),
        "spec": str(Path(spec_path).resolve()), "experiment_file": spec.get("experiment_file"),
        "argv": sys.argv,
        "host": socket.gethostname(), "python": platform.python_version(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu": gpu_info(), "versions": package_versions(), "git": git_info(),
    }
    for r in spec["runs"]:
        os.makedirs(r["run_dir"], exist_ok=True)
        _update_run_info(r["run_dir"], {**attempt, "run": r["name"]}, new=True)
    return attempt


def finish_record(spec: dict, attempt: dict, exit_code: int, t0: float) -> None:
    for r in spec["runs"]:
        failed = exit_code != 0 if len(spec["runs"]) == 1 else os.path.exists(os.path.join(r["run_dir"], "error.txt"))
        _update_run_info(r["run_dir"], {**attempt, "run": r["name"], "status": "failed" if failed else "ok",
                                        "exit_code": exit_code, "finished_utc": _now(),
                                        "duration_s": round(time.perf_counter() - t0, 1)}, new=False)


# ---------------------------------------------------------------- task lookup
def find_task(task: str):
    """The task's __main__ module. The package must be a regular package (__init__.py) with a __main__.py
    that defines run_job(spec) -> int."""
    if task not in TASKS:
        raise SystemExit(f"unknown task {task!r}; expected one of {list(TASKS)}")
    pkg = importlib.util.find_spec(task)
    if pkg is None or pkg.origin is None or Path(pkg.origin).name != "__init__.py":
        raise SystemExit(f"task {task!r}: {task}/__init__.py not found (the task must be a regular package)")
    if not (Path(pkg.origin).parent / "__main__.py").exists():
        raise SystemExit(f"task {task!r}: {task}/__main__.py not found")
    module = importlib.import_module(f"{task}.__main__")
    if not callable(getattr(module, "run_job", None)):
        raise SystemExit(f"task {task!r}: {task}/__main__.py must define run_job(spec) -> int")
    return module


# ---------------------------------------------------------------- main
def run(spec_path: str) -> int:
    spec = json.load(open(spec_path))
    module = find_task(spec["task"])
    names = ", ".join(r["name"] for r in spec["runs"])
    print(f"{spec['task']} job {spec['job']} of {spec['experiment']}: {len(spec['runs'])} run(s): {names}"
          + (" (resume)" if spec.get("resume") else ""), flush=True)
    t0 = time.perf_counter()
    attempt = start_record(spec, spec_path)
    exit_code = 1
    try:
        exit_code = int(module.run_job(spec) or 0)
    finally:  # also on an exception or Ctrl-C: the record says the job did not finish cleanly
        finish_record(spec, attempt, exit_code, t0)
    print(f"{spec['task']} job {spec['job']} finished in {time.perf_counter() - t0:.0f}s, exit code {exit_code}", flush=True)
    return exit_code


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spec", required=True, help="job spec written by run.sh")
    args = p.parse_args(argv)
    sys.exit(run(args.spec))


if __name__ == "__main__":
    main()
