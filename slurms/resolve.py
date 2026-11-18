#!/usr/bin/env python3
"""Read, validate and group an experiment config for run.sh. Standard library only.

    resolve.py <config.json> --count                          number of runs
    resolve.py <config.json> --names                          run names, one per line
    resolve.py <config.json> --describe                       the config's description
    resolve.py <config.json> --jobs                           number of Slurm jobs
    resolve.py <config.json> --job <j>                        shell assignments for job j (eval'd by run.sh)
    resolve.py <config.json> --job-spec <j> <results> [runs]  JSON spec for job j (only the named runs)
    resolve.py <config.json> --show-job <j> [runs]            readable summary of job j (for --dry-run)

Config format -- every setting and its default is defined once, in runner/config.py:

    {
      "description": "...", "notes": "...",
      "seed": 0,                       required; base sampling seed (RunConfig.seed) for every run
      "model": {...ModelConfig...},    run-wide model; a run may override with its own "model"
      "env":   {...EnvConfig...},      run-wide env;   a run may override with its own "env"
      "slurm": {...SlurmConfig...},    resources for EACH job
      "runs": [{"name": "...", ...RunConfig keys..., "model": {...}, "env": {...}}, ...]
    }

Unknown keys and wrong types are errors, so a typo like "temprature" fails at submit time.

Jobs: runs whose resolved ModelConfig is identical share ONE Slurm job (in config order). The job
loads the model once and runs them one after another; different models are separate parallel jobs.
"""
import json
import shlex
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root (run.sh uses python -I)
from runner.config import (ConfigError, EnvConfig, ModelConfig, RunConfig, SlurmConfig,  # noqa: E402
                           from_dict)

TOP = {"description", "notes", "seed", "model", "env", "slurm", "runs"}
RUN_EXTRA = {"name", "model", "env"}
VENV = ".venv"


def load(path):
    try:
        cfg = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise ConfigError(f"{path}: {e}") from None
    if not isinstance(cfg, dict):
        raise ConfigError(f"{path}: top level must be an object")
    if set(cfg) - TOP:
        raise ConfigError(f"{path}: unknown top-level key(s) {sorted(set(cfg) - TOP)} (allowed: {sorted(TOP)})")
    if "seed" not in cfg:
        raise ConfigError(f'{path}: "seed" is required (top level) so every run is reproducible, e.g. "seed": 0')
    if not isinstance(cfg.get("runs"), list) or not cfg["runs"]:
        raise ConfigError(f'{path}: "runs" must be a non-empty list')

    model0 = from_dict(ModelConfig, cfg.get("model"), f"{path}: model")
    env0 = from_dict(EnvConfig, cfg.get("env"), f"{path}: env")
    slurm = from_dict(SlurmConfig, cfg.get("slurm"), f"{path}: slurm")
    run0 = from_dict(RunConfig, {"seed": cfg["seed"]}, f"{path}: seed")

    runs, names = [], set()
    for i, raw in enumerate(cfg["runs"]):
        if not isinstance(raw, dict) or "name" not in raw:
            raise ConfigError(f'{path}: runs[{i}] needs at least "name"')
        name = raw["name"]
        if not isinstance(name, str) or not name.replace("_", "").replace("-", "").isalnum():
            raise ConfigError(f'{path}: run name {name!r} may only contain letters, digits, - and _')
        if name in names:
            raise ConfigError(f"{path}: run names must be unique ({name!r} repeats)")
        names.add(name)
        where = f'{path}: run "{name}"'
        slurm_keys = set(raw) & {"partition", "gpus", "cpus", "mem", "time"}
        if slurm_keys:
            raise ConfigError(f'{where}: {sorted(slurm_keys)} must go in the top-level "slurm" block '
                              f"(runs that share a model run in one job, so resources are per job)")
        run_keys = {k: v for k, v in raw.items() if k not in RUN_EXTRA}
        runs.append({
            "name": name,
            "model": from_dict(ModelConfig, raw.get("model"), f"{where}: model", base=model0),
            "env": from_dict(EnvConfig, raw.get("env"), f"{where}: env", base=env0),
            "run": from_dict(RunConfig, run_keys, where, base=run0),
        })
    return cfg, slurm, runs


def group_jobs(runs):
    """Runs sharing a ModelConfig -> one job, in order of first appearance."""
    groups = {}
    for r in runs:
        groups.setdefault(json.dumps(asdict(r["model"]), sort_keys=True), []).append(r)
    jobs = []
    for j, members in enumerate(groups.values()):
        model = members[0]["model"]
        base = "random" if model.backend == "random" else model.id.rstrip("/").split("/")[-1]
        key = f"job{j}_" + "".join(c if c.isalnum() or c in "-_." else "_" for c in base)
        jobs.append({"key": key, "model": model, "runs": members})
    return jobs


def job_shell(slurm, job):
    out = {
        "JOB_KEY": job["key"], "RUN_NAMES": " ".join(r["name"] for r in job["runs"]),
        "BACKEND": job["model"].backend, "MODEL": job["model"].id, "VENV_PATH": VENV,
        "PARTITION": slurm.partition, "GPUS": str(slurm.gpus), "GPU_TYPE": slurm.gpu_type or "",
        "CPUS": str(slurm.cpus), "MEM": slurm.mem or "", "TIME": slurm.time,
    }
    return "\n".join(f"{k}={shlex.quote(v)}" for k, v in out.items())


def job_spec(job, results_dir, only=None):
    root = Path(results_dir).resolve()
    return {"job": job["key"], "model": asdict(job["model"]),
            "runs": [{"name": r["name"], "run_dir": str(root / r["name"]),
                      "env": asdict(r["env"]), "run": asdict(r["run"])}
                     for r in job["runs"] if not only or r["name"] in only]}


def show_job(job, only=None):
    """One line per run: only the settings that differ from runner/config.py defaults."""
    def diff(obj, cls):
        d, base = asdict(obj), asdict(cls())
        return " ".join(f"{k}={json.dumps(v) if not isinstance(v, str) else v}" for k, v in d.items() if v != base[k])
    lines = [f"model: {diff(job['model'], ModelConfig) or '(defaults)'}"]
    for r in job["runs"]:
        if only and r["name"] not in only:
            continue
        env = diff(r["env"], EnvConfig)
        lines.append(f"  - {r['name']}: {diff(r['run'], RunConfig) or '(defaults)'}" + (f" | env: {env}" if env else ""))
    return "\n".join(lines)


def main(argv):
    if len(argv) < 3:
        sys.exit(__doc__)
    path, what = argv[1], argv[2]
    try:
        cfg, slurm, runs = load(path)  # validates every run up front
    except ConfigError as e:
        sys.exit(str(e))
    jobs = group_jobs(runs)
    if what == "--count":
        print(len(runs))
    elif what == "--names":
        print("\n".join(r["name"] for r in runs))
    elif what == "--describe":
        print(cfg.get("description", ""))
    elif what == "--jobs":
        print(len(jobs))
    elif what == "--job":
        print(job_shell(slurm, jobs[int(argv[3])]))
    elif what == "--show-job":
        only = set(argv[4].split()) if len(argv) > 4 and argv[4] else None
        print(show_job(jobs[int(argv[3])], only))
    elif what == "--job-spec":
        only = set(argv[5].split()) if len(argv) > 5 and argv[5] else None
        print(json.dumps(job_spec(jobs[int(argv[3])], argv[4], only), indent=2))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
