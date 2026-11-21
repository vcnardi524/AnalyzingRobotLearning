#!/usr/bin/env python3
"""Read, validate and group an experiment for run.sh. Standard library only.

    resolve.py <experiment.json> --task                         the experiment's task
    resolve.py <experiment.json> --names                        run names, one per line
    resolve.py <experiment.json> --describe                     the experiment's description
    resolve.py <experiment.json> --jobs                         number of Slurm jobs
    resolve.py <experiment.json> --job <j>                      shell assignments for job j (eval'd by run.sh)
    resolve.py <experiment.json> --job-spec <j> <results> [runs] [--resume]
                                                                JSON spec for job j (only the named runs)
    resolve.py <experiment.json> --show-job <j> [runs]          readable summary of job j (for --dry-run)

Experiment format -- every setting and its default is defined once, next to the code that uses it
(runner/config.py, training/config.py, analysis/config.py):

    {
      "description": "...", "notes": "...",
      "task": "evaluation",            required: evaluation | training | analysis (the package that runs it)
      "seed": 0,                       required; a run may override it
      "model": {...ModelConfig...},    a run may override with its own "model"
      "env":   {...EnvConfig...},      evaluation + training; a run may override
      "grpo":  {...GRPOConfig...},     training only; a run may override
      "analysis": {...AnalysisConfig...},  analysis only; a run may override
      "slurm": {...SlurmConfig...},    resources for EACH job (incl. "cluster": pod | styx)
      "runs": [{"name": "...", "notes": "...", ...}, ...]
    }

Unknown keys and wrong types are errors, so a typo like "temprature" fails at submit time.

Jobs:
  evaluation  runs whose resolved ModelConfig is identical share ONE job (in config order): the model is
              loaded once and the runs execute one after another. Run keys are RunConfig keys. Resources
              are per job, so per-run "slurm" is rejected.
  training    one job (one GPU) per run. A run may override "seed", "model", "env", "grpo", "slurm".
  analysis    one job per run. A run may override "seed", "model", "analysis", "slurm".
"""
import json
import shlex
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root (run.sh uses python -I)
from analysis.config import AnalysisConfig  # noqa: E402
from runner.config import (TASKS, ConfigError, EnvConfig, ModelConfig, RunConfig, SlurmConfig,  # noqa: E402
                           check_model_on_cluster, from_dict)
from training.config import GRPOConfig, check_run, check_slurm, time_budget_h  # noqa: E402

COMMON_TOP = {"description", "notes", "task", "seed", "model", "slurm", "runs"}
TASK_TOP = {"evaluation": {"env"}, "training": {"env", "grpo"}, "analysis": {"analysis"}}
TASK_RUN_SECTIONS = {"evaluation": {"model", "env"}, "training": {"model", "env", "grpo", "slurm"},
                     "analysis": {"model", "analysis", "slurm"}}
SECTION_CLS = {"model": ModelConfig, "env": EnvConfig, "grpo": GRPOConfig, "analysis": AnalysisConfig,
               "slurm": SlurmConfig}
VENV = ".venv"


def load(path):
    """-> (raw config, task, runs); every run fully resolved and validated."""
    try:
        cfg = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise ConfigError(f"{path}: {e}") from None
    if not isinstance(cfg, dict):
        raise ConfigError(f"{path}: top level must be an object")
    task = cfg.get("task")
    if task not in TASKS:
        raise ConfigError(f'{path}: "task" is required and must be one of {list(TASKS)}, got {task!r}')
    allowed = COMMON_TOP | TASK_TOP[task]
    if set(cfg) - allowed:
        raise ConfigError(f"{path}: unknown top-level key(s) {sorted(set(cfg) - allowed)} for task {task} "
                          f"(allowed: {sorted(allowed)})")
    if not isinstance(cfg.get("seed"), int) or isinstance(cfg.get("seed"), bool) or cfg["seed"] < 0:
        raise ConfigError(f'{path}: "seed" (a non-negative integer) is required so every run is reproducible')
    if not isinstance(cfg.get("runs"), list) or not cfg["runs"]:
        raise ConfigError(f'{path}: "runs" must be a non-empty list')

    sections = ["model", "slurm", *sorted(TASK_TOP[task])]
    for s in sections:
        if not isinstance(cfg.get(s, {}), dict):
            raise ConfigError(f'{path}: "{s}" must be an object')
    run_sections = TASK_RUN_SECTIONS[task]
    runs, names = [], set()
    for i, raw in enumerate(cfg["runs"]):
        if not isinstance(raw, dict) or "name" not in raw:
            raise ConfigError(f'{path}: runs[{i}] needs at least "name"')
        name = raw["name"]
        if not isinstance(name, str) or not name.replace("_", "").replace("-", "").isalnum():
            raise ConfigError(f"{path}: run name {name!r} may only contain letters, digits, - and _")
        if name in names:
            raise ConfigError(f"{path}: run names must be unique ({name!r} repeats)")
        names.add(name)
        where = f'{path}: run "{name}"'
        if task == "evaluation":
            slurm_keys = set(raw) & {f for f in SlurmConfig.__dataclass_fields__}
            if slurm_keys or "slurm" in raw:
                raise ConfigError(f'{where}: slurm settings must go in the top-level "slurm" block '
                                  f"(evaluation runs that share a model run in one job, so resources are per job)")
            run_keys = {k: v for k, v in raw.items() if k not in {"name", "notes"} | run_sections}
            run_keys.setdefault("seed", cfg["seed"])
            entry = {"run": from_dict(RunConfig, run_keys, where)}
        else:
            extra = set(raw) - {"name", "notes", "seed"} - run_sections
            if extra:
                raise ConfigError(f"{where}: unknown key(s) {sorted(extra)} (allowed: "
                                  f"{sorted({'name', 'notes', 'seed'} | run_sections)})")
            seed = raw.get("seed", cfg["seed"])
            if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
                raise ConfigError(f'{where}: "seed" must be a non-negative integer')
            entry = {"seed": seed}
        for s in sections:
            # a run's section is the top-level one with the run's keys on top, validated as a whole: settings
            # that depend on each other (e.g. analysis mode + its inputs) may be split between the two
            override = raw.get(s, {}) if s in run_sections else {}
            if not isinstance(override, dict):
                raise ConfigError(f'{where}: "{s}" must be an object')
            entry[s] = from_dict(SECTION_CLS[s], {**cfg.get(s, {}), **override}, f"{where}: {s}")
        check_model_on_cluster(entry["model"], entry["slurm"], where)
        if task == "training":
            check_run(entry["model"], entry["env"], entry["grpo"], where)
            check_slurm(entry["slurm"], where)
        runs.append({"name": name, **entry})
    return cfg, task, runs


def uses_model(task, run):
    if task == "analysis":
        return run["analysis"].uses_model()
    return run["model"].backend != "random"


def group_jobs(task, runs):
    """evaluation: runs sharing a ModelConfig -> one job, in order of first appearance. Otherwise one job per run."""
    def safe(s):
        return "".join(c if c.isalnum() or c in "-_." else "_" for c in s)

    if task != "evaluation":
        return [{"key": f"job{j}_{safe(r['name'])}", "model": r["model"], "slurm": r["slurm"], "runs": [r]}
                for j, r in enumerate(runs)]
    groups = {}
    for r in runs:
        groups.setdefault(json.dumps(asdict(r["model"]), sort_keys=True), []).append(r)
    jobs = []
    for j, members in enumerate(groups.values()):
        model = members[0]["model"]
        base = "random" if model.backend == "random" else model.id.rstrip("/").split("/")[-1]
        jobs.append({"key": f"job{j}_{safe(base)}", "model": model, "slurm": members[0]["slurm"], "runs": members})
    return jobs


def job_shell(task, job):
    slurm, model = job["slurm"], job["model"]
    out = {
        "TASK": task, "JOB_KEY": job["key"], "RUN_NAMES": " ".join(r["name"] for r in job["runs"]),
        "BACKEND": model.backend, "VENV_PATH": VENV,
        # the model the job loads (run.sh checks it is in the local HF cache); empty = loads none
        "MODEL": model.id if any(uses_model(task, r) for r in job["runs"]) else "",
        "CLUSTER": slurm.cluster, "PARTITION": slurm.partition, "GPUS": str(slurm.gpus),
        "GPU_TYPE": slurm.gpu_type or "", "MIN_GPU_GB": str(slurm.min_gpu_gb()),
        "CPUS": str(slurm.cpus), "MEM": slurm.mem or "", "TIME": slurm.time,
    }
    return "\n".join(f"{k}={shlex.quote(v)}" for k, v in out.items())


def job_spec(path, task, job, results_dir, only=None, resume=False):
    """Everything the job needs, resolved: runner/run.py unpacks it and hands it to <task>/__main__.py."""
    root = Path(results_dir).resolve()
    runs = []
    for r in job["runs"]:
        if only and r["name"] not in only:
            continue
        e = {"name": r["name"], "run_dir": str(root / r["name"])}
        if task == "evaluation":
            e.update(env=asdict(r["env"]), run=asdict(r["run"]))
        elif task == "training":
            e.update(seed=r["seed"], model=asdict(r["model"]), env=asdict(r["env"]), grpo=asdict(r["grpo"]),
                     time_budget_h=round(time_budget_h(r["slurm"]), 2))
        else:
            e.update(seed=r["seed"], model=asdict(r["model"]), analysis=asdict(r["analysis"]))
        runs.append(e)
    return {"task": task, "experiment": root.name, "experiment_file": str(Path(path).resolve()),
            "job": job["key"], "model": asdict(job["model"]), "slurm": asdict(job["slurm"]),
            "resume": resume, "runs": runs}


def show_job(task, job, only=None):
    """One line per run: only the settings that differ from the defaults."""
    def diff(obj, cls):
        d, base = asdict(obj), asdict(cls())
        return " ".join(f"{k}={json.dumps(v) if not isinstance(v, str) else v}" for k, v in d.items() if v != base[k])

    lines = [f"model: {diff(job['model'], ModelConfig) or '(defaults)'}"]
    for r in job["runs"]:
        if only and r["name"] not in only:
            continue
        if task == "evaluation":
            env = diff(r["env"], EnvConfig)
            lines.append(f"  - {r['name']}: {diff(r['run'], RunConfig) or '(defaults)'}" + (f" | env: {env}" if env else ""))
        elif task == "training":
            env = diff(r["env"], EnvConfig)
            lines.append(f"  - {r['name']}: seed={r['seed']} {diff(r['grpo'], GRPOConfig) or '(grpo defaults)'}"
                         + (f" | env: {env}" if env else "")
                         + f" | stops resumably after {time_budget_h(r['slurm']):.2f} h")
        else:
            lines.append(f"  - {r['name']}: seed={r['seed']} {diff(r['analysis'], AnalysisConfig) or '(defaults)'}")
    return "\n".join(lines)


def main(argv):
    if len(argv) < 3:
        sys.exit(__doc__)
    path, what = argv[1], argv[2]
    rest = [a for a in argv[3:] if a != "--resume"]
    try:
        cfg, task, runs = load(path)  # validates every run up front
    except ConfigError as e:
        sys.exit(str(e))
    jobs = group_jobs(task, runs)
    if what == "--task":
        print(task)
    elif what == "--names":
        print("\n".join(r["name"] for r in runs))
    elif what == "--describe":
        print(cfg.get("description", ""))
    elif what == "--jobs":
        print(len(jobs))
    elif what == "--job":
        print(job_shell(task, jobs[int(rest[0])]))
    elif what == "--show-job":
        only = set(rest[1].split()) if len(rest) > 1 and rest[1] else None
        print(show_job(task, jobs[int(rest[0])], only))
    elif what == "--job-spec":
        only = set(rest[2].split()) if len(rest) > 2 and rest[2] else None
        print(json.dumps(job_spec(path, task, jobs[int(rest[0])], rest[1], only, "--resume" in argv), indent=2))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
