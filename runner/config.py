"""Every experiment setting and its default, defined once.

Standard library only: ``slurms/resolve.py`` imports this on the login node without the venv, and
the runner, the episode loop and the policies take their defaults from here. To add a setting, add
a field to one of the dataclasses below. The config-file schema, the validation, the command-line
flags (``python -m evaluation --help``) and the job specs that run.sh writes all follow from it.

Sections (also the sections of an experiments/<name>.json file):
  ModelConfig  which model and how it is loaded. Evaluation runs with identical ModelConfigs share one job.
  EnvConfig    the task and what the model is shown (observation/history format, limits, actions).
  RunConfig    evaluation: what to run on a loaded model: seeds, K rollouts, sampling, chain of thought.
  SlurmConfig  resources for each Slurm job.
Task-specific sections live next to their task: training/config.py (GRPOConfig) and
analysis/config.py (AnalysisConfig).
"""

from __future__ import annotations

import argparse
from dataclasses import MISSING, asdict, dataclass, field, fields

# "task" of an experiment = the package that runs it (it must have __init__.py and __main__.py;
# runner/run.py checks). evaluation: zero-shot baseline; training: GRPO; analysis: probing.
TASKS = ("evaluation", "training", "analysis")
ALL_ACTIONS = ("TURN_LEFT", "TURN_RIGHT", "MOVE_FORWARD", "PICKUP", "DROP", "TOGGLE", "DONE")
BACKENDS = ("vllm", "hf", "random")
OBS_FORMATS = ("grid", "text", "full_grid", "full_text")
FULL_OBS_FORMATS = ("full_grid", "full_text")  # need MiniGridEnv(full_obs=True)
HISTORY_FORMATS = ("pairs", "actions", "none")
ANSWER_EXAMPLES = ("neutral", "move_forward")  # the answer-format example in the system prompt (policy/prompt.py)


class ConfigError(ValueError):
    pass


def _opt(default=MISSING, help="", *, factory=MISSING, kind=None, choices=None):
    """A dataclass field plus what the CLI / validator need to know about it."""
    meta = {"help": help, "kind": kind, "choices": choices}
    if factory is not MISSING:
        return field(default_factory=factory, metadata=meta)
    return field(default=default, metadata=meta)


@dataclass
class ModelConfig:
    id: str = _opt("Qwen/Qwen2.5-1.5B-Instruct", "Hugging Face model id or local path", kind=str)
    revision: str | None = _opt(None, "model revision (commit hash); None = whatever is cached", kind="opt_str")
    backend: str = _opt("vllm", "inference backend", kind=str, choices=BACKENDS)
    dtype: str = _opt("float16", "V100s have no bf16", kind=str)
    device: str = _opt("cuda", "hf backend only (cuda or cpu)", kind=str)
    gpu_memory_utilization: float = _opt(0.85, "vLLM: fraction of GPU memory to reserve", kind=float)
    max_model_len: int = _opt(8192, "vLLM context limit (prompt + output); Qwen2.5 supports 32768", kind=int)

    def validate(self, where: str) -> None:
        _check_choices(self, where)
        if not 0 < self.gpu_memory_utilization <= 1:
            raise ConfigError(f"{where}: gpu_memory_utilization must be in (0, 1]")
        if self.max_model_len < 256:
            raise ConfigError(f"{where}: max_model_len must be >= 256")


@dataclass
class EnvConfig:
    id: str = _opt("BabyAI-GoToRedBallNoDists-v0", "MiniGrid/BabyAI env id", kind=str)
    obs_format: str = _opt("grid", "grid: north-up map of the agent's view; text: prose; full_grid: the "
                           "whole room as a map; full_text: the whole room as a list (agent position, front cell, "
                           "every object with absolute and relative position)", kind=str, choices=OBS_FORMATS)
    history_format: str = _opt("pairs", "pairs: previous views + actions; actions: action names only; "
                               "none: no history (for full_grid, where the state is fully visible)",
                               kind=str, choices=HISTORY_FORMATS)
    history_len: int | None = _opt(None, "previous steps shown: null/'all' = every step, N = last N",
                                   kind="opt_int_all")
    answer_example: str = _opt("neutral", "answer format shown in the system prompt: neutral = {\"action\": "
                               "\"ACTION_NAME\"} (prompt v7, default); move_forward = the old example "
                               "{\"action\": \"MOVE_FORWARD\"} (prompt v1-v6, every run before 2026-11-21). "
                               "Small models copy a concrete example (3B chose MOVE_FORWARD 100% of the time)",
                               kind=str, choices=ANSWER_EXAMPLES)
    max_steps: int = _opt(64, "our step cap (the env also has its own limit)", kind=int)
    max_retries: int = _opt(2, "re-prompts after an invalid output before invalid_termination", kind=int)
    allowed_actions: list = _opt(help="actions the model may choose", factory=lambda: list(ALL_ACTIONS),
                                 kind="str_list")

    def validate(self, where: str) -> None:
        _check_choices(self, where)
        if self.history_len is not None and self.history_len < 0:
            raise ConfigError(f"{where}: history_len must be null (all steps) or >= 0")
        if self.max_steps < 1 or self.max_retries < 0:
            raise ConfigError(f"{where}: max_steps must be >= 1 and max_retries >= 0")
        bad = [a for a in self.allowed_actions if a not in ALL_ACTIONS]
        if bad or not self.allowed_actions:
            raise ConfigError(f"{where}: allowed_actions must be a non-empty subset of {list(ALL_ACTIONS)}; bad: {bad}")


@dataclass
class RunConfig:
    seeds: str = _opt("0", "env seeds, e.g. '0-19' or '0,3,7'", kind=str)
    k: int = _opt(1, "rollouts per env seed, all from the same initial state", kind=int)
    temperature: float = _opt(0.0, "0 = greedy", kind=float)
    top_p: float = _opt(1.0, "nucleus sampling", kind=float)
    reasoning: bool = _opt(False, "chain of thought in <think></think> before the action", kind=bool)
    max_new_tokens: int | None = _opt(None, "default: 16 action-only, 256 with reasoning", kind="opt_int")
    seed: int = _opt(0, "base sampling seed; rollout k of env seed s samples with seed + 1000*s + k", kind=int)

    def validate(self, where: str) -> None:
        try:
            parse_seeds(self.seeds)
        except ValueError:
            raise ConfigError(f'{where}: seeds must look like "0-19" or "0,3,7", got {self.seeds!r}') from None
        if self.k < 1:
            raise ConfigError(f"{where}: k must be >= 1")
        if self.temperature < 0 or not 0 < self.top_p <= 1:
            raise ConfigError(f"{where}: temperature must be >= 0 and top_p in (0, 1]")
        if self.k > 1 and self.temperature == 0:
            raise ConfigError(f"{where}: k > 1 with temperature 0 gives K identical greedy rollouts; set a temperature")
        if self.seed < 0 or (self.max_new_tokens is not None and self.max_new_tokens < 1):
            raise ConfigError(f"{where}: seed must be >= 0 and max_new_tokens >= 1")


# Everything that differs between the two clusters lives here (and cluster detection in run.sh):
#   pod   UCSB CNSI cluster: 4x Tesla V100 (sm_70) per node on partition "gpu". No bf16. --mem is fine.
#   styx  shared H200 node, split into MIG slices: a typed GPU is required (e.g. h200-3g.71gb), and --mem is
#         rejected (the node advertises 1 MB). Cores are not constrained, so jobs cap their thread pools.
CLUSTERS = {
    "pod": {"partitions": ("gpu", "short", "batch", "largemem"), "typed_gpu": False, "mem": True, "bf16": False},
    "styx": {"partitions": ("styx",), "typed_gpu": True, "mem": False, "bf16": True},
}


@dataclass
class SlurmConfig:
    cluster: str = _opt("pod", "which cluster this experiment is for; run.sh refuses to submit it on the other one",
                        kind=str, choices=tuple(CLUSTERS))
    partition: str = _opt("gpu", kind=str)
    gpus: int = _opt(1, kind=int)
    gpu_type: str | None = _opt(None, "typed GRES, e.g. h200-3g.71gb on styx (null = any GPU: --gres=gpu:N)",
                                kind="opt_str")
    cpus: int = _opt(8, kind=int)
    mem: str | None = _opt("48G", "null = do not pass --mem (styx advertises 1 MB, so --mem is rejected)",
                           kind="opt_str")
    time: str = _opt("2:00:00", "must cover every run grouped into the job", kind=str)

    def validate(self, where: str) -> None:
        _check_choices(self, where)
        if self.gpus < 0 or self.cpus < 1:
            raise ConfigError(f"{where}: gpus must be >= 0 and cpus >= 1")
        if self.gpu_type is not None and not self.gpu_type.replace("-", "").replace(".", "").isalnum():
            raise ConfigError(f"{where}: gpu_type {self.gpu_type!r} looks wrong")
        try:
            hours = time_to_hours(self.time)
        except (ValueError, KeyError):
            raise ConfigError(f"{where}: time {self.time!r} is not a Slurm time (e.g. 2:00:00 or 1-02:00:00)") from None
        if hours <= 0:
            raise ConfigError(f"{where}: time must be > 0")
        profile = CLUSTERS[self.cluster]
        if self.partition not in profile["partitions"]:
            raise ConfigError(f"{where}: partition {self.partition!r} is not on {self.cluster} "
                              f"(partitions: {list(profile['partitions'])})")
        if profile["typed_gpu"] and self.gpus > 0 and not self.gpu_type:
            raise ConfigError(f'{where}: on {self.cluster}, gpu_type must name the GPU (e.g. "h200-3g.71gb"), '
                              f"so the job cannot land on whatever slice is free")
        if not profile["mem"] and self.mem:
            raise ConfigError(f"{where}: on {self.cluster}, mem must be null (the node advertises 1 MB; --mem is rejected)")

    def min_gpu_gb(self) -> int:
        """Smallest memory the assigned GPU may have (checked in the job by slurms/gpu_preflight.py).

        GRES names are in GB and torch reports GiB: a "35gb" MIG slice shows 32.5 GiB, "71gb" 69.8 GiB.
        Require 90% of the nominal size, which catches a smaller slice and tolerates the units."""
        import re

        m = re.search(r"(\d+)gb", self.gpu_type or "")
        if m:
            return int(int(m.group(1)) * 0.9)
        return {"h200": 125}.get(self.gpu_type or "", 0)


SECTIONS = {"model": ModelConfig, "env": EnvConfig, "run": RunConfig, "slurm": SlurmConfig}


def check_model_on_cluster(model: ModelConfig, slurm: SlurmConfig, where: str) -> None:
    """A model setting the cluster's GPUs cannot run (pod's V100s have no bf16)."""
    if model.backend != "random" and model.device != "cpu" and slurm.gpus > 0 \
            and model.dtype == "bfloat16" and not CLUSTERS[slurm.cluster]["bf16"]:
        raise ConfigError(f'{where}: model.dtype bfloat16 does not run on {slurm.cluster} (V100s have no bf16); '
                          f'use "float16"')


# ---------------------------------------------------------------- helpers
def time_to_hours(t: str) -> float:
    """Slurm time formats: MM, MM:SS, HH:MM:SS, D-HH, D-HH:MM, D-HH:MM:SS."""
    days = 0
    if "-" in t:
        d, t = t.split("-", 1)
        days = int(d)
        h, m, s = ([int(x) for x in t.split(":")] + [0, 0])[:3]
    else:
        parts = [int(x) for x in t.split(":")]
        h, m, s = {1: (0, parts[0], 0), 2: (0, parts[0], parts[1]), 3: tuple(parts)}[len(parts)]
    return days * 24 + h + m / 60 + s / 3600


def parse_seeds(spec: str) -> list[int]:
    seeds: list[int] = []
    for part in str(spec).split(","):
        a, sep, b = part.strip().partition("-")
        lo, hi = int(a), int(b) if sep else int(a)
        if lo < 0 or hi < lo:
            raise ValueError(spec)
        seeds.extend(range(lo, hi + 1))
    return seeds


def _check_choices(obj, where: str) -> None:
    for f in fields(obj):
        choices = f.metadata.get("choices")
        if choices and getattr(obj, f.name) not in choices:
            raise ConfigError(f"{where}: {f.name} must be one of {list(choices)}, got {getattr(obj, f.name)!r}")


def _check_type(f, value, where: str):
    kind = f.metadata.get("kind")
    ok = {
        str: isinstance(value, str),
        int: isinstance(value, int) and not isinstance(value, bool),
        float: isinstance(value, (int, float)) and not isinstance(value, bool),
        bool: isinstance(value, bool),
        "opt_str": value is None or isinstance(value, str),
        "opt_int": value is None or (isinstance(value, int) and not isinstance(value, bool)),
        "opt_int_all": value is None or (isinstance(value, int) and not isinstance(value, bool)),
        "str_list": isinstance(value, list) and all(isinstance(v, str) for v in value),
        "str_dict": isinstance(value, dict) and all(isinstance(k, str) and isinstance(v, str)
                                                    for k, v in value.items()),
        "dict_list": isinstance(value, list) and all(isinstance(v, dict) for v in value),
    }[kind]
    if not ok:
        raise ConfigError(f"{where}: {f.name} has the wrong type: {value!r}")
    return float(value) if kind is float else value


def from_dict(cls, data: dict | None, where: str, base=None):
    """Build a section from a (partial) dict on top of ``base`` (default: the defaults).
    Unknown keys and wrong types are errors, so typos fail at submit time."""
    data = data or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{where} must be an object")
    names = {f.name for f in fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {sorted(unknown)} (allowed: {sorted(names)})")
    values = asdict(base) if base is not None else {}
    for f in fields(cls):
        if f.name in data:
            values[f.name] = _check_type(f, data[f.name], where)
    obj = cls(**values)
    obj.validate(where)
    return obj


# ---------------------------------------------------------------- command line (ad-hoc runs)
_PREFIX = {"model": "model-", "env": "env-", "run": ""}


def _parse_kind(kind):
    return {
        str: str, int: int, float: float, "opt_str": str, "opt_int": int,
        "opt_int_all": lambda v: None if v in ("all", "none", "null") else int(v),
        "str_list": lambda v: [a.strip().upper() for a in v.split(",") if a.strip()],
    }[kind]


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """One flag per setting: --model-<x>, --env-<x>, and the run settings unprefixed."""
    for section in ("model", "env", "run"):
        group = parser.add_argument_group(section)
        for f in fields(SECTIONS[section]):
            flag = "--" + (_PREFIX[section] + f.name).replace("_", "-")
            default = f.default if f.default is not MISSING else f.default_factory()
            kind = f.metadata["kind"]
            dest = f"{section}__{f.name}"
            if kind is bool:
                group.add_argument(flag, dest=dest, action=argparse.BooleanOptionalAction, default=default,
                                   help=f.metadata["help"])
            else:
                shown = ",".join(default) if isinstance(default, list) else default
                group.add_argument(flag, dest=dest, type=_parse_kind(kind), default=default,
                                   choices=f.metadata.get("choices"), metavar=None if f.metadata.get("choices") else f.name.upper(),
                                   help=f"{f.metadata['help']} (default: {shown})")


def from_args(args: argparse.Namespace) -> tuple[ModelConfig, EnvConfig, RunConfig]:
    out = []
    for section in ("model", "env", "run"):
        values = {f.name: getattr(args, f"{section}__{f.name}") for f in fields(SECTIONS[section])}
        obj = SECTIONS[section](**values)
        obj.validate(f"--{section} settings")
        out.append(obj)
    return tuple(out)
