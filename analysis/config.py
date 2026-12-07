"""Probing settings and their defaults, defined once (same pattern as runner/config.py).

Standard library only (slurms/resolve.py validates experiments on the login node with ``python3 -I``).
An analysis experiment is an experiments/<name>.json with "task": "analysis":

    {"description": "...", "task": "analysis", "seed": 0,
     "model": {...ModelConfig: the base model the adapters belong to...},
     "analysis": {...AnalysisConfig...}, "slurm": {...SlurmConfig...},
     "runs": [{"name": "initial", "analysis": {"mode": "probe", ...}}, ...]}

Every run is its own Slurm job. A run may override "seed", "model", "analysis" and "slurm".
The top-level "seed" seeds the random placement of the probe states (seed 0 = the states used so far).
"""

from __future__ import annotations

from dataclasses import dataclass

from runner.config import ConfigError, _check_choices, _opt, parse_seeds

ANALYSIS_MODES = ("probe", "reprobe", "seed_compare",
                  # standalone analysis modules wrapped as modes (analysis/__main__.py WRAPPED); settings in "options"
                  "extract", "perturb", "update_subspace", "reward_signature", "compare", "report", "probe_geometry",
                  # representation-analysis runbook (analysis/full): GPU stages and CPU analyses
                  "full_gpu", "full_analyze", "full_partial", "full_stitch", "full_steer", "full_hints")
MODEL_MODES = ("probe", "extract", "perturb", "full_gpu", "full_stitch", "full_steer", "full_hints")  # the modes that load the LLM (need a GPU)
REWARDS = ("distance", "semantic")  # the two GRPO models every probe compares


@dataclass
class AnalysisConfig:
    mode: str = _opt("probe", "probe: build probe states, extract hidden states of base + every checkpoint, probe, "
                              "CKA; reprobe: re-probe saved hidden states (harder concepts + bootstrap tests, no "
                              "model); seed_compare: CKA between the models of different probe runs",
                     kind=str, choices=ANALYSIS_MODES)
    # ---------------------------------------------------------------- probe
    train_runs: dict = _opt(help="probe: GRPO run directory per reward, e.g. {\"distance\": \"results/...\", "
                                 "\"semantic\": \"...\"}; checkpoints are read from <dir>/checkpoints/iter_NNNN",
                            factory=dict, kind="str_dict")
    iterations: str = _opt("4,12,32,80", "probe: checkpoint iterations to extract", kind=str)
    seeds: str = _opt("0-249", "probe: env seeds the probe states come from (training used 100000+)", kind=str)
    batch_size: int = _opt(16, "probe: prompts per forward pass", kind=int)
    # ---------------------------------------------------------------- reprobe
    source: str | None = _opt(None, "reprobe: a probe run directory (states.jsonl + hidden/)", kind="opt_str")
    band: str = _opt("19-28", "reprobe: layers averaged in the bootstrap tests", kind=str)
    # ---------------------------------------------------------------- seed_compare
    sources: list = _opt(help="seed_compare: one \"<probe run dir>:<final iteration>\" per training seed",
                         factory=list, kind="str_list")
    device: str = _opt("cuda", "reprobe / seed_compare: where the probes and CKA run", kind=str)
    # ---------------------------------------------------------------- wrapped modules
    options: dict = _opt(help="extract / perturb / update_subspace / reward_signature / compare / report: settings "
                              "passed to that module's command line as --<key> <value> (keys with _ become -), "
                              "e.g. {\"design\": \"branching\"} for compare; --out is always the run directory",
                         factory=dict, kind="str_dict")

    def validate(self, where: str) -> None:
        _check_choices(self, where)
        try:
            (self.iterations == "auto" or parse_seeds(self.iterations)), parse_seeds(self.seeds), parse_seeds(self.band)
        except ValueError:
            raise ConfigError(f"{where}: iterations / seeds / band must look like '4,12,32' or '0-249'") from None
        if self.batch_size < 1:
            raise ConfigError(f"{where}: batch_size must be >= 1")
        if self.mode == "probe" and sorted(self.train_runs) != sorted(REWARDS):
            raise ConfigError(f"{where}: probe needs train_runs with exactly the keys {list(REWARDS)}")
        if self.mode == "reprobe" and not self.source:
            raise ConfigError(f"{where}: reprobe needs source (a probe run directory)")
        if self.mode == "seed_compare":
            if len(self.sources) < 2:
                raise ConfigError(f"{where}: seed_compare needs at least two sources")
            for s in self.sources:
                d, sep, it = s.rpartition(":")
                if not sep or not d or not it.isdigit():
                    raise ConfigError(f'{where}: sources entries look like "results/probing/initial:80", got {s!r}')

    def uses_model(self) -> bool:
        """probe / extract / perturb load the LLM; the other modes work on saved hidden states or results."""
        return self.mode in MODEL_MODES
