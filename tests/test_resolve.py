"""Tests for the experiment tooling: runner/config.py, slurms/resolve.py and run.sh."""

import json
import os
import subprocess
from dataclasses import asdict
from pathlib import Path

import pytest

from evaluation.run_episode import EpisodeConfig
from policy.llm import GenConfig
from runner import config as C
from runner.run import build_parser, episode_config, gen_config

ROOT = Path(__file__).resolve().parent.parent
RESOLVE = ["python3", "-I", str(ROOT / "slurms" / "resolve.py")]


def resolve(cfg: dict, tmp_path, *args, ok=True):
    path = tmp_path / "exp.json"
    path.write_text(json.dumps(cfg))
    res = subprocess.run([*RESOLVE, str(path), *args], capture_output=True, text=True)
    assert (res.returncode == 0) == ok, res.stderr
    return res.stdout if ok else res.stderr


def spec(cfg, tmp_path, j, only=""):
    return json.loads(resolve(cfg, tmp_path, "--job-spec", str(j), str(tmp_path / "results"), only))


MODELS3 = {
    "seed": 0,
    "runs": [
        {"name": "a_act", "seeds": "0"},
        {"name": "b_act", "seeds": "0", "model": {"id": "Qwen/Qwen2.5-3B-Instruct"}},
        {"name": "a_cot", "seeds": "0", "reasoning": True},
        {"name": "a_group", "seeds": "0-2", "k": 4, "temperature": 1.0, "env": {"history_len": 5}},
        {"name": "c_act", "seeds": "0", "model": {"id": "Qwen/Qwen2.5-7B-Instruct"}},
    ],
}


# ---------------------------------------------------------------- one source of defaults
def test_library_defaults_come_from_config():
    env, run = C.EnvConfig(), C.RunConfig()
    assert asdict(EpisodeConfig()) == asdict(episode_config(env, run))
    assert GenConfig() == gen_config(run)


def test_cli_defaults_equal_config_defaults():
    model, env, run = C.from_args(build_parser().parse_args([]))
    assert (model, env, run) == (C.ModelConfig(), C.EnvConfig(), C.RunConfig())


def test_cli_flags_parse_into_sections():
    args = build_parser().parse_args(["--model-backend", "hf", "--env-history-len", "all", "--env-max-steps", "20",
                                      "--env-allowed-actions", "turn_left,move_forward", "--k", "4",
                                      "--temperature", "1", "--reasoning"])
    model, env, run = C.from_args(args)
    assert model.backend == "hf" and env.history_len is None and env.max_steps == 20
    assert env.allowed_actions == ["TURN_LEFT", "MOVE_FORWARD"] and run.k == 4 and run.reasoning


# ---------------------------------------------------------------- resolver: grouping
def test_runs_grouped_by_model_in_config_order(tmp_path):
    assert resolve(MODELS3, tmp_path, "--jobs").strip() == "3"
    names = [spec(MODELS3, tmp_path, j)["runs"] for j in range(3)]
    assert [[r["name"] for r in rs] for rs in names] == [["a_act", "a_cot", "a_group"], ["b_act"], ["c_act"]]
    shell = resolve(MODELS3, tmp_path, "--job", "1")
    assert "JOB_KEY=job1_Qwen2.5-3B-Instruct" in shell and "RUN_NAMES=b_act" in shell


def test_spec_carries_resolved_settings(tmp_path):
    s = spec(MODELS3, tmp_path, 0)
    group = s["runs"][2]
    assert s["model"] == asdict(C.ModelConfig())
    assert group["run"]["k"] == 4 and group["run"]["seed"] == 0 and group["env"]["history_len"] == 5
    assert s["runs"][0]["env"]["history_len"] is None  # default: full history
    assert group["run_dir"] == str((tmp_path / "results" / "a_group").resolve())


def test_spec_only_filters_runs(tmp_path):
    assert [r["name"] for r in spec(MODELS3, tmp_path, 0, "a_cot")["runs"]] == ["a_cot"]


# ---------------------------------------------------------------- resolver: validation
@pytest.mark.parametrize("cfg,needle", [
    ({"seed": 0, "runs": [{"name": "x", "temprature": 1.0}]}, "unknown key"),
    ({"seed": 0, "runs": [{"name": "x", "k": 4}]}, "identical greedy rollouts"),
    ({"seed": 0, "runs": [{"name": "x", "time": "1:00:00"}]}, "top-level \"slurm\" block"),
    ({"seed": 0, "runs": [{"name": "x", "env": {"obs_format": "pixels"}}]}, "obs_format must be one of"),
    ({"seed": 0, "runs": [{"name": "x", "seeds": "5-2"}]}, "seeds must look like"),
    ({"seed": 0, "runs": [{"name": "x", "k": "4"}]}, "wrong type"),
    ({"seed": 0, "runs": [{"name": "x"}, {"name": "x"}]}, "unique"),
    ({"runs": [{"name": "x"}]}, '"seed" is required'),
    ({"seed": 0, "model": {"backend": "tgi"}, "runs": [{"name": "x"}]}, "backend must be one of"),
])
def test_resolver_rejects_bad_configs(tmp_path, cfg, needle):
    assert needle in resolve(cfg, tmp_path, "--jobs", ok=False)


# ---------------------------------------------------------------- run.sh
def run_sh(tmp_path, *args):
    env = {**os.environ, "EXP_DIR": str(tmp_path / "configs"), "RESULTS_ROOT": str(tmp_path / "results")}
    return subprocess.run([str(ROOT / "run.sh"), *args], capture_output=True, text=True, env=env, cwd=ROOT)


@pytest.fixture
def exp_dir(tmp_path):
    (tmp_path / "configs").mkdir()
    cfg = {"seed": 0, "model": {"backend": "random"}, "slurm": {"gpus": 0},
           "runs": [{"name": "r1", "seeds": "0-1", "k": 2, "temperature": 1.0},
                    {"name": "r2", "seeds": "0", "env": {"max_steps": 5}}]}
    (tmp_path / "configs" / "t.json").write_text(json.dumps(cfg))
    return tmp_path


def test_run_sh_dry_run_lists_job_and_non_default_settings(exp_dir):
    res = run_sh(exp_dir, "--dry-run", "t")
    assert res.returncode == 0, res.stderr
    assert "job0_random" in res.stdout and "r1: seeds=0-1 k=2 temperature=1.0" in res.stdout
    assert "r2: (defaults) | env: max_steps=5" in res.stdout
    assert not (exp_dir / "results").exists()


def test_run_sh_local_layout_and_guards(exp_dir):
    res = run_sh(exp_dir, "--local", "t")
    assert res.returncode == 0, res.stderr + res.stdout
    out = exp_dir / "results" / "t"
    for r in ("r1", "r2"):
        assert {"config.json", "episodes.jsonl", "metrics.json", "env.txt", "git.txt"} <= set(os.listdir(out / r))
    assert len((out / "r1" / "episodes.jsonl").read_text().splitlines()) == 4  # 2 seeds x k=2
    assert json.load(open(out / "r2" / "config.json"))["env"]["max_steps"] == 5
    (job_dir,) = (out / "_jobs").iterdir()
    assert {"spec.json", "env.txt"} <= set(os.listdir(job_dir))
    log = (exp_dir / "configs" / "runs.tsv").read_text().splitlines()
    assert len(log) == 3 and all("\tlocal\t" in line for line in log[1:])

    again = run_sh(exp_dir, "--local", "t")  # never overwrite
    assert again.returncode != 0 and "already exists" in again.stderr

    cfg = json.loads((exp_dir / "configs" / "t.json").read_text())
    cfg["runs"].append({"name": "r3", "seeds": "0"})
    (exp_dir / "configs" / "t.json").write_text(json.dumps(cfg))
    changed = run_sh(exp_dir, "--local", "t", "--only", "r3")  # same results dir, edited config
    assert changed.returncode != 0 and "changed since runs were submitted" in changed.stderr
