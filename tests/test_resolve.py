"""Tests for the experiment tooling: runner/config.py, slurms/resolve.py, runner/run.py and run.sh."""

import json
import os
import subprocess
from dataclasses import asdict
from pathlib import Path

import pytest

from evaluation.run_episode import EpisodeConfig
from policy.llm import GenConfig
from runner import config as C
from evaluation.__main__ import build_parser, episode_config, gen_config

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
    "task": "evaluation",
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
def ev(**kw):
    """An evaluation experiment with the given top-level keys."""
    return {"task": "evaluation", "seed": 0, **kw}


@pytest.mark.parametrize("cfg,needle", [
    (ev(runs=[{"name": "x", "temprature": 1.0}]), "unknown key"),
    (ev(runs=[{"name": "x", "k": 4}]), "identical greedy rollouts"),
    (ev(runs=[{"name": "x", "time": "1:00:00"}]), 'top-level "slurm" block'),
    (ev(runs=[{"name": "x", "slurm": {"time": "1:00:00"}}]), 'top-level "slurm" block'),
    (ev(runs=[{"name": "x", "env": {"obs_format": "pixels"}}]), "obs_format must be one of"),
    (ev(runs=[{"name": "x", "seeds": "5-2"}]), "seeds must look like"),
    (ev(runs=[{"name": "x", "k": "4"}]), "wrong type"),
    (ev(runs=[{"name": "x"}, {"name": "x"}]), "unique"),
    ({"task": "evaluation", "runs": [{"name": "x"}]}, '"seed" (a non-negative integer) is required'),
    ({"seed": 0, "runs": [{"name": "x"}]}, '"task" is required'),
    ({"task": "deploy", "seed": 0, "runs": [{"name": "x"}]}, '"task" is required'),
    (ev(grpo={}, runs=[{"name": "x"}]), "unknown top-level key"),
    (ev(model={"backend": "tgi"}, runs=[{"name": "x"}]), "backend must be one of"),
    # cluster rules (runner/config.py CLUSTERS)
    (ev(model={"dtype": "bfloat16"}, runs=[{"name": "x"}]), "bfloat16 does not run on pod"),
    (ev(slurm={"cluster": "styx", "partition": "styx", "mem": None}, runs=[{"name": "x"}]), "gpu_type must name"),
    (ev(slurm={"cluster": "styx", "partition": "styx", "gpu_type": "h200-1g.35gb"}, runs=[{"name": "x"}]),
     "mem must be null"),
    (ev(slurm={"cluster": "pod", "partition": "styx"}, runs=[{"name": "x"}]), "is not on pod"),
    (ev(slurm={"time": "soon"}, runs=[{"name": "x"}]), "not a Slurm time"),
])
def test_resolver_rejects_bad_configs(tmp_path, cfg, needle):
    assert needle in resolve(cfg, tmp_path, "--jobs", ok=False)


# ---------------------------------------------------------------- run.sh
def run_sh(tmp_path, *args, env_cluster="pod"):
    env = {**os.environ, "EXP_DIR": str(tmp_path / "experiments"), "RESULTS_ROOT": str(tmp_path / "results"),
           "CLUSTER": env_cluster}
    return subprocess.run([str(ROOT / "run.sh"), *args], capture_output=True, text=True, env=env, cwd=ROOT)


@pytest.fixture
def exp_dir(tmp_path):
    (tmp_path / "experiments").mkdir()
    cfg = {"task": "evaluation", "seed": 0, "model": {"backend": "random"}, "slurm": {"gpus": 0},
           "runs": [{"name": "r1", "seeds": "0-1", "k": 2, "temperature": 1.0},
                    {"name": "r2", "seeds": "0", "env": {"max_steps": 5}}]}
    (tmp_path / "experiments" / "t.json").write_text(json.dumps(cfg))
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
        assert {"config.json", "episodes.jsonl", "metrics.json", "env.txt", "git.txt", "run_info.json"} <= set(os.listdir(out / r))
        (attempt,) = json.load(open(out / r / "run_info.json"))["attempts"]
        assert attempt["status"] == "ok" and attempt["exit_code"] == 0 and attempt["task"] == "evaluation"
        assert attempt["run"] == r and attempt["experiment"] == "t" and "versions" in attempt
    assert len((out / "r1" / "episodes.jsonl").read_text().splitlines()) == 4  # 2 seeds x k=2
    assert json.load(open(out / "r2" / "config.json"))["env"]["max_steps"] == 5
    (job_dir,) = (out / "_jobs").iterdir()
    assert {"spec.json", "env.txt"} <= set(os.listdir(job_dir))
    log = (exp_dir / "experiments" / "runs.tsv").read_text().splitlines()
    assert len(log) == 3 and all("\tlocal\t" in line for line in log[1:])

    again = run_sh(exp_dir, "--local", "t")  # never overwrite
    assert again.returncode != 0 and "already exists" in again.stderr

    cfg = json.loads((exp_dir / "experiments" / "t.json").read_text())
    cfg["runs"].append({"name": "r3", "seeds": "0"})
    (exp_dir / "experiments" / "t.json").write_text(json.dumps(cfg))
    changed = run_sh(exp_dir, "--local", "t", "--only", "r3")  # same results dir, edited config
    assert changed.returncode != 0 and "changed since runs were submitted" in changed.stderr


def test_run_sh_finds_experiments_in_subfolders(exp_dir):
    sub = exp_dir / "experiments" / "tests"
    sub.mkdir()
    (exp_dir / "experiments" / "t.json").rename(sub / "t.json")
    for name in ("t", "tests/t"):  # found by bare name or with its folder
        res = run_sh(exp_dir, "--dry-run", name)
        assert res.returncode == 0 and "job0_random" in res.stdout, res.stderr
    assert "tests/t" in run_sh(exp_dir, "--list").stdout
    res = run_sh(exp_dir, "--local", "t", "--only", "r2")
    assert res.returncode == 0, res.stderr + res.stdout
    assert (exp_dir / "results" / "tests" / "t" / "r2" / "episodes.jsonl").exists()  # results mirror the folder
    assert not (exp_dir / "results" / "t").exists()
    assert "\ttests/t\tr2\t" in (exp_dir / "experiments" / "runs.tsv").read_text()
    (exp_dir / "experiments" / "other").mkdir()
    (exp_dir / "experiments" / "other" / "t.json").write_text((sub / "t.json").read_text())
    amb = run_sh(exp_dir, "--dry-run", "t")
    assert amb.returncode != 0 and "ambiguous" in amb.stderr



def test_run_sh_refuses_other_cluster_and_resume_of_evaluation(exp_dir):
    res = run_sh(exp_dir, "--local", "t", env_cluster="styx")
    assert res.returncode != 0 and "is for cluster pod, but this machine is styx" in res.stderr
    assert not (exp_dir / "results").exists()
    res = run_sh(exp_dir, "--local", "t", "--resume")
    assert res.returncode != 0 and "--resume is for training runs only" in res.stderr


# ---------------------------------------------------------------- resolver: training + analysis jobs
TRAIN = {
    "task": "training", "seed": 0,
    "model": {"dtype": "bfloat16", "max_model_len": 2048},
    "env": {"id": "BabyAI-PickupDist-v0", "obs_format": "full_text", "history_format": "none"},
    "grpo": {"shaping": "distance", "shaping_coef": 0.5},
    "slurm": {"cluster": "styx", "partition": "styx", "gpu_type": "h200-3g.71gb", "mem": None, "time": "3:00:00"},
    "runs": [{"name": "a"}, {"name": "b", "seed": 1, "grpo": {"shaping": "semantic", "shaping_coef": 1.0},
                                "slurm": {"time": "5:00:00"}}],
}


def test_training_one_job_per_run_with_overrides(tmp_path):
    assert resolve(TRAIN, tmp_path, "--jobs").strip() == "2"
    a, b = (spec(TRAIN, tmp_path, j)["runs"][0] for j in range(2))
    assert a["grpo"]["shaping"] == "distance" and a["seed"] == 0 and a["time_budget_h"] == 2.5
    assert b["grpo"]["shaping"] == "semantic" and b["grpo"]["shaping_coef"] == 1.0 and b["seed"] == 1
    assert b["time_budget_h"] == 4.5 and b["grpo"]["k"] == a["grpo"]["k"]  # untouched keys come from the top level
    assert "TIME=5:00:00" in resolve(TRAIN, tmp_path, "--job", "1")
    resumed = json.loads(resolve(TRAIN, tmp_path, "--job-spec", "0", str(tmp_path / "results"), "", "--resume"))
    assert resumed["resume"] is True and spec(TRAIN, tmp_path, 0)["resume"] is False


ANALYSIS = {
    "task": "analysis", "seed": 0, "model": {"dtype": "bfloat16"},
    "analysis": {"mode": "reprobe"},
    "slurm": {"cluster": "styx", "partition": "styx", "gpu_type": "h200-1g.35gb", "mem": None},
    "runs": [{"name": "p", "analysis": {"mode": "probe", "train_runs": {"distance": "d", "semantic": "s"}},
              "slurm": {"gpu_type": "h200-3g.71gb"}},
             {"name": "r", "analysis": {"source": "results/probing/p"}},
             {"name": "c", "analysis": {"mode": "seed_compare", "sources": ["x:80", "y:64"], "device": "cpu"},
              "slurm": {"gpus": 0, "gpu_type": None}}],
}


def test_analysis_jobs_modes_and_model_check(tmp_path):
    assert resolve(ANALYSIS, tmp_path, "--jobs").strip() == "3"
    shells = [resolve(ANALYSIS, tmp_path, "--job", str(j)) for j in range(3)]
    assert "MODEL=Qwen/Qwen2.5-1.5B-Instruct" in shells[0] and "MIN_GPU_GB=63" in shells[0]
    assert "MODEL=''" in shells[1] and "MODEL=''" in shells[2]  # no model loaded -> no HF cache check
    assert "GPUS=0" in shells[2]
    assert spec(ANALYSIS, tmp_path, 1)["runs"][0]["analysis"]["source"] == "results/probing/p"


@pytest.mark.parametrize("analysis,needle", [
    ({"mode": "probe", "train_runs": {"full_distance": "d"}}, "must not contain"),
    ({"mode": "reprobe"}, "needs source"),
    ({"mode": "seed_compare", "sources": ["x:80"]}, "at least two sources"),
    ({"mode": "seed_compare", "sources": ["x", "y"]}, "sources entries look like"),
])
def test_analysis_rejects_incomplete_modes(tmp_path, analysis, needle):
    cfg = {**ANALYSIS, "analysis": analysis, "runs": [{"name": "x"}]}
    assert needle in resolve(cfg, tmp_path, "--jobs", ok=False)


# ---------------------------------------------------------------- runner/run.py
def test_find_task_requires_init_and_main(tmp_path, monkeypatch):
    import sys

    from runner import run as R
    for task in C.TASKS:
        assert callable(R.find_task(task).run_job)
    (tmp_path / "nomain").mkdir()
    (tmp_path / "nomain" / "__init__.py").write_text("")
    (tmp_path / "noinit").mkdir()
    (tmp_path / "noinit" / "__main__.py").write_text("def run_job(spec): return 0")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(R, "TASKS", (*C.TASKS, "nomain", "noinit"))
    with pytest.raises(SystemExit, match="__main__.py not found"):
        R.find_task("nomain")
    with pytest.raises(SystemExit, match="__init__.py not found"):
        R.find_task("noinit")
    with pytest.raises(SystemExit, match="unknown task"):
        R.find_task("policy")
    sys.modules.pop("nomain", None), sys.modules.pop("noinit", None)


def test_run_records_every_attempt_even_on_failure(tmp_path, monkeypatch):
    import types

    from runner import run as R
    calls = []

    def run_job(spec):
        calls.append(spec["resume"])
        if spec["resume"]:
            raise RuntimeError("boom")
        return 3

    monkeypatch.setattr(R, "find_task", lambda task: types.SimpleNamespace(run_job=run_job))
    run_dir = tmp_path / "results" / "e" / "r"
    base = {"task": "training", "experiment": "e", "job": "job0_r", "runs": [{"name": "r", "run_dir": str(run_dir)}]}
    p = tmp_path / "spec.json"
    p.write_text(json.dumps({**base, "resume": False}))
    assert R.run(str(p)) == 3
    p.write_text(json.dumps({**base, "resume": True}))
    with pytest.raises(RuntimeError):
        R.run(str(p))
    first, second = json.load(open(run_dir / "run_info.json"))["attempts"]
    assert (first["status"], first["exit_code"], first["resume"]) == ("failed", 3, False)
    assert (second["status"], second["exit_code"], second["resume"]) == ("failed", 1, True)
    assert all("finished_utc" in a and a["run"] == "r" for a in (first, second)) and calls == [False, True]
