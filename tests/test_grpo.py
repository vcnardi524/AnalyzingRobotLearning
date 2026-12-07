"""CPU tests for the GRPO data path (no model, no GPU). Torch-only tests skip if torch is missing."""

import json
import math
from pathlib import Path

import pytest

from runner.config import ConfigError
from training import config as TC  # noqa: F401
from training.advantages import assign_advantages, group_advantages
from training.samples import build_samples

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- advantages
def test_group_advantages_std_and_none():
    assert group_advantages([1.0, 0.0, 0.0, 1.0]) == [1.0, -1.0, -1.0, 1.0]
    assert group_advantages([1.0, 0.0, 0.0, 1.0], "none") == [0.5, -0.5, -0.5, 0.5]
    assert group_advantages([0.7, 0.7, 0.7]) == [0.0, 0.0, 0.0]  # no signal


def _traj(group, idx, success, reward, attempts_per_step=((True,),)):
    steps = []
    for t, oks in enumerate(attempts_per_step):
        steps.append({"t": t, "attempts": [
            {"prompt_token_ids": [10, 11, t], "token_ids": [20 + j, 99], "logprobs": [-0.1, -0.2],
             "parse_ok": ok} for j, ok in enumerate(oks)]})
    return {"meta": {"group_id": group, "rollout_idx": idx},
            "steps": steps, "summary": {"success": success, "total_reward": reward}}


def test_assign_advantages_is_per_group():
    trajs = [_traj("a", 0, True, 0.9), _traj("a", 1, False, 0.0),
             _traj("b", 0, True, 0.5), _traj("b", 1, True, 0.5)]
    advs, stats = assign_advantages(trajs)
    assert advs[0] == pytest.approx(1.0) and advs[1] == pytest.approx(-1.0)
    assert advs[2:] == [0.0, 0.0]
    assert stats["n_groups"] == 2 and stats["n_zero_signal_groups"] == 1
    advs_s, _ = assign_advantages(trajs, reward_source="success")
    assert advs_s[2:] == [0.0, 0.0] and advs_s[0] > 0 > advs_s[1]


def test_build_samples_attempts_and_zero_advantage():
    trajs = [_traj("a", 0, True, 1.0, attempts_per_step=[(False, True), (True,)]),
             _traj("a", 1, False, 0.0)]
    samples = build_samples(trajs, [1.0, 0.0], invalid_attempts="episode_advantage")
    assert len(samples) == 3  # 2 attempts at step 0 + 1 at step 1; zero-advantage traj dropped
    assert [(s.t, s.attempt, s.parse_ok) for s in samples] == [(0, 0, False), (0, 1, True), (1, 0, True)]
    assert samples[0].completion_token_ids == [20, 99] and samples[0].old_logprobs == [-0.1, -0.2]
    assert len(build_samples(trajs, [1.0, 0.0], invalid_attempts="drop")) == 2
    assert len(build_samples(trajs, [1.0, 0.0], invalid_attempts="episode_advantage",
                             drop_zero_advantage=False)) == 4


def test_invalid_attempts_drop():
    # successful episode: the malformed output at step 0 is not trained; the valid retry right after it is
    trajs = [_traj("a", 0, True, 1.0, attempts_per_step=[(False, True), (True,)]),
             _traj("a", 1, False, 0.0, attempts_per_step=[(False, True)])]
    samples = build_samples(trajs, [1.0, -1.0], invalid_attempts="drop")
    assert all(s.parse_ok for s in samples)
    assert [(s.rollout_idx, s.t, s.attempt) for s in samples] == [(0, 0, 1), (0, 1, 0), (1, 0, 1)]


def test_invalid_attempts_are_penalized_by_default():
    # a malformed output is pushed DOWN whatever the episode did: in a successful episode (where
    # episode_advantage would reinforce it), in a failed one, and in a step whose own advantage is 0
    trajs = [_traj("a", 0, True, 1.0, attempts_per_step=[(False, True), (True,)]),
             _traj("a", 1, False, 0.0, attempts_per_step=[(False, True)]),
             _traj("a", 2, False, 0.0, attempts_per_step=[(False, True)])]
    samples = build_samples(trajs, [1.0, -1.0, 0.0])
    got = [(s.rollout_idx, s.t, s.attempt, s.advantage) for s in samples]
    assert got == [(0, 0, 0, -1.0), (0, 0, 1, 1.0), (0, 1, 0, 1.0),
                   (1, 0, 0, -1.0), (1, 0, 1, -1.0),
                   (2, 0, 0, -1.0)]  # the valid retry of the zero-advantage step is still skipped
    assert [s.advantage for s in build_samples(trajs[:1], [1.0], invalid_penalty=0.5)][0] == -0.5
    assert TC.GRPOConfig().invalid_attempts == "penalize" and TC.GRPOConfig().invalid_penalty == 1.0
    with pytest.raises(ConfigError):
        TC.GRPOConfig(invalid_penalty=0.0).validate("x")


def test_build_samples_rejects_trajectories_without_tokens():
    t = _traj("a", 0, True, 1.0)
    t["steps"][0]["attempts"][0]["token_ids"] = None  # e.g. RandomPolicy output
    with pytest.raises(ValueError):
        build_samples([t], [1.0])


# ---------------------------------------------------------------- config (experiments/pickupdist_7b_grpo.json)
def _load(path):
    import sys
    sys.path.insert(0, str(ROOT / "slurms"))
    import resolve
    return resolve.load(path)


def test_example_config_validates():
    _, task, runs = _load(ROOT / "experiments" / "pickupdist_7b_grpo.json")
    assert task == "training" and [r["name"] for r in runs] == ["distance", "semantic", "distance_seed1", "semantic_seed1"]
    for r in runs:
        model, env, grpo, slurm = r["model"], r["env"], r["grpo"], r["slurm"]
        assert grpo.shaping == r["name"].split("_")[0] and grpo.advantage_mode == "gigpo" and env.obs_format == "full_text"
        assert model.id == "Qwen/Qwen2.5-7B-Instruct" and slurm.cluster == "styx" and slurm.mem is None
        assert r["seed"] == (1 if r["name"].endswith("seed1") else 0)
        assert 0 in grpo.checkpoints() and grpo.iterations in grpo.checkpoints()
        assert grpo.invalid_attempts == "penalize" and env.answer_example == "move_forward"


def test_runs_differ_only_in_shaping_and_seed():
    from dataclasses import asdict
    _, _, runs = _load(ROOT / "experiments" / "pickupdist_7b_grpo.json")
    flat = []
    for r in runs:
        g = asdict(r["grpo"])
        g.pop("shaping"), g.pop("shaping_coef")
        flat.append((asdict(r["model"]), asdict(r["env"]), g, asdict(r["slurm"])))
    assert all(f == flat[0] for f in flat)


@pytest.mark.parametrize("grpo,needle", [
    ({"temperature": 0.7}, "temperature and top_p"),
    ({"k": 1}, "k must be >= 2"),
    ({"eval_seeds": "100000-100001"}, "overlap"),
    ({"clip_epsilon": 0.2}, "unknown key"),
])
def test_bad_configs_rejected(tmp_path, grpo, needle):
    cfg = json.loads((ROOT / "experiments" / "pickupdist_7b_grpo.json").read_text())
    cfg["grpo"].update(grpo)
    p = tmp_path / "c.json"
    p.write_text(json.dumps(cfg))
    with pytest.raises(ConfigError, match=needle):
        _load(p)


# ---------------------------------------------------------------- loss / batching (torch)
def test_collate_left_pads_and_aligns_completions():
    torch = pytest.importorskip("torch")
    from training.loss import collate
    from training.samples import StepSample

    def s(p, c):
        return StepSample(p, c, 1.0, None, [-1.0] * len(c), "g", 0, 0, 0, True)

    b = collate([s([1, 2, 3], [4, 5]), s([6], [7, 8, 9])], pad_id=0)
    assert b["input_ids"].tolist() == [[1, 2, 3, 4, 5], [0, 6, 7, 8, 9]]
    assert b["attention_mask"].tolist() == [[1, 1, 1, 1, 1], [0, 1, 1, 1, 1]]
    assert b["position_ids"].tolist() == [[0, 1, 2, 3, 4], [0, 0, 1, 2, 3]]
    assert b["completion_mask"].tolist() == [[0, 1, 1], [1, 1, 1]]
    assert b["input_ids"][:, -3:].tolist() == [[3, 4, 5], [7, 8, 9]]  # targets of the kept logits
    assert b["old_logprobs"].tolist() == [[0, -1, -1], [-1, -1, -1]]


def test_grpo_loss_values():
    torch = pytest.importorskip("torch")
    from training.loss import grpo_loss

    lp = torch.zeros(2, 3)
    mask = torch.ones(2, 3)
    # ratio 1: loss = -mean token advantage
    loss, st = grpo_loss(lp, lp.clone(), torch.tensor([2.0, 0.0]), mask, clip_eps=0.2)
    assert loss.item() == pytest.approx(-1.0) and st["clip_frac"] == 0.0
    # ratio 2: positive advantage is clipped at 1.2, negative advantage is not
    old = lp - math.log(2.0)
    pos, _ = grpo_loss(lp, old, torch.tensor([1.0, 1.0]), mask, clip_eps=0.2)
    neg, _ = grpo_loss(lp, old, torch.tensor([-1.0, -1.0]), mask, clip_eps=0.2)
    assert pos.item() == pytest.approx(-1.2) and neg.item() == pytest.approx(2.0)
    # KL to an identical reference is 0
    _, st = grpo_loss(lp, lp.clone(), torch.tensor([1.0, 1.0]), mask, 0.2, ref_logprobs=lp.clone(), kl_coef=0.1)
    assert st["kl_mean"] == pytest.approx(0.0)
