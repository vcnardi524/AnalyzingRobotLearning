"""CPU tests for curriculum training (training/curriculum.py), the capped update (cap_samples) and the
sparse-reward guard in training/rewards.py. No model, no GPU; torch / minigrid tests skip if missing."""

import json
import random
import sys
from pathlib import Path

import pytest

from runner.config import ConfigError
from training import curriculum as CU
from training.samples import StepSample, cap_samples

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- stages
def test_level_name():
    assert CU.level_name("BabyAI-GoToLocal-v0") == "GoToLocal"
    assert CU.level_name("MiniGrid-Empty-5x5-v0") == "Empty-5x5"
    assert CU.level_name("BabyAI-UnlockLocal-v12") == "UnlockLocal-v12"  # only a one-digit version is stripped


def test_parse_stages_fills_defaults():
    st = CU.parse_stages([{"id": "BabyAI-GoToLocal-v0"},
                          {"id": "BabyAI-Unlock-v0", "max_steps": 576, "threshold": 0.5, "max_iterations": 60,
                           "seeds_per_iteration": 4}], threshold=0.7, min_iterations=3, max_iterations=40)
    assert [s.index for s in st] == [0, 1] and [s.name for s in st] == ["GoToLocal", "Unlock"]
    assert (st[0].max_steps, st[0].threshold, st[0].min_iterations, st[0].max_iterations,
            st[0].seeds_per_iteration) == (None, 0.7, 3, 40, None)
    assert (st[1].max_steps, st[1].threshold, st[1].max_iterations, st[1].seeds_per_iteration) == (576, 0.5, 60, 4)


@pytest.mark.parametrize("raw,needle", [
    ([{"max_steps": 64}], '"id"'),
    ([{"id": "BabyAI-GoTo-v0", "treshold": 0.5}], "unknown key"),
    ([{"id": "BabyAI-GoTo-v0", "threshold": 1.5}], "threshold"),
    ([{"id": "BabyAI-GoTo-v0", "max_steps": "64"}], "wrong type"),
    ([{"id": "BabyAI-GoTo-v0", "min_iterations": 5, "max_iterations": 4}], "min_iterations"),
    ([{"id": "BabyAI-GoTo-v0"}, {"id": "BabyAI-GoTo-v0"}], "twice"),
])
def test_parse_stages_rejects(raw, needle):
    with pytest.raises(ValueError, match=needle):
        CU.parse_stages(raw, 0.7, 3, 40)


# ---------------------------------------------------------------- the moving-on rule
def _stage(**kw):
    return CU.Stage(**{"index": 0, "id": "BabyAI-GoToLocal-v0", "max_steps": None, "threshold": 0.7,
                       "min_iterations": 3, "max_iterations": 10, "seeds_per_iteration": None, **kw})


def test_stage_event_pass_needs_window_and_min_iterations():
    s = _stage()
    assert CU.stage_event(s, [0.9], 0, 3, 3) is None            # one great iteration is not enough
    assert CU.stage_event(s, [0.9, 0.9], 0, 3, 3) is None
    assert CU.stage_event(s, [0.9, 0.9, 0.9], 0, 3, 3) == "pass"
    assert CU.stage_event(s, [0.2, 0.7, 0.7, 0.7], 0, 3, 3) == "pass"   # only the last 3 count
    assert CU.stage_event(s, [0.9, 0.9, 0.2], 0, 3, 3) is None          # mean 0.667 < 0.7
    assert CU.stage_event(s, [0.9, 0.8, 0.4], 0, 3, 3) == "pass"        # mean exactly 0.7 passes
    assert CU.stage_event(_stage(min_iterations=5), [0.9] * 4, 0, 3, 3) is None


def test_stage_event_stall():
    s = _stage(max_iterations=4)
    assert CU.stage_event(s, [0.1] * 3, 0, 3, 3) is None
    assert CU.stage_event(s, [0.1] * 4, 0, 3, 3) == "stall"
    assert CU.stage_event(s, [0.9] * 4, 0, 3, 3) == "pass"              # passing wins on the last iteration
    assert CU.stage_event(_stage(), [0.0] * 3, 3, 3, 3) == "stall"      # 3 iterations with nothing to train on
    assert CU.stage_event(_stage(), [0.0] * 3, 3, 3, 0) is None         # max_no_signal_iterations 0 = never


def _rec(it, stage, success, event=None, streak=0):
    return {"iteration": it, "curriculum": {"stage": stage, "success": success, "no_signal_streak": streak,
                                            "event": event}}


def test_resume_state_replays_records():
    records = [{"iteration": 0, "eval": {}},
               _rec(1, 0, 0.5), _rec(2, 0, 0.8), _rec(3, 0, 0.9, "pass"),
               _rec(4, 1, 0.1), _rec(5, 1, 0.0, streak=1)]
    st = CU.resume_state(records, n_stages=3, on_stall="advance")
    assert (st.stage, st.start_iteration, st.successes, st.no_signal_streak, st.finished) == (1, 4, [0.1, 0.0], 1, False)
    assert CU.stage_iteration(st, 6) == 3
    # a stall advances...
    st = CU.resume_state(records + [_rec(6, 1, 0.0, "stall", 2)], 3, "advance")
    assert (st.stage, st.start_iteration, st.successes, st.finished) == (2, 7, [], False)
    # ...or ends the run
    assert CU.resume_state(records + [_rec(6, 1, 0.0, "stall", 2)], 3, "stop").finished
    # passing the last stage ends it
    assert CU.resume_state(records + [_rec(6, 1, 0.9, "pass")], 2, "advance").finished
    with pytest.raises(ValueError, match="expected 1"):
        CU.resume_state(records + [_rec(6, 0, 0.5)], 3, "advance")


# ---------------------------------------------------------------- config validation
def _load(path):
    sys.path.insert(0, str(ROOT / "slurms"))
    import resolve
    return resolve.load(path)


def _curriculum_experiment(**grpo):
    cfg = json.loads((ROOT / "experiments" / "pickupdist_1p5b_grpo.json").read_text())
    cfg["env"].update({"obs_format": "text", "history_format": "pairs", "history_len": 16,
                       "allowed_actions": cfg["env"]["allowed_actions"] + ["TOGGLE"]})
    cfg["grpo"].update({"advantage_mode": "episode", "reward": "env", "shaping": "none",
                        "curriculum": [{"id": "BabyAI-GoToLocal-v0", "max_steps": 64},
                                       {"id": "BabyAI-UnlockLocal-v0", "max_steps": 576, "seeds_per_iteration": 4}],
                        "eval_envs": [{"id": "BabyAI-Unlock-v0", "max_steps": 576}],
                        "max_update_samples": 3000, **grpo})
    cfg["runs"] = [{"name": "s0", "seed": 0}]
    return cfg


def test_curriculum_config_validates(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps(_curriculum_experiment()))
    _, task, runs = _load(p)
    g = runs[0]["grpo"]
    assert task == "training" and [s.name for s in g.stages()] == ["GoToLocal", "UnlockLocal"]
    assert [e.name for e in g.eval_env_list()] == ["Unlock"] and g.stage_checkpoints() == {1, 2, 4, 8, 16, 32}
    assert g.max_update_samples == 3000 and g.stage_threshold == 0.7 and g.on_stage_stall == "stop"
    assert g.save_rollouts == "latest" and g.episode_files == "slim"


def test_save_rollouts_modes(tmp_path):
    pytest.importorskip("minigrid")
    from training.__main__ import save_rollouts

    traj = {"meta": {"group_id": "g", "rollout_idx": 0}, "steps": [], "summary": {}}
    for mode, expect in (("all", ["iter_0001.jsonl", "iter_0002.jsonl", "iter_0003.jsonl"]),
                         ("latest", ["iter_0003.jsonl"]), ("none", [])):
        d = tmp_path / mode
        (d / "rollouts").mkdir(parents=True)
        for it in (1, 2, 3):
            save_rollouts(str(d), it, [traj], mode)
        assert sorted(p.name for p in (d / "rollouts").iterdir()) == expect
    d = tmp_path / "slim"
    (d / "rollouts").mkdir(parents=True)
    for it in (1, 2):
        save_rollouts(str(d), it, [traj], "latest", "slim")
    assert [p.name for p in (d / "rollouts").iterdir()] == ["iter_0002.jsonl.gz"]


def test_slim_episode_files_roundtrip(tmp_path):
    from evaluation.run_episode import SLIM_DROP, load_episodes, save_episodes

    attempt = {"messages": [{"role": "user", "content": "x" * 500}], "prompt_text": "x" * 500,
               "prompt_token_ids": list(range(300)), "raw_output": '{"action": "TOGGLE"}', "token_ids": [1, 2],
               "logprobs": [-0.1, -0.2], "parse_ok": True, "action_name": "TOGGLE"}
    traj = {"meta": {"group_id": "g", "rollout_idx": 0}, "summary": {"success": False},
            "steps": [{"t": 0, "obs_text": "You are facing: north", "action_name": "TOGGLE",
                       "attempts": [attempt]}]}
    save_episodes(str(tmp_path / "e.jsonl.gz"), [traj], slim=True)
    save_episodes(str(tmp_path / "e.jsonl"), [traj])
    slim, = load_episodes(str(tmp_path / "e.jsonl.gz"))
    full, = load_episodes(str(tmp_path / "e.jsonl"))
    assert full == traj and slim["slim"] is True                        # full is unchanged
    a = slim["steps"][0]["attempts"][0]
    assert not set(SLIM_DROP) & set(a) and a["raw_output"] == attempt["raw_output"] and a["logprobs"] == [-0.1, -0.2]
    assert slim["steps"][0]["obs_text"] == "You are facing: north" and slim["meta"] == traj["meta"]
    assert "prompt_token_ids" in traj["steps"][0]["attempts"][0]       # the in-memory episode is untouched
    assert (tmp_path / "e.jsonl.gz").stat().st_size < (tmp_path / "e.jsonl").stat().st_size / 5


@pytest.mark.parametrize("grpo,needle", [
    ({"shaping": "distance", "reward": "shaped"}, "shaping 'none'"),
    ({"curriculum": [{"id": "BabyAI-GoTo-v0", "treshold": 0.5}]}, "unknown key"),
    ({"curriculum": {"id": "BabyAI-GoTo-v0"}}, "wrong type"),
    ({"stage_checkpoint_schedule": "0,1,2"}, "counts from 1"),
    ({"max_update_samples": 64}, "max_update_samples"),
    ({"on_stage_stall": "skip"}, "on_stage_stall"),
    ({"save_rollouts": "some"}, "save_rollouts"),
    ({"curriculum": [], "eval_envs": [{"id": "BabyAI-Unlock-v0"}]}, "eval_envs is for curriculum"),
])
def test_bad_curriculum_configs_rejected(tmp_path, grpo, needle):
    p = tmp_path / "c.json"
    p.write_text(json.dumps(_curriculum_experiment(**grpo)))
    with pytest.raises(ConfigError, match=needle):
        _load(p)


# ---------------------------------------------------------------- capped update
def _samples(advs):
    return [StepSample([1], [2], a, None, None, f"g{i // 8}", i % 8, i, 0, True) for i, a in enumerate(advs)]


def test_cap_samples_no_cap_or_under_cap():
    s = _samples([1.0, -0.5, -0.5])
    assert cap_samples(s, None)[0] is s and cap_samples(s, 3)[0] is s
    assert all(x.weight == 1.0 for x in s)


def test_cap_samples_keeps_positives_and_reweights_the_rest():
    advs = [2.0] * 10 + [-0.3] * 990
    kept, st = cap_samples(_samples(advs), 100, seed=1)
    pos = [x for x in kept if x.advantage > 0]
    rest = [x for x in kept if x.advantage <= 0]
    assert len(kept) == 100 and len(pos) == 10 and len(rest) == 90
    assert all(x.weight == 1.0 for x in pos) and all(x.weight == pytest.approx(990 / 90) for x in rest)
    assert sum(x.weight for x in rest) == pytest.approx(990)          # the pool's total weight is preserved
    assert st["capped"] and st["n_available"] == 1000 and st["n_other_kept"] == 90
    again, _ = cap_samples(_samples(advs), 100, seed=1)
    assert [(x.group_id, x.rollout_idx, x.t) for x in again] == [(x.group_id, x.rollout_idx, x.t) for x in kept]


def test_cap_samples_many_positives_still_keep_negatives():
    kept, st = cap_samples(_samples([1.0] * 500 + [-1.0] * 500), 100, seed=0)
    assert st["n_positive_kept"] == 50 and st["n_other_kept"] == 50   # half the cap each
    kept, st = cap_samples(_samples([1.0] * 500 + [-1.0] * 10), 100, seed=0)
    assert st["n_positive_kept"] == 90 and st["n_other_kept"] == 10   # few negatives: all kept


def test_cap_samples_is_unbiased():
    # E[sum over kept of weight * advantage] = sum over all of advantage (the update's signal, on average)
    rng = random.Random(0)
    advs = [rng.choice([1.5, 0.4]) for _ in range(30)] + [-rng.random() for _ in range(470)]
    target = sum(advs)
    est = [sum(x.weight * x.advantage for x in cap_samples(_samples(advs), 120, seed=k)[0]) for k in range(400)]
    assert sum(est) / len(est) == pytest.approx(target, rel=0.02)


def test_weighted_loss_equals_duplicated_samples():
    torch = pytest.importorskip("torch")
    from training.loss import grpo_loss

    lp = torch.tensor([[-0.5, -1.0], [-0.2, -0.3]])
    old = lp - 0.05
    adv, mask = torch.tensor([1.0, -0.5]), torch.ones(2, 2)
    for agg in ("token_mean", "sequence_mean"):
        w, _ = grpo_loss(lp, old, adv, mask, 0.2, aggregation=agg, weights=torch.tensor([1.0, 3.0]))
        dup, _ = grpo_loss(torch.cat([lp, lp[1:].repeat(2, 1)]), torch.cat([old, old[1:].repeat(2, 1)]),
                           torch.tensor([1.0, -0.5, -0.5, -0.5]), torch.ones(4, 2), 0.2, aggregation=agg)
        assert w.item() == pytest.approx(dup.item())
        unweighted, _ = grpo_loss(lp, old, adv, mask, 0.2, aggregation=agg)
        ones, _ = grpo_loss(lp, old, adv, mask, 0.2, aggregation=agg, weights=torch.ones(2))
        assert unweighted.item() == pytest.approx(ones.item())


# ---------------------------------------------------------------- sparse reward on any level
def test_shaped_env_without_shaping_runs_levels_without_a_single_target():
    pytest.importorskip("minigrid")
    from training.rewards import ShapedEnv

    for env_id in ("BabyAI-PutNextLocal-v0", "BabyAI-UnlockLocal-v0"):
        env = ShapedEnv(env_id, "none", full_obs=False)
        env.reset(seed=3)
        res = env.step(0)
        assert res.info == {} and res.reward == 0.0
        env.close()
