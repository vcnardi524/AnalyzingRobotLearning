import numpy as np
import pytest

pytest.importorskip("scipy")


def test_run_permutation():
    from analysis.full.reward_conflict import perm

    d, p = perm([1.0, 1.1, 1.2, 1.3, 1.4], [0.0, 0.1, 0.2, 0.3, 0.4])
    assert d == pytest.approx(1.0) and p == pytest.approx(2 / 252)
    assert perm([1, 2, 3], [1, 2, 3])[1] == 1.0


def test_gap_finds_planted_groups_and_corrects_over_layers():
    from analysis.full.residual_geometry import gaps

    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.01, (10, 10))
    noise = noise + noise.T
    g = np.arange(10) < 5
    planted = 0.5 + 0.3 * (g[:, None] == g[None]) + noise
    r = gaps({24: planted, 13: 0.5 + noise})
    assert r[24]["gap"] == pytest.approx(0.3, abs=0.03)
    assert r[24]["p"] == pytest.approx(2 / 252)  # a split and its mirror image give the same gap
    assert r[13]["p_layers"] >= r[13]["p"]


def test_rescoring_matches_the_training_rewards():
    import analysis.full.state as S
    from analysis.full.reward_signal import rescore
    from training.rewards import ShapedEnv

    acts = [2, 0, 2, 1, 2, 3, 2, 4, 0]
    e = {"meta": {"env_seed": 7}, "steps": [{"action_id": a} for a in acts] + [{"action_id": None}]}
    r, d, s = rescore(e, S)
    for kind, got in (("distance", d), ("semantic", s)):
        env = ShapedEnv(S.ENV_ID, kind, coef=1.0, full_obs=True)
        env.reset(7)
        assert got == [env.step(a).info["shaping"] for a in acts] + [0.0]
    assert len(r) == len(e["steps"])


def test_hint_conflict_edits_one_fact_at_a_time():
    from analysis.full.hint_conflict import edit, swap_sides

    u = "Mission: x\n- red ball at column 2, row 5 (1 step ahead, 2 steps to your left)\n- red key at column 1, row 1 (3 steps to your right)"
    v = edit(u, "- red ball at column 2, row 5 (", swap_sides)
    assert v == u.replace("2 steps to your left", "2 steps to your right")
