"""CPU tests for the fully observed PickupDist setup: full_grid encoder, no-history prompt, reward
shaping, GiGPO advantages, batched run_groups and the training launcher's safety checks."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from environments.minigrid_wrapper import MiniGridEnv
from environments.observation_encoder import encode, grid_legend
from evaluation.run_episode import EpisodeConfig, run_group, run_groups
from policy.action_parser import ACTION_NAMES
from policy.llm import RandomPolicy, ScriptedPolicy
from policy.prompt import build_messages
from training.advantages import gigpo_advantages, returns_to_go
from training.rewards import ShapedEnv

ENV = "BabyAI-PickupDist-v0"
ROOT = Path(__file__).resolve().parent.parent
L, R, F, P, D = (ACTION_NAMES[a] for a in ("TURN_LEFT", "TURN_RIGHT", "MOVE_FORWARD", "PICKUP", "DROP"))
FULL = dict(obs_format="full_grid", history_format="none")


# ---------------------------------------------------------------- full observation
def test_full_grid_equals_true_map():
    """Every cell of the full_grid text equals MiniGrid's pprint_grid of the true state."""
    rng = np.random.default_rng(0)
    for seed in range(20):
        env = MiniGridEnv(ENV, full_obs=True)
        obs = env.reset(seed)
        for _ in range(15):
            u = env._env.unwrapped
            truth = u.pprint_grid().split("\n")
            ours = encode(obs, "full_grid").split("\n")
            assert ours[:u.height] == truth[:u.height], (seed, ours, truth)
            assert ours[u.height] == f"You are facing: {['east', 'south', 'west', 'north'][u.agent_dir]}"
            res = env.step(int(rng.choice([L, R, F, P])))
            if res.terminated or res.truncated:
                break
            obs = res.obs


def test_full_grid_codes_in_legend_and_carrying():
    legend = grid_legend()
    env = MiniGridEnv(ENV, full_obs=True)
    rng = np.random.default_rng(1)
    for seed in range(10):
        obs = env.reset(seed)
        for _ in range(30):
            for row in encode(obs, "full_grid").split("\n")[:7]:
                assert all(row[i:i + 2] in legend for i in range(0, len(row), 2))
            res = env.step(int(rng.choice([L, R, F, P, D])))
            if res.terminated or res.truncated:
                break
            obs = res.obs
            assert obs.carrying == (None if env._env.unwrapped.carrying is None else
                                    f"{env._env.unwrapped.carrying.color} {env._env.unwrapped.carrying.type}")


def test_no_history_prompt():
    obs = MiniGridEnv(ENV, full_obs=True).reset(0)
    sys_msg, user = (m["content"] for m in build_messages(obs.mission, encode(obs, "full_grid"), [("x", "TURN_LEFT")],
                                                          1, ("TURN_LEFT",), False, **FULL))
    assert user == f"Mission: {obs.mission}\n\nCurrent map (north is up):\n{encode(obs, 'full_grid')}"
    assert "You see the whole room" in sys_msg and "7x7 area" not in sys_msg
    assert "Each turn you get a mission and a map of the whole room." in sys_msg


def test_partial_prompts_unchanged_by_v5():
    """The v5 changes must not alter the grid/pairs prompt (v4) the baseline used."""
    obs = MiniGridEnv("BabyAI-GoToRedBallNoDists-v0").reset(0)
    sys_msg = build_messages(obs.mission, encode(obs), [], 0, ("MOVE_FORWARD",), False)[0]["content"]
    assert sys_msg.startswith(
        "You are an agent in a 2D grid world. Each turn you get a mission, a map of what you currently see, "
        "and your last few steps (what you saw at each step and the action you took). You only see a 7x7 area: "
        "up to 6 cells ahead of you and up to 3 cells to each side. You cannot see behind you or through walls. "
        'To "go to" an object, you must end up in the cell next to it while facing it.\n')


# ---------------------------------------------------------------- reward shaping
def _greedy_to_target(env, seed):
    """Follow the BFS distance downhill (checked by replaying on a fresh env), then PICKUP."""
    hist, out = [], []
    for _ in range(60):
        d = env.ready_distance()
        if d == 0:
            out.append(env.step(P))
            return out
        best = None
        for a in (F, L, R):
            sim = ShapedEnv(ENV, "none")
            sim.reset(seed)
            for past in hist:
                sim.step(past)
            sim.step(a)
            nd = sim.ready_distance()
            if nd is not None and nd < d:
                best = a
                break
        assert best is not None, "BFS distance should always have a decreasing action"
        hist.append(best)
        out.append(env.step(best))
    raise AssertionError("did not reach target")


@pytest.mark.parametrize("seed", range(8))
def test_distance_shaping_telescopes_on_optimal_path(seed):
    env = ShapedEnv(ENV, "distance", coef=1.0)
    env.reset(seed)
    d0 = env.ready_distance()
    results = _greedy_to_target(env, seed)
    assert len(results) == d0 + 1  # BFS distance is exact: d0 moves/turns + PICKUP
    assert results[-1].terminated and results[-1].reward > 0
    # potential-based: shaping sums to Phi(end) - Phi(start) = 0 - (-1) = 1, every step +1/d0 or so
    assert sum(r.info["shaping"] for r in results) == pytest.approx(1.0)
    assert all(r.info["shaping"] > 0 for r in results[:-1]) or d0 == 0


def test_distance_shaping_penalises_moving_away():
    env = ShapedEnv(ENV, "distance", coef=1.0)
    env.reset(0)
    d = env.ready_distance()
    r1 = env.step(L)
    r2 = env.step(L)  # turning around twice: the two steps cannot both make progress
    assert r1.info["shaping"] + r2.info["shaping"] <= 1.0 / env._d0 + 1e-9
    # potential-based: the sum telescopes to (d_start - d_now) / d0
    assert r1.info["shaping"] + r2.info["shaping"] == pytest.approx((d - env.ready_distance()) / env._d0)


def test_semantic_events():
    # find a seed + action sequence where the agent faces and picks up a wrong object
    for seed in range(200):
        env = ShapedEnv(ENV, "semantic")
        env.reset(seed)
        u = env.u
        front = env._front_obj()
        # rotate up to 3 times looking for a NON-target object directly in front
        for _ in range(4):
            front = env._front_obj()
            if front is not None and env.match(front) != "full":
                break
            res = env.step(L)
        else:
            continue
        if front is None or env.match(front) == "full":
            continue
        kind = env.match(front)
        res = env.step(P)
        assert not res.terminated and u.carrying is front
        from training.rewards import WRONG_PICKUP, DROP_WRONG
        assert res.info["terms"]["wrong_pickup"] == WRONG_PICKUP[kind]
        res = env.step(D)
        assert res.info["terms"].get("drop_wrong") == DROP_WRONG
        return
    pytest.skip("no seed with a distractor reachable by turning in place")


def test_semantic_face_bonus_paid_once():
    env = ShapedEnv(ENV, "semantic")
    env.reset(3)
    faces = []
    for _ in range(8):  # spin twice
        faces.append(env.step(L).info["terms"].get("face"))
    first, second = faces[:4], faces[4:]
    assert all(f is None for f in second)  # second lap: everything was already faced


def test_shaping_none_has_no_info():
    env = ShapedEnv(ENV, "none")
    env.reset(0)
    assert env.step(L).info == {}


# ---------------------------------------------------------------- advantages
def _traj(gid, idx, steps):
    return {"meta": {"group_id": gid, "rollout_idx": idx},
            "steps": [{"obs_text": o, "reward": r, "info": {"shaping": sh}} for o, r, sh in steps],
            "summary": {"success": any(r > 0 for _, r, _ in steps), "total_reward": sum(r for _, r, _ in steps)}}


def test_returns_to_go():
    assert returns_to_go([0, 0, 1], 0.5) == [0.25, 0.5, 1.0]


def test_gigpo_step_level_credit():
    # both rollouts start in state A; from A one goes to B (good), the other to C (bad)
    good = _traj("g", 0, [("A", 0.0, 0.1), ("B", 1.0, 0.0)])
    bad = _traj("g", 1, [("A", 0.0, -0.1), ("C", 0.0, 0.0)])
    adv, st = gigpo_advantages([good, bad], gamma=1.0, step_weight=1.0)
    # episode level: returns 1.1 vs -0.1 -> +1 / -1; step level at A: rtg 1.1 vs -0.1 -> +1 / -1;
    # B and C are visited once -> step advantage 0
    assert adv[0] == pytest.approx([2.0, 1.0]) and adv[1] == pytest.approx([-2.0, -1.0])
    assert st["frac_steps_with_anchor_group"] == pytest.approx(0.5)


def test_gigpo_groups_do_not_mix():
    a = _traj("g1", 0, [("A", 1.0, 0.0)])
    b = _traj("g2", 0, [("A", 0.0, 0.0)])  # same state text, different group: no anchor group
    adv, st = gigpo_advantages([a, b])
    assert adv == [[0.0], [0.0]] and st["n_zero_signal_groups"] == 2


# ---------------------------------------------------------------- batched rollouts
def _cfg():
    return EpisodeConfig(max_steps=12, allowed_actions=("TURN_LEFT", "TURN_RIGHT", "MOVE_FORWARD", "PICKUP"), **FULL)


def test_run_groups_matches_run_group():
    pol = RandomPolicy(("TURN_LEFT", "TURN_RIGHT", "MOVE_FORWARD", "PICKUP"))
    make = lambda: MiniGridEnv(ENV, full_obs=True)  # noqa: E731
    together = run_groups(make, pol, [(3, "a", 100), (5, "b", 200)], k=3, cfg=_cfg())
    alone = run_group(make, pol, 3, 3, _cfg(), 100, "a") + run_group(make, pol, 5, 3, _cfg(), 200, "b")
    strip = lambda ts: [(t["meta"]["group_id"], [(s["obs_text"], s["action_name"]) for s in t["steps"]]) for t in ts]  # noqa: E731
    assert strip(together) == strip(alone)


def test_shaping_is_logged_in_trajectories():
    pol = ScriptedPolicy(lambda req: '{"action": "MOVE_FORWARD"}')
    trajs = run_groups(lambda: ShapedEnv(ENV, "distance", 0.5), pol, [(0, "g", 0)], k=1, cfg=_cfg())
    assert all("shaping" in s["info"] for s in trajs[0]["steps"])
    json.dumps(trajs)  # still serialisable


# ---------------------------------------------------------------- launcher safety checks (slurms/resolve.py)
GRPO_EXP = ROOT / "experiments" / "pickupdist_7b_grpo.json"


def _resolve(cfg, tmp_path, *args, ok=True):
    p = tmp_path / "c.json"
    p.write_text(json.dumps(cfg))
    r = subprocess.run(["python3", "-I", str(ROOT / "slurms" / "resolve.py"), str(p), *(args or ("--jobs",))],
                       capture_output=True, text=True)
    assert (r.returncode == 0) == ok, r.stderr
    return r.stdout if ok else r.stderr


def _base_cfg():
    return json.loads(GRPO_EXP.read_text())


def test_real_configs_resolve():
    for exp in (GRPO_EXP, ROOT / "experiments" / "tests" / "pickupdist_7b_grpo_pilot.json"):
        cfg = json.loads(exp.read_text())
        for j in range(len(cfg["runs"])):
            r = subprocess.run(["python3", "-I", str(ROOT / "slurms" / "resolve.py"), str(exp), "--job", str(j)],
                               capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
            assert "GPU_TYPE=h200-3g.71gb" in r.stdout and "MIN_GPU_GB=63" in r.stdout and "CLUSTER=styx" in r.stdout


@pytest.mark.parametrize("change,needle", [
    ({"mem": "48G"}, "mem must be null"),
    ({"gpu_type": None}, "gpu_type must name"),
    ({"gpus": 2}, "gpus must be 1"),
    ({"time": "0:10:00"}, "slurm.time must be longer"),
    ({"partition": "gpu"}, "is not on styx"),
])
def test_resolve_refuses_unsafe_training_slurm(tmp_path, change, needle):
    cfg = _base_cfg()
    cfg["slurm"].update(change)
    assert needle in _resolve(cfg, tmp_path, ok=False)


def test_training_time_budget_in_spec(tmp_path):
    cfg = _base_cfg()
    cfg["slurm"]["time"] = "1-02:00:00"
    spec = json.loads(_resolve(cfg, tmp_path, "--job-spec", "0", str(tmp_path / "results")))
    assert spec["task"] == "training" and spec["runs"][0]["time_budget_h"] == 25.5


def test_gigpo_needs_full_obs_but_allows_history(tmp_path):
    cfg = _base_cfg()
    cfg["env"]["obs_format"] = "text"  # a partial view is not the state: GiGPO's grouping would be wrong
    assert "gigpo needs a full observation" in _resolve(cfg, tmp_path, ok=False)
    cfg = _base_cfg()
    cfg["env"]["history_format"] = "actions"  # full view + action history: steps are grouped by the state alone
    _resolve(cfg, tmp_path)


def test_small_model_experiments_resolve_on_pod(tmp_path):
    for tag in ("1p5b", "3b"):
        path = ROOT / "experiments" / f"pickupdist_{tag}_grpo.json"
        cfg = json.loads(path.read_text())
        runs = [json.loads(_resolve(cfg, tmp_path, "--job-spec", str(j), str(tmp_path / "r")))["runs"][0]
                for j in range(len(cfg["runs"]))]
        assert len(runs) == 9 and sorted({r["seed"] for r in runs}) == [0, 1, 2]
        full = [r for r in runs if r["name"].startswith("full_")]
        partial = [r for r in runs if r["name"].startswith("partial_")]
        assert {r["grpo"]["shaping"] for r in full} == {"distance", "semantic"} and len(full) == 6
        assert all(r["env"]["obs_format"] == "full_text" and r["env"]["history_format"] == "none"
                   and r["grpo"]["advantage_mode"] == "gigpo" for r in full)
        assert all(r["env"]["obs_format"] == "text" and r["env"]["history_format"] == "pairs"
                   and r["env"]["history_len"] == 16 and r["grpo"]["advantage_mode"] == "episode"
                   and r["grpo"]["shaping"] == "distance" for r in partial) and len(partial) == 3
        assert all(r["model"]["dtype"] == "float16" for r in runs)
        assert "CLUSTER=pod" in _resolve(cfg, tmp_path, "--job", "0")


def test_shaping_works_with_partial_view():
    pol = ScriptedPolicy(lambda req: '{"action": "MOVE_FORWARD"}')
    cfg = EpisodeConfig(max_steps=6, allowed_actions=("TURN_LEFT", "TURN_RIGHT", "MOVE_FORWARD", "PICKUP"),
                        obs_format="text", history_format="pairs")
    trajs = run_groups(lambda: ShapedEnv(ENV, "distance", 0.5, full_obs=False), pol, [(0, "g", 0)], k=1, cfg=cfg)
    assert all("shaping" in s["info"] for s in trajs[0]["steps"])
    assert "You are at column" not in trajs[0]["steps"][0]["obs_text"]  # the policy only sees the partial view


# ---------------------------------------------------------------- full_text observation
def test_full_text_matches_true_state():
    import re
    rng = np.random.default_rng(2)
    for seed in range(20):
        env = MiniGridEnv(ENV, full_obs=True)
        obs = env.reset(seed)
        for _ in range(15):
            u = env._env.unwrapped
            text = encode(obs, "full_text")
            ax, ay = (int(v) for v in u.agent_pos)
            assert text.startswith(f"You are at column {ax}, row {ay}, facing {['east', 'south', 'west', 'north'][u.agent_dir]}.")
            fx, fy = (int(v) for v in u.front_pos)
            front = u.grid.get(fx, fy)
            want = "empty floor" if front is None else ("wall" if front.type == "wall" else f"{front.color} {front.type}")
            assert f"Directly in front of you (column {fx}, row {fy}): {want}" in text
            listed = {(int(c), int(r)): name for name, c, r in re.findall(r"- (\w+ \w+) at column (\d+), row (\d+)", text)}
            truth = {(x, y): f"{o.color} {o.type}" for x in range(u.width) for y in range(u.height)
                     if (o := u.grid.get(x, y)) is not None and o.type != "wall"}
            assert listed == truth
            res = env.step(int(rng.choice([L, R, F, P, D])))
            if res.terminated or res.truncated:
                break
            obs = res.obs


def test_full_text_relative_offsets():
    env = MiniGridEnv(ENV, full_obs=True)
    obs = env.reset(0)  # agent at column 5, row 4 facing west; yellow ball at column 3, row 1
    text = encode(obs, "full_text")
    assert "- yellow ball at column 3, row 1 (2 steps ahead, 3 steps to your right)" in text


def test_full_text_prompt():
    obs = MiniGridEnv(ENV, full_obs=True).reset(0)
    sys_msg, user = (m["content"] for m in build_messages(obs.mission, encode(obs, "full_text"), [], 0,
                                                          ("TURN_LEFT",), False, obs_format="full_text",
                                                          history_format="none"))
    assert "Each turn you get a mission and a description of the whole room." in sys_msg
    assert "You see the whole room" in sys_msg and '"AR"' not in sys_msg  # no grid legend
    assert user == f"Mission: {obs.mission}\n\nCurrent state (north is up):\n{encode(obs, 'full_text')}"
