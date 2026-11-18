"""CPU-only tests for the baseline plumbing (no LLM needed)."""

import json

import numpy as np
import pytest

from environments.minigrid_wrapper import MiniGridEnv
from environments.observation_encoder import encode, encode_grid, grid_legend
from policy.prompt import build_messages
from evaluation.metrics import compute_metrics
from evaluation.run_episode import EpisodeConfig, load_episodes, run_episode, run_group, save_episodes
from policy.action_parser import ACTION_NAMES, parse
from policy.llm import RandomPolicy, ScriptedPolicy

ENV_ID = "BabyAI-GoToRedBallNoDists-v0"


def factory():
    return MiniGridEnv(ENV_ID)


def always(text):
    return ScriptedPolicy(lambda req: text)


# ---------------------------------------------------------------- encoder
@pytest.mark.parametrize("fmt", ["grid", "text"])
def test_encoder_is_deterministic_for_same_seed(fmt):
    a, b = factory(), factory()
    assert encode(a.reset(5), fmt) == encode(b.reset(5), fmt)
    for _ in range(5):
        assert encode(a.step(ACTION_NAMES["TURN_LEFT"]).obs, fmt) == encode(b.step(ACTION_NAMES["TURN_LEFT"]).obs, fmt)


def test_grid_encoder_seed0_exact():
    # seed 0: agent at (6,5) facing west; north-up crop of the true map, row 8 is outside the grid
    assert encode_grid(factory().reset(0)) == "\n".join([
        "WG  AR        ",
        "WG            ",
        "WG            ",
        "WG          <<",
        "WG            ",
        "WGWGWGWGWGWGWG",
        "..............",
        "You are facing: west",
        "You are carrying: nothing",
    ])


def test_grid_encoder_matches_true_map_everywhere():
    """Every visible cell of the north-up view equals the true map (pprint_grid) at that world position."""
    rng = np.random.default_rng(0)
    checked = 0
    for seed in range(30):
        env = factory()
        obs = env.reset(seed)
        for _ in range(15):
            u = env._env.unwrapped
            truth = [[row[i:i + 2] for i in range(0, len(row), 2)] for row in u.pprint_grid().split("\n")]
            view = [[row[i:i + 2] for i in range(0, len(row), 2)] for row in encode_grid(obs).split("\n")[:7]]
            ar, ac = next((r, c) for r, row in enumerate(view) for c, v in enumerate(row) if v in ("^^", ">>", "VV", "<<"))
            ax, ay = (int(v) for v in u.agent_pos)
            for r, row in enumerate(view):
                for c, v in enumerate(row):
                    if v == "..":
                        continue
                    wx, wy = ax + c - ac, ay + r - ar
                    assert 0 <= wx < u.width and 0 <= wy < u.height
                    assert truth[wy][wx] == v, (seed, r, c, v, truth[wy][wx])
                    checked += 1
            res = env.step(int(rng.choice([0, 1, 2])))
            if res.terminated or res.truncated:
                break
            obs = res.obs
    assert checked > 1000


def test_grid_legend_covers_every_code_seen():
    legend = grid_legend()
    assert all(len(code) == 2 for code in legend)
    for env_id in (ENV_ID, "BabyAI-GoToObj-v0", "BabyAI-GoToLocal-v0", "BabyAI-OpenDoor-v0"):
        rng = np.random.default_rng(0)
        for seed in range(10):
            env = MiniGridEnv(env_id)
            obs = env.reset(seed)
            for _ in range(20):
                for row in encode_grid(obs).split("\n")[:7]:
                    for i in range(0, len(row), 2):
                        assert row[i:i + 2] in legend, (env_id, seed, row[i:i + 2])
                res = env.step(int(rng.choice([0, 1, 2, 5])))
                if res.terminated or res.truncated:
                    break
                obs = res.obs


def test_system_prompt_contains_legend_only_for_grid():
    obs = factory().reset(0)
    grid_sys = build_messages(obs.mission, encode(obs), [], 0, ("MOVE_FORWARD",), False)[0]["content"]
    text_sys = build_messages(obs.mission, encode(obs, "text"), [], 0, ("MOVE_FORWARD",), False,
                              obs_format="text")[0]["content"]
    assert '"AR": "red ball"' in grid_sys and '"  ": "empty floor"' in grid_sys
    assert '"AR"' not in text_sys


def test_text_encoder_matches_true_grid_seed0():
    # seed 0: agent at (6,5) facing west, red ball at (2,2) -> 4 ahead, 3 to the right
    text = encode(factory().reset(0), "text")
    assert "You are facing: west" in text
    assert "- red ball: 4 steps ahead, 3 steps to your right" in text
    assert "Nearest wall: ahead 6 steps, left 2 steps, right not visible" in text


def test_agent_obs_has_only_agent_visible_fields():
    obs = factory().reset(0)
    assert set(vars(obs)) == {"image", "direction", "mission", "carrying"}
    assert obs.carrying is None  # partial view: carried object is drawn in the agent's cell instead
    assert obs.image.shape == (7, 7, 3) and obs.image.dtype == np.uint8


# ---------------------------------------------------------------- parser
@pytest.mark.parametrize("text,name", [
    ('{"action": "MOVE_FORWARD"}', "MOVE_FORWARD"),
    ('  {"action":"turn_left"} ', "TURN_LEFT"),
    ('```json\n{"action": "TURN_RIGHT"}\n```', "TURN_RIGHT"),
    ('<think>ball is ahead {"action": "TURN_LEFT"}</think>\n{"action": "MOVE_FORWARD"}', "MOVE_FORWARD"),
])
def test_parser_accepts(text, name):
    r = parse(text)
    assert r.ok and r.action_name == name and r.action_id == ACTION_NAMES[name]


@pytest.mark.parametrize("text,error", [
    ("MOVE_FORWARD", "no_json"),
    ('{"action": MOVE_FORWARD}', "bad_json"),
    ('{"move": "MOVE_FORWARD"}', "missing_key"),
    ('{"action": "JUMP"}', "unknown_action"),
    ("<think>the ball is ahead so I will", "no_json"),  # ran out of tokens mid-thought
])
def test_parser_rejects(text, error):
    r = parse(text)
    assert not r.ok and r.error == error


def test_parser_disallowed_action():
    r = parse('{"action": "PICKUP"}', allowed=("TURN_LEFT", "TURN_RIGHT", "MOVE_FORWARD"))
    assert not r.ok and r.error == "disallowed_action"


def test_parser_extracts_thought():
    r = parse('<think>turn toward it</think>{"action": "TURN_LEFT"}')
    assert r.ok and r.thought == "turn toward it"


# ---------------------------------------------------------------- loop
def test_success_is_reported_by_env():
    # Spin in place, then walk forward: some seed must reach the ball this way.
    successes = []
    for seed in range(50):
        traj = run_episode(factory, always('{"action": "MOVE_FORWARD"}'), seed, EpisodeConfig(max_steps=10))
        s = traj["summary"]
        if s["success"]:
            last = traj["steps"][-1]
            assert last["terminated"] and last["reward"] > 0 and s["termination_reason"] == "success"
            successes.append(seed)
    assert successes


def test_step_limit():
    traj = run_episode(factory, always('{"action": "TURN_LEFT"}'), 0, EpisodeConfig(max_steps=5))
    assert traj["summary"]["termination_reason"] == "step_limit"
    assert traj["summary"]["length"] == 5 and len(traj["steps"]) == 5


def test_env_truncation():
    traj = run_episode(factory, always('{"action": "DONE"}'), 0, EpisodeConfig(max_steps=1000))
    assert traj["summary"]["termination_reason"] == "env_truncated"
    assert traj["summary"]["length"] == traj["meta"]["env_max_steps"] == 64
    assert traj["steps"][-1]["truncated"]


def test_invalid_termination_after_retries():
    traj = run_episode(factory, always("I go forward"), 0, EpisodeConfig(max_retries=2))
    s = traj["summary"]
    assert s["termination_reason"] == "invalid_termination"
    assert s["length"] == 0 and s["invalid_count"] == 3
    step = traj["steps"][0]
    assert step["action_id"] is None and len(step["attempts"]) == 3
    # retries carry a correction note in the prompt
    assert "previous response was invalid" in step["attempts"][1]["messages"][-1]["content"]


def test_prompt_uses_selected_obs_format():
    for fmt, marker in (("grid", "Current step 0 view (north is up):"), ("text", "Current step 0 observation:")):
        traj = run_episode(factory, always('{"action": "TURN_LEFT"}'), 0, EpisodeConfig(max_steps=1, obs_format=fmt))
        user = traj["steps"][0]["attempts"][0]["messages"][-1]["content"]
        assert marker in user and traj["steps"][0]["obs_text"] in user
        assert traj["meta"]["obs_format"] == fmt


def _user_msgs(traj):
    return [s["attempts"][-1]["messages"][-1]["content"] for s in traj["steps"]]


def test_pairs_history_shows_previous_views_and_actions():
    seq = iter(["TURN_LEFT", "MOVE_FORWARD", "TURN_RIGHT", "TURN_LEFT"] * 10)
    pol = ScriptedPolicy(lambda req: '{"action": "%s"}' % next(seq))
    traj = run_episode(factory, pol, 0, EpisodeConfig(max_steps=4, history_len=2))
    users, steps = _user_msgs(traj), traj["steps"]
    assert "Previous steps: none" in users[0]
    # step 1 sees step 0's view and action, before its own current view
    assert f"Step 0 view:\n{steps[0]['obs_text']}\nStep 0 action: TURN_LEFT" in users[1]
    assert users[1].index("Step 0 view:") < users[1].index("Current step 1 view (north is up):")
    # window of 2: step 3 sees steps 1-2 only
    assert "Previous steps (last 2 of 3, oldest first):" in users[3]
    assert "Step 0 view:" not in users[3]
    assert f"Step 2 view:\n{steps[2]['obs_text']}\nStep 2 action: TURN_RIGHT" in users[3]


def test_full_history_is_default():
    traj = run_episode(factory, always('{"action": "TURN_LEFT"}'), 0, EpisodeConfig(max_steps=15))
    last = _user_msgs(traj)[14]
    assert "Previous steps (oldest first):" in last and "last " not in last.split("\n\n")[1]
    assert all(f"Step {t} view:" in last for t in range(14))


def test_actions_history_matches_v3_layout():
    traj = run_episode(factory, always('{"action": "TURN_LEFT"}'), 0,
                       EpisodeConfig(max_steps=3, history_format="actions", history_len=10))
    u = _user_msgs(traj)[2]
    assert u.startswith("Mission: go to the red ball\n\nStep: 2\n\nCurrent view (north is up):\n")
    assert u.endswith("Previous actions (oldest first): TURN_LEFT, TURN_LEFT")
    assert "Step 0 view" not in u


def test_retry_then_recover():
    calls = {"n": 0}

    def fn(req):
        calls["n"] += 1
        return "oops" if calls["n"] == 1 else '{"action": "TURN_LEFT"}'

    traj = run_episode(factory, ScriptedPolicy(fn), 0, EpisodeConfig(max_steps=3))
    first = traj["steps"][0]
    assert [a["parse_ok"] for a in first["attempts"]] == [False, True]
    assert first["action_name"] == "TURN_LEFT" and traj["summary"]["invalid_count"] == 1
    assert traj["summary"]["termination_reason"] == "step_limit"


def test_group_shares_initial_state_and_differs_in_samples(tmp_path):
    trajs = run_group(factory, RandomPolicy(("TURN_LEFT", "TURN_RIGHT", "MOVE_FORWARD")), env_seed=3, k=4,
                      cfg=EpisodeConfig(max_steps=15), group_id="g")
    assert len({json.dumps(t["meta"]["initial_debug_state"]) for t in trajs}) == 1
    assert len({tuple(s["action_name"] for s in t["steps"]) for t in trajs}) > 1
    assert {t["meta"]["group_id"] for t in trajs} == {"g"}

    path = tmp_path / "episodes.jsonl"
    save_episodes(str(path), trajs)
    loaded = load_episodes(str(path))
    assert loaded == json.loads(json.dumps(trajs))
    m = compute_metrics(loaded)
    assert m["n_episodes"] == 4 and m["n_groups"] == 1


def test_group_is_reproducible():
    pol = RandomPolicy(("TURN_LEFT", "TURN_RIGHT", "MOVE_FORWARD"))
    a = run_group(factory, pol, env_seed=1, k=3, cfg=EpisodeConfig(max_steps=20), group_id="g")
    b = run_group(factory, pol, env_seed=1, k=3, cfg=EpisodeConfig(max_steps=20), group_id="g")
    strip = lambda ts: [[(s["obs_text"], s["action_name"], s["reward"]) for s in t["steps"]] for t in ts]
    assert strip(a) == strip(b)
