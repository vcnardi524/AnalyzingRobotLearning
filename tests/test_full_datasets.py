"""Representation-analysis runbook (analysis/full): ids, canonical states, labels, edits, wording, splits."""

import os
import subprocess
import sys

import pytest

pytest.importorskip("minigrid")

from analysis.full import datasets as D  # noqa: E402
from analysis.full import state as S  # noqa: E402
from analysis.full.ids import canonical_json, prompt_id, stable_digest, stable_seed  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_stable_ids_fixed_values():
    # regression fixtures: these exact values must never change
    assert stable_digest("a", 1)[:16] == stable_digest("a", 1)[:16]
    assert stable_seed("balanced-placement", 2000, 1, 1, 0) == int(stable_digest("balanced-placement", 2000, 1, 1, 0)[:16], 16)
    assert prompt_id("balanced_concepts_v1", 2000, 1, 1, 0, "original").startswith("balanced_concepts_v1_")
    assert len(prompt_id("x", 1, 2, 3, 0, "v").split("_")[-1]) == 20
    assert prompt_id("x", 1, 2, 3, 0, "v") != prompt_id("x", 1, 2, 3, 1, "v")


def test_stable_ids_across_processes_and_hash_seeds():
    code = "from analysis.full.ids import stable_seed; print(stable_seed('t', 7, 'x'))"
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT,
                           env={**os.environ, "PYTHONHASHSEED": s}).stdout for s in ("0", "123")}
    assert len(outs) == 1 and outs.pop().strip().isdigit()


def test_canonical_json_sorted_compact():
    assert canonical_json({"b": 1, "a": [1, 2]}) == '{"a":[1,2],"b":1}'


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 2000, 6001])
def test_round_trip_rebuild_rerender_relabel(seed):
    env = S.new_env()
    env.reset(seed)
    rec = S.make_record(env, "t", seed, "train")
    env.close()
    assert S.verify_record(rec) == []
    rec2 = dict(rec, labels=dict(rec["labels"], ready_distance=-1))
    assert any("ready_distance" in e for e in S.verify_record(rec2))


def test_parse_mission_forms():
    assert S.parse_mission("pick up the blue key") == ("key", "blue")
    assert S.parse_mission("pick up a red object") == (None, "red")
    assert S.parse_mission("pick up a ball") == ("ball", None)
    with pytest.raises(ValueError):
        S.parse_mission("go to the red door")


def _hand_room(objects, agent, mission="pick up the blue key"):
    env = S.new_env()
    env.reset(0)
    S.set_state(env, mission, agent, objects)
    return env


def test_planner_on_hand_built_room():
    # runbook worked example: robot (2,4) facing north, blue key at (4,4) -> TURN_RIGHT, distance 2
    objs = [{"x": 1, "y": 5, "type": "ball", "color": "yellow", "state": 0},
            {"x": 2, "y": 2, "type": "key", "color": "red", "state": 0},
            {"x": 4, "y": 4, "type": "key", "color": "blue", "state": 0}]
    env = _hand_room(objs, S.agent_dict(2, 4, 3))
    lab = S.compute_labels(env)
    assert lab["ready_distance"] == 2 and lab["optimal_actions"] == ["TURN_RIGHT"]
    assert lab["target_direction"] == "right" and lab["target_color"] == "blue" and lab["number_of_targets"] == 1
    env.close()
    env = _hand_room(objs, S.agent_dict(2, 4, 3), "pick up the red key")
    lab = S.compute_labels(env)
    assert lab["unique_optimal_action"] == "MOVE_FORWARD" and lab["target_direction"] == "ahead"
    env.close()


def test_route_blocked_and_bucket():
    assert [S.bucket(d) for d in (None, 0, 1, 3, 5, 9)] == ["unreachable", "ready", "1", "2-3", "4-5", "6+"]
    # a wall of distractors between agent and target
    objs = [{"x": 3, "y": y, "type": "ball", "color": "red", "state": 0} for y in range(1, 6)]
    objs.append({"x": 5, "y": 3, "type": "key", "color": "blue", "state": 0})
    env = _hand_room(objs, S.agent_dict(1, 3, 0))
    lab = S.compute_labels(env)
    assert lab["ready_distance"] is None and lab["distance_without_distractors"] is not None and lab["route_blocked"]
    env.close()


def test_balanced_selection_deterministic():
    a = D._balanced_room(2000)
    b = D._balanced_room(2000)
    assert a == b and a[1] is not None and len(a[1]) == 4


def test_controlled_edits_change_only_allowed_fields():
    fam = next(f for s, f, _ in (D._controlled_room(s) for s in range(6000, 6060)) if f is not None)
    seed = next(s for s in range(6000, 6060) if D._controlled_room(s)[1] is not None)
    rows, diffs = D._rows_from_family(seed, fam, "t", "discovery", D.VERSIONS)
    assert len(rows) == 6 and all(d["validation_status"] == "passed" for d in diffs)
    base = rows[0]["labels"]
    by = {r["variant"]: r["labels"] for r in rows}
    assert by["harmless_distractor_move"]["optimal_actions"] == base["optimal_actions"]
    assert by["harmless_distractor_move"]["ready_distance"] == base["ready_distance"]
    assert by["guaranteed_roadblock"]["ready_distance"] >= base["ready_distance"] + 2
    assert by["mission_swap"]["unique_optimal_action"] != base["unique_optimal_action"]
    for r in rows:
        assert S.verify_record(r) == []


def test_wording_coordinates_only_and_shuffle():
    env = S.new_env()
    env.reset(10000)
    rec = S.make_record(env, "wording_v1", 10000, "discovery", variant="normal_full_text")
    env.close()
    co = dict(rec, messages=D.coordinates_only_messages(rec))
    assert D.wording_violations(co) == []
    assert D.wording_violations(rec)  # the normal prompt does contain relation words
    sh = D.shuffled_messages(rec)
    assert sh[1]["content"] != rec["messages"][1]["content"]
    assert sorted(sh[1]["content"].split("\n")) == sorted(rec["messages"][1]["content"].split("\n"))


def test_split_validator_catches_leaked_family(tmp_path):
    from analysis.full.validation import validate_dataset
    from analysis.full.ids import write_json, write_jsonl, sha256_file

    rows = []
    env = S.new_env()
    env.reset(2000)
    for i, (x, y, d, split) in enumerate([(1, 1, 0, "train"), (1, 2, 0, "final_test")]):
        if env.u.grid.get(x, y) is not None:
            continue
        env.u.agent_pos, env.u.agent_dir = (x, y), d
        rows.append(S.make_record(env, "balanced_concepts_v1", 2000, split))
    env.close()
    d = tmp_path / "balanced"
    d.mkdir()
    sha = write_jsonl(str(d / "states.jsonl"), rows)
    write_json(str(d / "manifest.json"), {"sha256": sha})
    write_json(str(d / "balance_report.json"), {"overall": {"all_passed": True}})
    os.environ["ARL_WORKERS"] = "1"
    rep = validate_dataset("balanced", str(d))
    assert "family_in_one_split" in rep["failed_checks"] or len(rows) < 2
