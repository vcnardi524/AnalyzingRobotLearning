"""Check experiment configuration and exact interaction checkpoints."""
from fractions import Fraction as F
import json

from reward_shaping import full_learning
from reward_shaping.analyze_learning import load_runs


def test_manifest_reuses_original_conditions_and_keeps_exact_breakpoint():
    primary, extras, study = full_learning.build_jobs()
    assert len(primary) == 100
    assert len({entry["key"] for entry in primary+extras}) == len(primary+extras)
    tied = next(s for s in study if (s["room"],s["gamma"],s["c"]) == (0,"1","9/7"))
    assert tied["lengths"] == [7,14] and F(tied["value"]) == F(44,35)
    assert tied["task_range"] == ["0","9/70"]
    assert len({(s["room"],s["gamma"],s["c"]) for s in study}) == len(study)


def test_short_run_reconciles_interaction_and_greedy_checkpoint_records(tmp_path,monkeypatch):
    monkeypatch.setattr(full_learning,"CHECKPOINTS",(0,12,75))
    monkeypatch.setattr(full_learning,"TRIALS",4)
    primary,_,_ = full_learning.build_jobs()
    spec = primary[0]
    for directory in ("runs","diagnostic","resume"):
        (tmp_path/directory).mkdir()
    filename = full_learning.run((spec,0,tmp_path,False))
    run = json.loads((tmp_path/"runs"/filename).read_text())
    assert [point["interactions"] for point in run["checkpoints"]] == [0,12,75]
    for point in run["checkpoints"]:
        assert 0 <= point["incomplete_episode_actions"] < 49
        assert len(point["trials"]) == 4
        assert abs(sum(point["learning_deviation"])/2-point["task_regret"]) < 1e-9
        assert all(len(t["trajectory_action_ids"]) == t["length"] for t in point["trials"])
    assert len(load_runs(tmp_path,spec)) == 1
