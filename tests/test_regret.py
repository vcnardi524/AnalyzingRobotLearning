from fractions import Fraction as F
from pathlib import Path

from reward_shaping.regret import cross_room, discounted_sparse, task_interval


def test_task_regret_handles_early_late_and_unsuccessful_outcomes():
    gamma = F(19,20)
    sparse_short = discounted_sparse(7,49,gamma)
    sparse_long = discounted_sparse(14,49,gamma)
    assert task_interval([sparse_short,sparse_long],7,49,gamma,49) == {
        "undiscounted":["0","9/70"],"discounted":["0",str(sparse_short-sparse_long)]
    }
    unsuccessful = discounted_sparse(49,49,gamma,success=False)
    assert task_interval([unsuccessful,sparse_short],7,49,gamma,49) == {
        "undiscounted":["0","61/70"],"discounted":["0",str(sparse_short)]
    }


def test_seed_zero_cross_regret_is_asymmetric_and_breakpoint_has_two_task_losses():
    result = cross_room((Path("artifacts/exact_optima/room_0.json"),30,512))
    assert result["task"]["1"]["endpoints"]["9/7"]["undiscounted"] == ["0","9/70"]
    cross = result["cross"]["1"]
    row = cross["sparse"]["destinations"]["semantic_strong"]
    assert row["exact"] and row["regret_range"] == ["19/70","19/70"]
    row = cross["semantic_strong"]["destinations"]["sparse"]
    assert row["exact"] and row["regret_range"] == ["9/70","9/70"]
