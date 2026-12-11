import pytest

from nba_study.starter_continuity import continuity, usual_starters


def test_usual_five_prefers_start_count_then_recency_then_id():
    older = [10, 20, 30, 40, 90]
    latest = [10, 20, 30, 50, 60]
    assert usual_starters([older] * 5 + [latest] * 5) == [10, 20, 30, 50, 60]


def test_continuity_counts_starters_retained():
    out = continuity([[10, 20, 30, 40, 90]] * 10, [20, 30, 40, 50, 60])
    assert out == {"usual_starter_ids": [10, 20, 30, 40, 90], "confirmed_starter_ids": [20, 30, 40, 50, 60],
                   "retained_starter_ids": [20, 30, 40], "retained_count": 3}


@pytest.mark.parametrize("history", [[[1, 2, 3, 4, 5]] * 9, [[1, 1, 3, 4, 5]] * 10])
def test_incomplete_history_is_rejected(history):
    with pytest.raises(ValueError, match="ten|five unique"):
        usual_starters(history)
