from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def join_weights(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from compare_weighted_availability import join_weights

    return join_weights


def fixture():
    expected = pd.DataFrame([
        {"game_id": "0022600001", "game_date": "2026-10-20", "cohort": "replay", "eligibility": "eligible"},
        {"game_id": "0022600002", "game_date": "2026-10-20", "cohort": "replay", "eligibility": "incomplete"},
    ])
    weights = expected.iloc[[0]].drop(columns="eligibility").assign(
        home_out_minutes=0, away_out_minutes=24.5, home_history_games=0, away_history_games=10)
    return expected, weights


def test_preserves_ineligible_candidate_and_flags_zero_history(join_weights):
    expected, weights = fixture()
    paired = join_weights(expected, weights)
    assert paired.game_id.tolist() == expected.game_id.tolist()
    assert paired.loc[0, "out_minutes_difference"] == 24.5
    assert pd.isna(paired.loc[1, "out_minutes_difference"])


@pytest.mark.parametrize(("column", "value", "error"), [
    ("game_id", "0022600002", "eligible"),
    ("game_date", "2026-10-21", "eligible"),
    ("home_out_minutes", 0.5, "zero"),
    ("away_history_games", 10.5, "integer"),
])
def test_rejects_weights_outside_frozen_feature_contract(join_weights, column, value, error):
    expected, weights = fixture()
    weights = weights.assign(**{column: value})
    with pytest.raises(ValueError, match=error):
        join_weights(expected, weights)
