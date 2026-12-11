import numpy as np
import pandas as pd
import pytest

from nba_study.experiments import fit_predict
from nba_study.features import STRICT_FEATURES, build_features
from nba_study import pregame_replay as replay


def ledger():
    rows = [
        ("001", "22024", "2024-10-20", "A", "B", 100, 90, 1, False),
        ("002", "22024", "2024-10-21", "A", "C", 95, 99, 0, False),
        ("003", "22024", "2024-10-21", "D", "B", 108, 104, 1, True),
        ("004", "22024", "2024-10-23", "C", "D", 90, 99, 0, False),
        ("005", "22025", "2025-10-22", "C", "A", 99, 92, 1, True),
        ("006", "22025", "2025-10-23", "B", "C", 94, 96, 0, None),
        ("007", "22025", "2025-10-25", "A", "B", 113, 105, 1, False),
    ]
    return pd.DataFrame(rows, columns=[*replay.GAME_COLUMNS, "home_points", "away_points", "home_win", "neutral_site"])


def fixtures(games):
    return games[[*replay.GAME_COLUMNS, "neutral_site"]]


def test_outcome_free_replay_matches_all_strict_columns():
    games = ledger()
    actual = replay.replay_features(fixtures(games.iloc[::-1]), games.iloc[::-1])
    expected = build_features(games).set_index("game_id").loc[actual.game_id]
    assert set(actual) == {*replay.GAME_COLUMNS, *STRICT_FEATURES}
    np.testing.assert_allclose(actual[STRICT_FEATURES], expected[STRICT_FEATURES], rtol=0, atol=1e-12)


def test_target_or_later_scores_cannot_change_a_same_date_forecast():
    games = ledger()
    target = fixtures(games.iloc[[1, 2]])
    changed = games.copy()
    changed.loc[1:, ["home_points", "away_points", "home_win"]] = [101, 90, 1]
    original = replay.replay_features(target, games)
    actual = replay.replay_features(target, changed)
    pd.testing.assert_frame_equal(actual, original)
    pd.testing.assert_frame_equal(actual, replay.replay_features(target, games.iloc[:1]))


def test_same_game_rescheduled_has_no_record_before_its_actual_play_date():
    games = ledger()
    target = fixtures(games.iloc[[3]]).assign(game_date="2024-10-22")
    features = replay.replay_features(target, games)
    assert features.home_rest.iloc[0] == 0
    assert features.away_rest.iloc[0] == 0
    with pytest.raises(ValueError, match="already completed"):
        replay.replay_features(target.assign(game_date="2024-10-24"), games)


def test_replay_rejects_outcomes_in_fixtures_and_duplicate_team_appearance():
    games = ledger()
    with pytest.raises(ValueError, match="fixture fields"):
        replay.replay_features(games, games)
    target = pd.concat([fixtures(games.iloc[:1]), fixtures(games.iloc[:1]).assign(game_id="008")])
    with pytest.raises(ValueError, match="multiple games"):
        replay.replay_features(target, games)


def test_persisted_strict_fit_reproduces_the_original_probability(tmp_path):
    games = ledger()
    original = build_features(games)
    train, target = original.iloc[:4], original.iloc[4:]
    cfg = {"C": 0.1}
    expected, _ = fit_predict(train, target, "logistic", STRICT_FEATURES, cfg)
    bundle = replay.fit_pregame(train, "logistic", cfg, first_forecast_date="2025-10-22")
    path = tmp_path / "logistic.joblib"
    replay.save_model(bundle, path)
    loaded = replay.load_model(path)
    rebuilt = replay.replay_features(fixtures(games.iloc[4:]), games)
    np.testing.assert_allclose(loaded.predict(rebuilt), expected, rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="fit cutoff"):
        loaded.predict(rebuilt.assign(game_date="2024-10-23"))
    with pytest.raises(ValueError, match="fit cutoff"):
        replay.fit_pregame(train, "logistic", cfg, first_forecast_date="2024-10-23")
