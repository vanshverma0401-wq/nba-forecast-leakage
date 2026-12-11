import pandas as pd
import pytest

from nba_study.features import build_features
from nba_study import timing


def toy_features():
    margins = [10, 8, -5, 4, -12, 6, 3, -9, 1, -2]
    return build_features(pd.DataFrame([
        dict(game_id=f"{index:03d}", season_id="22021", game_date=date,
             home_team_id="A", away_team_id="B", home_points=100 + margin,
             away_points=100, home_win=int(margin > 0))
        for index, (date, margin) in enumerate(zip(pd.date_range("2021-10-01", periods=10), margins))
    ]))


def test_restricted_recipes_and_priors_match_a_hand_calculation():
    games, sources = timing.prepare_timing_features(toy_features())
    assert games.game_id.tolist() == ["001", "002", "003", "004"]
    row = games.set_index("game_id").loc["003"]
    assert row.phase == "early"
    for recipe, prior, expected in (
        ("strict", 2, (1 / 5, 26 / 5)),
        ("stale", 2, (2 / 4, 36 / 4)),
        ("target", 2, (2 / 6, 34 / 6)),
        ("target", 10, (2 / 14, 34 / 14)),
        ("later_3", 2, (2 / 8, 20 / 8)),
        ("later_5", 2, (2 / 10, 4 / 10)),
        ("full", 2, (2 / 12, 8 / 12)),
    ):
        assert row[list(timing.aggregate_columns(recipe, prior))].to_numpy(dtype=float) == pytest.approx(expected)
    assert row.target_weight_2 == pytest.approx(1 / 6)
    assert row.target_weight_10 == pytest.approx(1 / 14)
    target_sources = sources.loc[sources.game_id == "003"]
    assert set(target_sources.previous_game_id) == {"002"}
    assert set(target_sources.later_1_game_id) <= {"004", "005", "006", "007", "008"}


def test_flipping_target_changes_only_target_and_full_recipes_for_that_game():
    features = toy_features()
    edited = features.copy()
    edited.loc[3, ["home_points", "home_win"]] = [91, 0]
    original, original_sources = timing.prepare_timing_features(features)
    modified, modified_sources = timing.prepare_timing_features(build_features(edited))
    pd.testing.assert_frame_equal(original_sources, modified_sources)
    for recipe in timing.RECIPES:
        columns = list(timing.aggregate_columns(recipe, 2))
        before = original.set_index("game_id").loc["003", columns].tolist()
        after = modified.set_index("game_id").loc["003", columns].tolist()
        assert (before != after) == (recipe in {"target", "full"})


def test_withholding_short_history_from_one_side_excludes_the_whole_game():
    features = toy_features()
    different_opponent = features.copy()
    different_opponent.loc[0, "away_team_id"] = "C"
    games, _ = timing.prepare_timing_features(build_features(different_opponent))
    assert games.game_id.tolist() == ["002", "003", "004"]
