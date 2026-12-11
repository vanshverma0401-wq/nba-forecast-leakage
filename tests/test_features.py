"""Feature timing, recipe membership, schedule, and Elo checks on toy games."""

import math
import unittest

import pandas as pd
from pandas.testing import assert_frame_equal

from nba_study.features import (
    RECIPE_COLUMNS, SCHEDULE_FEATURES, STRICT_FEATURES, build_features,
)


def toy_games():
    return pd.DataFrame([
        {"game_id": "001", "season_id": "22018", "game_date": "2018-10-01",
         "home_team_id": "A", "away_team_id": "B", "home_points": 100,
         "away_points": 90, "home_win": 1},
        {"game_id": "002", "season_id": "22018", "game_date": "2018-10-03",
         "home_team_id": "B", "away_team_id": "A", "home_points": 105,
         "away_points": 100, "home_win": 1},
        {"game_id": "003", "season_id": "22018", "game_date": "2018-10-06",
         "home_team_id": "A", "away_team_id": "B", "home_points": 98,
         "away_points": 102, "home_win": 0},
    ])


class FeatureTests(unittest.TestCase):
    def test_recipe_memberships_match_hand_calculation_with_same_prior(self):
        row = build_features(toy_games()).iloc[1]
        expected = {
            "strict": (-1 / 3, -20 / 3),
            "current": (0, -2.5),
            "future": (0, -3),
            "full": (0.2, -0.4),
        }
        for recipe, (win_rate, margin) in expected.items():
            columns = RECIPE_COLUMNS[recipe]
            with self.subTest(recipe=recipe):
                self.assertAlmostEqual(row[columns[0]], win_rate)
                self.assertAlmostEqual(row[columns[1]], margin)

    def test_elo_is_pregame_and_updates_after_outcome(self):
        rows = build_features(toy_games())
        initial_probability = 1 / (1 + 10 ** (-65 / 400))
        change = 20 * (1 - initial_probability)
        self.assertEqual(rows.iloc[0]["elo_diff"], 0)
        self.assertAlmostEqual(rows.iloc[0]["elo_probability"], initial_probability)
        self.assertAlmostEqual(rows.iloc[1]["elo_diff"], -2 * change)
        self.assertAlmostEqual(rows.iloc[1]["elo_probability"],
                               1 / (1 + 10 ** (-(-2 * change + 65) / 400)))

    def test_current_and_future_mutation_cannot_change_strict_prefix(self):
        games = toy_games()
        original = build_features(games)
        for changed_index in (0, 1, 2):
            changed = games.copy()
            changed.loc[changed_index, "home_points"] = 70
            changed.loc[changed_index, "away_points"] = 110
            changed.loc[changed_index, "home_win"] = 0
            rebuilt = build_features(changed)
            before_or_at = slice(0, changed_index + 1)
            assert_frame_equal(original.iloc[before_or_at][STRICT_FEATURES],
                               rebuilt.iloc[before_or_at][STRICT_FEATURES])
        changed = games.copy()
        changed.loc[2, "home_points"] = 120
        changed.loc[2, "away_points"] = 80
        changed.loc[2, "home_win"] = 1
        rebuilt = build_features(changed)
        self.assertNotEqual(original.iloc[0]["leaky_full_win_rate_diff"],
                            rebuilt.iloc[0]["leaky_full_win_rate_diff"])
        self.assertNotEqual(original.iloc[0]["leaky_future_margin_diff"],
                            rebuilt.iloc[0]["leaky_future_margin_diff"])

    def test_current_recipe_detects_own_result_future_recipe_excludes_it(self):
        games = toy_games()
        original = build_features(games).iloc[1]
        games.loc[1, ["home_points", "away_points", "home_win"]] = [80, 110, 0]
        changed = build_features(games).iloc[1]
        self.assertNotEqual(original["leaky_current_win_rate_diff"],
                            changed["leaky_current_win_rate_diff"])
        for column in RECIPE_COLUMNS["future"]:
            self.assertEqual(original[column], changed[column])

    def test_truncated_replay_preserves_every_strict_prefix_feature(self):
        complete = build_features(toy_games())
        prefix = build_features(toy_games().iloc[:2])
        assert_frame_equal(complete.iloc[:2][STRICT_FEATURES].reset_index(drop=True),
                           prefix[STRICT_FEATURES])

    def test_season_reset_and_offseason_elo_carryover(self):
        first = toy_games().iloc[:1]
        second = first.copy()
        second["game_id"], second["season_id"] = "004", "22019"
        second["game_date"] = "2019-10-01"
        result = build_features(pd.concat([first, second], ignore_index=True))
        change = 20 * (1 - result.iloc[0]["elo_probability"])
        opening = result.iloc[1]
        self.assertAlmostEqual(opening["elo_diff"], 2 * change * 0.75)
        self.assertEqual(opening["season_win_rate_diff"], 0)
        self.assertEqual(opening["recent_win_rate_diff"], 0)
        self.assertEqual(opening["home_history_missing"], 1)
        self.assertTrue(math.isnan(opening["home_rest"]))

    def test_schedule_counts_current_game_in_six_day_window(self):
        base = toy_games().iloc[0].to_dict()
        rows = []
        for index, day in enumerate((1, 2, 4, 6, 20)):
            rows.append({**base, "game_id": str(index),
                         "game_date": f"2018-10-{day:02d}"})
        result = build_features(pd.DataFrame(rows))
        self.assertTrue(math.isnan(result.iloc[0]["home_rest"]))
        self.assertEqual(result.iloc[0]["home_history_missing"], 1)
        self.assertEqual(result.iloc[1]["home_rest"], 0)
        self.assertEqual(result.iloc[1]["home_b2b"], 1)
        self.assertEqual(result.iloc[3]["home_four_in_six"], 1)
        self.assertEqual(result.iloc[4]["home_rest"], 7)
        self.assertEqual(result.iloc[4]["home_four_in_six"], 0)

    def test_recent_form_window_uses_only_prior_games(self):
        games = toy_games()
        extra = games.iloc[-1:].copy()
        extra["game_id"], extra["game_date"] = "004", "2018-10-08"
        games = pd.concat([games, extra], ignore_index=True)
        self.assertAlmostEqual(build_features(games).iloc[-1]["recent_win_rate_diff"], -1 / 3)
        self.assertEqual(build_features(games, form_window=2).iloc[-1]["recent_win_rate_diff"], -1)

    def test_neutral_game_has_no_elo_home_advantage(self):
        games = toy_games().iloc[:1].copy()
        games["neutral_site"] = True
        result = build_features(games)
        self.assertEqual(result.iloc[0]["elo_probability"], 0.5)
        self.assertEqual(result.iloc[0]["neutral_site"], 1)
        self.assertEqual(result.iloc[0]["neutral_site_known"], 1)

    def test_sorts_preserves_input_columns_and_does_not_mutate_input(self):
        games = toy_games().iloc[::-1].copy()
        games["source_note"] = "retained"
        original = games.copy(deep=True)
        result = build_features(games)
        assert_frame_equal(games, original)
        self.assertEqual(list(result["game_id"]), ["001", "002", "003"])
        self.assertEqual(list(result["game_date"]), list(toy_games()["game_date"]))
        self.assertTrue((result["source_note"] == "retained").all())
        self.assertEqual(set(SCHEDULE_FEATURES) - set(result), set())
        self.assertEqual(set(STRICT_FEATURES) - set(result), set())
        self.assertFalse(any(column.startswith("leaky_") for column in STRICT_FEATURES))

    def test_rejects_two_games_for_same_team_on_same_date(self):
        games = toy_games()
        games.loc[1, "game_date"] = games.loc[0, "game_date"]
        with self.assertRaisesRegex(ValueError, "multiple games.*date"):
            build_features(games)

    def test_rejects_duplicate_ids_and_invalid_form_window(self):
        with self.assertRaisesRegex(ValueError, "game_id"):
            build_features(pd.concat([toy_games(), toy_games().iloc[:1]]))
        for form_window in (0, -1, 1.5, True):
            with self.subTest(form_window=form_window):
                with self.assertRaisesRegex(ValueError, "form_window"):
                    build_features(toy_games(), form_window=form_window)


if __name__ == "__main__":
    unittest.main()
