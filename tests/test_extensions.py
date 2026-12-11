"""Synthetic coverage for extension boundaries and paired eligibility."""

import unittest
from unittest.mock import patch

import pandas as pd
from pandas.testing import assert_frame_equal

from nba_study.features import build_features
from nba_study.extensions import _block_indices, _scenario_profile, run_extensions


def extension_games():
    rows = []
    for year in range(2018, 2026):
        for index in range(8):
            win = int(index % 3 != 0)
            rows.append({
                "game_id": f"{year}{index:03}", "season_id": f"2{year}",
                "game_date": f"{year}-10-{1 + index * 2:02}",
                "home_team_id": "A" if index % 2 else "B",
                "away_team_id": "B" if index % 2 else "A",
                "home_points": 100 + 5 * win, "away_points": 102,
                "home_win": win, "neutral_site": 0,
                "home_travel_km": float(100 + index * 20),
                "away_travel_km": float(200 + index * 25),
                "home_previous_players": float(9 + index % 3),
                "away_previous_players": float(10 + index % 2),
                "home_current_players": float(10 + index % 2),
                "away_current_players": float(9 + index % 3),
                "home_previous_top8_minutes": 220., "away_previous_top8_minutes": 215.,
                "home_current_top8_minutes": 225., "away_current_top8_minutes": 210.,
            })
    return pd.DataFrame(rows)


class ExtensionTests(unittest.TestCase):
    def test_scenario_is_observed_training_profile_with_clear_schedule(self):
        features = build_features(extension_games())
        training = features[features.season_id < "22021"]
        profile = _scenario_profile(training)
        self.assertIn(profile["game_id"], set(training.game_id))
        for side in ("home", "away"):
            self.assertEqual(profile[f"{side}_b2b"], 0)
            self.assertEqual(profile[f"{side}_four_in_six"], 0)

    def test_training_block_samples_never_add_other_seasons(self):
        import numpy as np
        frame = extension_games().iloc[:16]
        indices = _block_indices(frame, np.random.default_rng(42))
        self.assertTrue(len(indices))
        self.assertTrue(set(indices).issubset(set(range(len(frame)))))
        self.assertEqual(set(frame.iloc[indices].season_id), set(frame.season_id))

    def test_forward_outputs_pair_games_and_retain_cutoffs_and_zero_sum(self):
        games = extension_games()
        games.loc[games.game_id == "2021001", "home_travel_km"] = float("nan")
        features = build_features(games)
        original = features.copy(deep=True)
        with patch("nba_study.extensions.SCHEDULE_BOOTSTRAPS", 3), \
                patch("nba_study.extensions.PERMUTATION_REPEATS", 2):
            predictions, tables = run_extensions(games, features, include_neural=False)
        assert_frame_equal(features, original)
        self.assertTrue((pd.to_datetime(predictions.fit_cutoff)
                         < pd.to_datetime(predictions.game_date)).all())
        travel = predictions[predictions.experiment == "travel_ablation"]
        for _, group in travel.groupby("season_id"):
            left = set(group[group.recipe == "with_travel"].game_id)
            right = set(group[group.recipe == "no_travel"].game_id)
            self.assertEqual(left, right)
            self.assertNotIn("2021001", left)
        player = predictions[predictions.experiment == "player_history"]
        for _, group in player.groupby("season_id"):
            self.assertEqual(group.groupby("recipe").game_id.apply(set).map(frozenset).nunique(), 1)
        wins = tables["schedule_wins"]
        self.assertTrue((wins.groupby("season_id").schedule_wins.sum().abs() < 1e-10).all())
        self.assertTrue((wins.interval_low <= wins.interval_high).all())
        self.assertEqual(set(predictions[predictions.experiment == "form_sensitivity"].recipe),
                         {"window_5", "window_10", "window_20"})
        self.assertIn("team_season_pca", tables)
        self.assertIn("permutation_importance", tables)
        self.assertTrue(predictions.probability.between(0, 1).all())


if __name__ == "__main__":
    unittest.main()
