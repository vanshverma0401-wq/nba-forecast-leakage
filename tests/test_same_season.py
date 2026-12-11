"""Test the standalone intervention without altering the frozen feature code."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from nba_study.features import STRICT_FEATURES, SCHEDULE_FEATURES, build_features
from nba_study.same_season import (
    build_masked_features, select_same_season_split, run_same_season, write_enrollment,
)


def fixture_games():
    rows = []
    for year in (2019, 2020, 2021):
        for index in range(15):
            won = int(index % 3 != 1)
            home, away = ("A", "B") if index % 2 else ("B", "A")
            rows.append({"game_id": f"{year}{index:03d}", "season_id": f"2{year}",
                         "game_date": f"{year}-10-{index + 1:02d}",
                         "home_team_id": home, "away_team_id": away,
                         "home_points": 105 if won else 95, "away_points": 100,
                         "home_win": won, "neutral_site": 0})
    return pd.DataFrame(rows)


class SameSeasonTests(unittest.TestCase):
    def test_empty_mask_matches_original_strict_features(self):
        games = fixture_games()
        masked = build_masked_features(games, [])
        baseline = build_features(games)
        assert_frame_equal(masked[STRICT_FEATURES], baseline[STRICT_FEATURES])

    def test_masked_outcome_mutations_cannot_enter_training_features(self):
        games = fixture_games()
        masked_ids = {"2021006", "2021007", "2021008"}
        baseline = build_masked_features(games, masked_ids)
        changed = games.copy()
        selected = changed.game_id.isin(masked_ids)
        changed.loc[selected, ["home_points", "away_points"]] = changed.loc[selected, ["away_points", "home_points"]].to_numpy()
        changed.loc[selected, "home_win"] = 1 - changed.loc[selected, "home_win"]
        rebuilt = build_masked_features(changed, masked_ids)
        assert_frame_equal(baseline[STRICT_FEATURES], rebuilt[STRICT_FEATURES])
        original = build_features(games)
        mutated_original = build_features(changed)
        self.assertFalse(np.allclose(original.elo_diff, mutated_original.elo_diff))
        self.assertTrue((baseline[SCHEDULE_FEATURES].fillna(-1).to_numpy()
                         == original[SCHEDULE_FEATURES].fillna(-1).to_numpy()).all())

    def test_skipping_an_outcome_keeps_schedule_and_uses_observed_history(self):
        games = fixture_games().iloc[:3].copy()
        masked = build_masked_features(games, [games.iloc[0].game_id])
        self.assertEqual(masked.iloc[1].elo_diff, 0)
        self.assertEqual(masked.iloc[1].season_win_rate_diff, 0)
        self.assertEqual(masked.iloc[1].recent_win_rate_diff, 0)
        self.assertEqual(masked.iloc[1].home_rest, 0)
        self.assertEqual(masked.iloc[1].home_b2b, 1)
        self.assertEqual(masked.iloc[1].home_history_missing, 0)
        self.assertEqual(masked.iloc[1].home_win, games.iloc[1].home_win)

    def test_elo_mask_blocks_propagation_to_other_opponents(self):
        games = fixture_games().iloc[:3].copy()
        games[["home_team_id", "away_team_id"]] = [["A", "B"], ["A", "C"], ["C", "D"]]
        masked_ids = [games.iloc[0].game_id]
        changed = games.copy()
        changed.loc[0, ["home_points", "away_points", "home_win"]] = [90, 110, 0]
        original = build_features(games)
        mutated = build_features(changed)
        self.assertNotEqual(original.iloc[2].elo_diff, mutated.iloc[2].elo_diff)
        assert_frame_equal(build_masked_features(games, masked_ids)[STRICT_FEATURES],
                           build_masked_features(changed, masked_ids)[STRICT_FEATURES])

    def test_recent_window_counts_unmasked_outcomes_not_fixture_slots(self):
        games = fixture_games().iloc[:15].copy()
        games["home_team_id"], games["away_team_id"] = "A", "B"
        games["home_win"] = 0
        games.loc[:3, "home_win"] = 1
        games["home_points"] = np.where(games.home_win == 1, 105, 95)
        masked_ids = games.iloc[4:8].game_id
        masked = build_masked_features(games, masked_ids)
        self.assertAlmostEqual(masked.iloc[14].recent_win_rate_diff, -.2)

    def test_split_keeps_middle_dates_and_matching_counts(self):
        features = build_features(fixture_games())
        split = select_same_season_split(features, "22021")
        target = features.iloc[split.target]
        self.assertEqual(list(target.game_date), ["2021-10-07", "2021-10-08", "2021-10-09"])
        self.assertEqual(len(split.past), len(split.retrospective))
        self.assertEqual(split.swap_count, 6)
        self.assertFalse(set(split.target) & set(split.retrospective))
        self.assertTrue((features.iloc[split.added].game_date > target.game_date.max()).all())
        self.assertTrue((features.iloc[split.removed].game_date < target.game_date.min()).all())

    def test_runner_reuses_target_and_training_ids_without_target_labels(self):
        games = fixture_games()
        features = build_features(games)
        predictions, manifests, checks = run_same_season(
            games, features, {("22021", "logistic"): {"C": 1.}},
            seasons=("22021",), models=("logistic",), design_commit="synthetic")
        self.assertEqual(set(predictions.protocol), {"A_PAST", "B_RETROSPECTIVE", "C_MASKED"})
        self.assertEqual(predictions.groupby("protocol").game_id.apply(set).map(frozenset).nunique(), 1)
        train = manifests[manifests.role == "train"]
        b = train[train.protocol == "B_RETROSPECTIVE"].game_id.tolist()
        c = train[train.protocol == "C_MASKED"].game_id.tolist()
        self.assertEqual(b, c)
        self.assertEqual(checks.target_features_identical.iloc[0], True)
        self.assertEqual(checks.masked_mutation_invariant.iloc[0], True)
        self.assertGreater(checks.ordinary_feedback_rows.iloc[0], 0)
        self.assertTrue(predictions.probability.between(0, 1).all())
        self.assertTrue((predictions.design_commit == "synthetic").all())

    def test_enrollment_is_persisted_before_fitting_and_reused(self):
        from nba_study.experiments import fit_predict
        games = fixture_games()
        features = build_features(games)
        enrollment = {"22021": select_same_season_split(features, "22021")}
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            write_enrollment(features, enrollment, output, design_commit="synthetic")

            def checked_fit(*args, **kwargs):
                self.assertTrue((output / "enrollment.csv.gz").is_file())
                self.assertTrue((output / "enrollment.json").is_file())
                return fit_predict(*args, **kwargs)

            with patch("nba_study.same_season.fit_predict", side_effect=checked_fit):
                _, manifests, _ = run_same_season(
                    games, features, {("22021", "logistic"): {"C": 1.}},
                    seasons=("22021",), models=("logistic",), enrollment=enrollment)
            saved = pd.read_csv(output / "enrollment.csv.gz", dtype={"game_id": str})
            for protocol in ("A_PAST", "B_RETROSPECTIVE", "C_MASKED"):
                expected = saved[(saved.protocol == protocol) & (saved.role == "train")].game_id.tolist()
                actual = manifests[(manifests.protocol == protocol) & (manifests.role == "train")].game_id.tolist()
                self.assertEqual(expected, actual)


if __name__ == "__main__":
    unittest.main()
