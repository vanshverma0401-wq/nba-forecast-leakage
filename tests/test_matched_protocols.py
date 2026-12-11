"""Offline tests for the size-matched protocol enrollment and fitting contract."""

import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from nba_study.features import build_features
from nba_study.matched_protocols import (
    make_enrollment, run_enrollment, select_draw, summarize, validate_enrollment, validate_predictions,
)


def fixture():
    rows, targets = [], {}
    for year in range(2019, 2026):
        targets[f"2{year}"] = []
        for index in range(20):
            game_id = f"002{year % 100:02d}{index:05d}"
            won = int(index % 3 != 1)
            rows.append({"game_id": game_id, "season_id": f"2{year}",
                         "game_date": f"{year}-10-{index + 1:02d}",
                         "home_team_id": "A" if index % 2 else "B",
                         "away_team_id": "B" if index % 2 else "A",
                         "home_points": 105 if won else 95, "away_points": 100,
                         "home_win": won, "neutral_site": 0})
            if index in (1, 6, 11, 16):
                targets[f"2{year}"].append(game_id)
    games = pd.DataFrame(rows)
    held = {value for values in targets.values() for value in values}
    pool = set(games.game_id) - held
    settings = {"seasons": ["22021", "22022"], "seeds": [42, 43],
                "models": ["logistic"], "training_rows": 20}
    return games, build_features(games), pool, targets, settings


class MatchedProtocolTests(unittest.TestCase):
    def test_one_game_id_sorted_permutation_drives_both_pools(self):
        _, features, pool, targets, _ = fixture()
        draw = select_draw(features, pool, targets["22021"], "22021", 42, training_rows=20)
        ordered_ids = sorted(pool)
        rng = np.random.default_rng(np.random.SeedSequence([2021, 42]))
        permutation = [ordered_ids[index] for index in rng.permutation(len(ordered_ids))]
        season = features.set_index("game_id").season_id.to_dict()
        self.assertEqual(draw["retrospective"], permutation[:20])
        self.assertEqual(draw["earlier"], [value for value in permutation if season[value] < "22021"][:20])
        again = select_draw(features.iloc[::-1], pool, targets["22021"], "22021", 42, training_rows=20)
        self.assertEqual(draw, again)

    def test_manifest_has_common_targets_counts_and_exact_masked_ids(self):
        _, features, pool, targets, settings = fixture()
        enrollment = make_enrollment(features, pool, targets, settings)
        validate_enrollment(enrollment, features, pool, targets, settings)
        training = enrollment[enrollment.role == "train"]
        self.assertTrue((training.groupby(["target_season", "seed", "protocol"]).game_id.nunique() == 20).all())
        for _, group in training.groupby(["target_season", "seed"]):
            self.assertEqual(group[group.protocol == "RETROSPECTIVE"].game_id.tolist(),
                             group[group.protocol == "MASKED"].game_id.tolist())

    def test_manifest_rejects_duplicates_wrong_ids_and_labels(self):
        _, features, pool, targets, settings = fixture()
        enrollment = make_enrollment(features, pool, targets, settings)
        variants = [pd.concat([enrollment, enrollment.iloc[:1]], ignore_index=True)]
        changed = enrollment.copy()
        changed.loc[0, "game_id"] = "unknown"
        variants.append(changed)
        changed = enrollment.copy()
        changed.loc[0, "home_win"] = 1 - changed.loc[0, "home_win"]
        variants.append(changed)
        for variant in variants:
            with self.subTest(rows=len(variant)):
                with self.assertRaises(ValueError):
                    validate_enrollment(variant, features, pool, targets, settings)

    def test_runnable_synthetic_draw_and_complete_prediction_gate(self):
        games, features, pool, targets, settings = fixture()
        enrollment = make_enrollment(features, pool, targets, settings)
        configurations = {(season, "logistic"): {"C": 1.} for season in settings["seasons"]}
        predictions, verification, exposure = run_enrollment(
            games, features, enrollment, configurations, settings, design_commit="synthetic")
        validate_predictions(predictions, enrollment, configurations, settings)
        self.assertEqual(len(predictions), 48)
        self.assertTrue(verification.masked_mutation_invariant.all())
        self.assertTrue(verification.target_features_identical.all())
        self.assertTrue(verification.matched_retrospective_labels.all())
        counts = ["past_season_count", "earlier_same_season_count", "same_or_later_date_count", "later_season_count"]
        self.assertTrue((exposure[counts].sum(axis=1) == 20).all())
        earlier = exposure[exposure.protocol == "EARLIER"]
        self.assertTrue((earlier.same_or_later_date_count == 0).all())
        self.assertTrue((earlier.later_season_count == 0).all())
        with self.assertRaisesRegex(ValueError, "prediction"):
            validate_predictions(predictions.iloc[:-1], enrollment, configurations, settings)
        duplicate = pd.concat([predictions.iloc[:-1], predictions.iloc[:1]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "prediction"):
            validate_predictions(duplicate, enrollment, configurations, settings)

    def test_summary_refuses_an_incomplete_run(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / "state.json").write_text(json.dumps({"status": "failed"}))
            with patch("nba_study.matched_protocols._prepared", return_value=({}, None, None, {}, None)):
                with self.assertRaisesRegex(ValueError, "not finalized"):
                    summarize(output)
            self.assertFalse((output / "contrasts.csv").exists())

    def test_all_pooled_seed_averaged_intervals_use_six_thousand_replicates(self):
        games, features, pool, targets, settings = fixture()
        settings.update({"primary_reps": 6000, "pooled_reps": 6000, "descriptive_reps": 1000})
        enrollment = make_enrollment(features, pool, targets, settings)
        configurations = {(season, "logistic"): {"C": 1.} for season in settings["seasons"]}
        predictions, _, exposure = run_enrollment(games, features, enrollment, configurations, settings,
                                                 design_commit="synthetic")
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            manifest = {"identity": {"settings": settings, "design_commit": "synthetic"}, "fingerprint": "synthetic"}
            (output / "manifest.json").write_text(json.dumps(manifest))
            predictions.to_csv(output / "predictions.csv.gz", index=False)
            exposure.to_csv(output / "date_exposure.csv.gz", index=False)

            def fake_bootstrap(context, values, *, reps, **kwargs):
                data = np.asarray(values)
                if data.ndim == 1:
                    data = data[:, None]
                return np.repeat(data.mean(axis=0, keepdims=True), reps, axis=0)

            with patch("nba_study.matched_protocols.validate", return_value={}), \
                    patch("nba_study.matched_protocols.bootstrap_means", side_effect=fake_bootstrap):
                summarize(output)
            pooled = pd.read_csv(output / "contrasts.csv", dtype={"season_id": str})
            self.assertTrue((pooled.loc[pooled.season_id == "all", "bootstrap_reps"] == 6000).all())
            self.assertTrue((pooled.loc[pooled.season_id != "all", "bootstrap_reps"] == 1000).all())
            per_seed = pd.read_csv(output / "seed_contrasts.csv")
            self.assertTrue((per_seed.bootstrap_reps == 1000).all())


if __name__ == "__main__":
    unittest.main()
