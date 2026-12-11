import unittest

import numpy as np
import pandas as pd

from nba_study.inference import (
    analyze_predictions,
    bootstrap_means,
    probability_losses,
    reliability,
)


class InferenceTests(unittest.TestCase):
    def test_log_loss_clips_endpoints_and_accuracy_ties_are_home(self):
        losses = probability_losses(np.array([1, 0, 1]), np.array([0.0, 1.0, 0.5]))
        np.testing.assert_allclose(losses[:, 0], [-np.log(1e-6), -np.log(1e-6), np.log(2)])
        np.testing.assert_array_equal(losses[:, 1], [1.0, 1.0, 0.25])
        np.testing.assert_array_equal(losses[:, 2], [0.0, 0.0, 1.0])

    def test_bootstrap_keeps_paired_contrasts_and_distinguishes_weighting(self):
        context = pd.DataFrame({"season_id": ["22021"] * 3 + ["22022"],
                                "game_date": ["2021-10-01"] * 3 + ["2022-10-01"]})
        values = np.array([[1, 4], [1, 4], [1, 4], [3, 6]])
        a = bootstrap_means(context, values, reps=10, method="blocks", block_days=14)
        b = bootstrap_means(context, values, reps=10, method="blocks", block_days=14,
                            equal_season=True)
        np.testing.assert_allclose(a, np.tile([1.5, 4.5], (10, 1)))
        np.testing.assert_allclose(b, np.tile([2, 5], (10, 1)))

    def test_brier_decomposition_exposes_binning_difference(self):
        labels = np.array([1, 0, 1, 0])
        probabilities = np.array([0.05, 0.09, 0.8, 1.0])
        bins, decomposition = reliability(labels, probabilities)
        self.assertEqual(len(bins), 10)
        self.assertEqual(sum(row["count"] for row in bins), 4)
        self.assertEqual(bins[9]["count"], 1)
        self.assertAlmostEqual(decomposition["brier_binned"], decomposition["reliability"]
                               - decomposition["resolution"] + decomposition["uncertainty"])
        self.assertNotAlmostEqual(decomposition["binning_difference"], 0)

    def test_hypotheses_use_matched_games_and_average_retrospective_losses(self):
        rows = []
        for game in range(4):
            for model in ("logistic", "boosted"):
                for recipe, p in zip(("strict", "current", "future", "full"),
                                     (0.6, 0.68, 0.7, 0.8 if model == "logistic" else 0.9)):
                    rows.append(self.row(game, "factorial", "P4", recipe, model, p, 42))
            rows.append(self.row(game, "retrospective", "PAST", "strict", "logistic", 0.7, 42))
            for seed, p in enumerate((0.55, 0.9), 42):
                rows.append(self.row(game, "retrospective", "RETROSPECTIVE", "strict", "logistic", p, seed))
        tables = analyze_predictions(pd.DataFrame(rows), hypothesis_reps=20,
                                     summary_reps=20, simulation_reps=0)
        result = tables["hypotheses"].set_index("hypothesis")
        self.assertAlmostEqual(result.loc["H1", "estimate"], np.log(0.8 / 0.6))
        self.assertAlmostEqual(result.loc["H2", "estimate"], np.log(np.sqrt(0.55 * 0.9) / 0.7))
        self.assertAlmostEqual(result.loc["H3", "estimate"], np.log(0.9 / 0.8))
        self.assertEqual(result.loc["H3", "decision"], "supported")

    @staticmethod
    def row(game, experiment, protocol, recipe, model, probability, seed):
        return {"season_id": "22021", "game_id": f"g{game}", "home_win": 1,
                "game_date": f"2021-10-{game+1:02d}", "experiment": experiment,
                "protocol": protocol, "recipe": recipe, "model": model,
                "probability": probability, "seed": seed, "fit_cutoff": "2021-01-01"}


if __name__ == "__main__":
    unittest.main()
