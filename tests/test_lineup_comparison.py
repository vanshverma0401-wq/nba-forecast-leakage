from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from nba_study import lineup_comparison as comparison


def cohort(first_day, days, games_per_day=10, *, first_id=1):
    features, outcomes = [], []
    for index in range(days * games_per_day):
        day = date.fromisoformat(first_day) + timedelta(days=index // games_per_day)
        game_id = f"00226{first_id + index:05d}"
        features.append({
            "game_id": game_id, "nba_date": day.isoformat(), "cutoff_utc": f"{day}T22:15:00Z",
            "forecast_utc": f"{day}T22:05:00Z", "baseline_home_win_probability": 0.53,
            "late_out_difference": index % 5 - 2, "starter_continuity_difference": index % 7 - 3,
        })
        outcomes.append({"game_id": game_id, "home_win": int(index % 5 >= 2),
                         "settled_at_utc": f"{day + timedelta(days=1)}T01:00:00Z"})
    return features, outcomes


def fitted(monkeypatch):
    features, outcomes = cohort("2026-10-01", 8)
    monkeypatch.setattr(comparison, "_now", lambda: pd.Timestamp("2026-10-09T02:00:00Z"))
    return features, outcomes, comparison.fit_lineup_comparison(features, outcomes)


def test_fit_requires_enough_games_and_dates(monkeypatch):
    features, outcomes = cohort("2026-10-01", 7, games_per_day=11)
    monkeypatch.setattr(comparison, "_now", lambda: pd.Timestamp("2026-10-09T02:00:00Z"))
    with pytest.raises(ValueError, match="75.*8"):
        comparison.fit_lineup_comparison(features, outcomes)


def test_fixed_offset_ridge_coefficients_satisfy_the_score_equation(monkeypatch):
    features, outcomes, model = fitted(monkeypatch)
    x = np.array([[row["late_out_difference"], row["starter_continuity_difference"]] for row in features])
    y = np.array([row["home_win"] for row in outcomes])
    for arm, columns in (("B", ["late_out_difference"]), ("C", ["late_out_difference", "starter_continuity_difference"])):
        matrix = x[:, :len(columns)]
        beta = np.array([model["coefficients"][arm][name] for name in columns])
        residual = matrix.T @ (expit(logit(0.53) + matrix @ beta) - y) + beta
        np.testing.assert_allclose(residual, 0, atol=1e-7)
    assert model["training_game_ids"] == [row["game_id"] for row in features]
    assert model["fitted_at_utc"] == "2026-10-09T02:00:00+00:00"


def test_prediction_rejects_outcomes_lateness_and_model_mutation(monkeypatch):
    _, _, model = fitted(monkeypatch)
    row = cohort("2026-10-09", 1, first_id=101)[0][0]
    monkeypatch.setattr(comparison, "_now", lambda: pd.Timestamp("2026-10-09T22:10:00Z"))
    locked = comparison.predict_lineup_comparison(row, model)
    assert locked["probability_a"] == row["baseline_home_win_probability"]
    with pytest.raises(ValueError, match="outcome"):
        comparison.predict_lineup_comparison({**row, "home_win": 1}, model)
    with pytest.raises(ValueError, match="hash"):
        comparison.predict_lineup_comparison(row, {**model, "fitted_at_utc": "2026-10-01T12:15:00Z"})
    monkeypatch.setattr(comparison, "_now", lambda: pd.Timestamp("2026-10-09T22:15:00Z"))
    with pytest.raises(ValueError, match="cutoff"):
        comparison.predict_lineup_comparison(row, model)


def test_same_game_evaluation_requires_100_later_locked_games(monkeypatch):
    _, _, model = fitted(monkeypatch)
    features, outcomes = cohort("2026-10-09", 10, first_id=101)
    predictions = []
    for row in features:
        monkeypatch.setattr(comparison, "_now", lambda: pd.Timestamp(row["forecast_utc"]))
        predictions.append(comparison.predict_lineup_comparison(row, model))
    monkeypatch.setattr(comparison, "_now", lambda: pd.Timestamp("2026-10-19T02:00:00Z"))
    with pytest.raises(ValueError, match="100.*10"):
        comparison.evaluate_lineup_comparison(predictions[:-1], outcomes[:-1], model)
    report = comparison.evaluate_lineup_comparison(predictions, outcomes, model)
    assert report["games"] == 100 and report["nba_dates"] == 10
    assert set(report["score_by_arm"]) == {"A", "B", "C"}
    assert set(report["paired_differences"]) == {"A_minus_B", "A_minus_C", "B_minus_C"}
    assert report["paired_differences"]["A_minus_B"]["log_loss"]["estimate"] == pytest.approx(
        report["score_by_arm"]["A"]["log_loss"] - report["score_by_arm"]["B"]["log_loss"])
    with pytest.raises(ValueError, match="hash"):
        comparison.evaluate_lineup_comparison([{**predictions[0], "probability_a": .9}, *predictions[1:]],
                                              outcomes, model)
