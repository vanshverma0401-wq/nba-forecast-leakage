"""Fit and score a prospectively locked comparison of three forecast arms."""

from datetime import date, datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import root
from scipy.special import expit, logit

from .inference import probability_losses


INJURY = "late_out_difference"
LINEUP = "starter_continuity_difference"
ARMS = {"A": (), "B": (INJURY,), "C": (INJURY, LINEUP)}
RIDGE_LAMBDA = 1.0
TRAIN_MIN_GAMES, TRAIN_MIN_DATES = 75, 8
EVAL_MIN_GAMES, EVAL_MIN_DATES = 100, 10
BOOTSTRAP_REPS, BOOTSTRAP_SEED = 2000, 42
LEAD_TIME = pd.Timedelta(minutes=15)
OUTCOME_FIELDS = {"home_win", "home_points", "away_points", "settled_at_utc"}
METRICS = ("log_loss", "brier")
CONTRASTS = (("A", "B"), ("A", "C"), ("B", "C"))


def _now():
    return pd.Timestamp(datetime.now(timezone.utc))


def _utc(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError("Forecast, cutoff, fit and result timestamps need explicit timezones")
    return stamp.tz_convert("UTC")


def _hash(data):
    content = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(content.encode()).hexdigest()


def _check_hash(data, field):
    unsigned = {name: value for name, value in data.items() if name != field}
    if data.get(field) != _hash(unsigned):
        raise ValueError(f"Invalid or changed {field} hash")


def _game_id(value):
    if not isinstance(value, str) or len(value) != 10 or not value.isascii() or not value.isdecimal():
        raise ValueError("Game IDs must retain the ten-character NBA identifier")
    return value


def _feature(row):
    if OUTCOME_FIELDS.intersection(row):
        raise ValueError("Forecast inputs cannot contain outcome fields")
    nba_date = date.fromisoformat(row["nba_date"]).isoformat()
    if nba_date != row["nba_date"]:
        raise ValueError("Use an ISO NBA calendar date")
    forecast, cutoff = _utc(row["forecast_utc"]), _utc(row["cutoff_utc"])
    if forecast >= cutoff:
        raise ValueError("The forecast must precede the lineup cutoff")
    baseline = float(row["baseline_home_win_probability"])
    if not 0 < baseline < 1:
        raise ValueError("Baseline home-win probability must be strictly between zero and one")
    injuries, starters = float(row[INJURY]), float(row[LINEUP])
    if not injuries.is_integer() or not starters.is_integer() or abs(starters) > 5:
        raise ValueError("Out and starter-continuity differences must be valid integer counts")
    return {"game_id": _game_id(row["game_id"]), "nba_date": nba_date, "cutoff_utc": cutoff.isoformat(),
            "forecast_utc": forecast.isoformat(), "baseline_home_win_probability": baseline,
            INJURY: int(injuries), LINEUP: int(starters)}


def _outcome(row):
    if row["home_win"] not in (0, 1):
        raise ValueError("Settled outcomes must contain a binary home-win label")
    return {"game_id": _game_id(row["game_id"]), "home_win": int(row["home_win"]),
            "settled_at_utc": _utc(row["settled_at_utc"]).isoformat()}


def _paired(predictors, outcomes, checked_at):
    keys = [row["game_id"] for row in predictors]
    settled = {_game_id(row["game_id"]): row for row in outcomes}
    if len(set(keys)) != len(keys) or len(settled) != len(outcomes) or set(keys) != settled.keys():
        raise ValueError("Every forecast must pair with exactly one settled outcome on the same game ID")
    ordered = []
    for row in predictors:
        result = settled[row["game_id"]]
        settled_at = _utc(result["settled_at_utc"])
        if not _utc(row["cutoff_utc"]) + LEAD_TIME < settled_at <= checked_at:
            raise ValueError("Settled outcomes must arrive after scheduled tipoff and be available now")
        ordered.append(result)
    return ordered


def _ridge(features, labels, offset):
    """Minimize summed Bernoulli log loss plus lambda times the squared norm over two."""
    def gradient(beta):
        probabilities = expit(offset + features @ beta)
        return features.T @ (probabilities - labels) + RIDGE_LAMBDA * beta

    def hessian(beta):
        probabilities = expit(offset + features @ beta)
        weights = probabilities * (1 - probabilities)
        return features.T @ (features * weights[:, None]) + RIDGE_LAMBDA * np.eye(features.shape[1])

    solution = root(gradient, np.zeros(features.shape[1]), jac=hessian)
    if not np.isfinite(solution.x).all() or np.max(np.abs(gradient(solution.x))) > 1e-7:
        raise ValueError("The ridge offset fit did not converge")
    return solution.x


def fit_lineup_comparison(feature_rows, outcome_rows):
    """Fit the two fixed offset models after the common prospective cohort settles."""
    features = sorted((_feature(row) for row in feature_rows), key=lambda row: row["game_id"])
    outcomes = [_outcome(row) for row in outcome_rows]
    dates = sorted({row["nba_date"] for row in features})
    if len(features) < TRAIN_MIN_GAMES or len(dates) < TRAIN_MIN_DATES:
        raise ValueError("The lineup fit requires at least 75 settled games across 8 NBA dates")
    settled = _paired(features, outcomes, _utc(_now()))
    labels = np.array([row["home_win"] for row in settled], dtype=float)
    offset = logit([row["baseline_home_win_probability"] for row in features])
    coefficients = {}
    for arm in ("B", "C"):
        columns = ARMS[arm]
        matrix = np.array([[row[field] for field in columns] for row in features], dtype=float)
        coefficients[arm] = dict(zip(columns, _ridge(matrix, labels, offset).tolist(), strict=True))
    model = {
        "schema_version": 1, "kind": "prospective_nba_lineup_logistic_offset",
        "fitted_at_utc": _utc(_now()).isoformat(), "ridge_lambda": RIDGE_LAMBDA, "intercept_fitted": False,
        "coefficient_fit_loss": "sum_log_loss_plus_lambda_times_coefficient_norm_squared_over_two",
        "coefficients": coefficients, "training_games": len(features),
        "training_game_ids": [row["game_id"] for row in features], "training_nba_dates": dates,
        "last_training_nba_date": dates[-1], "latest_training_outcome_at_utc": max(
            _utc(row["settled_at_utc"]) for row in settled).isoformat(),
        "training_features_sha256": _hash(features), "training_outcomes_sha256": _hash(settled),
        "fitter_source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    model["model_sha256"] = _hash(model)
    return model


def _model_check(model):
    _check_hash(model, "model_sha256")
    if (model.get("schema_version") != 1 or model.get("ridge_lambda") != RIDGE_LAMBDA
            or model.get("intercept_fitted") is not False
            or model.get("training_games", 0) < TRAIN_MIN_GAMES
            or len(model.get("training_nba_dates", ())) < TRAIN_MIN_DATES
            or _utc(model["latest_training_outcome_at_utc"]) > _utc(model["fitted_at_utc"])):
        raise ValueError("The model does not meet the locked fitting design")


def _prediction(feature, model, issued):
    if (_utc(model["fitted_at_utc"]) >= _utc(feature["forecast_utc"])
            or feature["game_id"] in model["training_game_ids"]
            or feature["nba_date"] <= model["last_training_nba_date"]):
        raise ValueError("Evaluation forecasts must follow fitting and use new games on later NBA dates")
    if not _utc(feature["forecast_utc"]) <= issued < _utc(feature["cutoff_utc"]):
        raise ValueError("The prediction must be issued before the lineup cutoff and after the input forecast time")
    baseline = feature["baseline_home_win_probability"]
    prediction = {**feature, "prediction_issued_at_utc": issued.isoformat(),
                  "model_sha256": model["model_sha256"], "probability_a": baseline}
    for arm in ("B", "C"):
        shift = sum(model["coefficients"][arm][name] * feature[name] for name in ARMS[arm])
        prediction[f"probability_{arm.lower()}"] = float(expit(logit(baseline) + shift)) if shift else baseline
    return prediction


def predict_lineup_comparison(feature_row, model_manifest):
    """Issue and fingerprint an outcome-free comparison row before its own deadline."""
    feature = _feature(feature_row)
    _model_check(model_manifest)
    prediction = _prediction(feature, model_manifest, _utc(_now()))
    prediction["prediction_sha256"] = _hash(prediction)
    return prediction


def _paired_intervals(dates, arm_losses):
    differences = np.array([arm_losses[left] - arm_losses[right] for left, right in CONTRASTS])
    days, day_idx = np.unique(dates, return_inverse=True)
    daily_total = np.zeros((len(days), len(CONTRASTS), len(METRICS)))
    np.add.at(daily_total, day_idx, differences.transpose(1, 0, 2))
    daily_games = np.bincount(day_idx)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sample = rng.integers(len(days), size=(BOOTSTRAP_REPS, len(days)))
    sampled_games = daily_games[sample].sum(axis=1)
    sampled_mean = daily_total[sample].sum(axis=1) / sampled_games[:, None, None]
    lower, upper = np.quantile(sampled_mean, [0.025, 0.975], axis=0)
    estimates = differences.mean(axis=1)
    return {
        f"{left}_minus_{right}": {
            metric: {"estimate": float(estimates[i, j]), "lower_95": float(lower[i, j]),
                     "upper_95": float(upper[i, j])} for j, metric in enumerate(METRICS)
        } for i, (left, right) in enumerate(CONTRASTS)
    }


def evaluate_lineup_comparison(locked_rows, outcome_rows, model_manifest):
    """Score all three locked arms on the same later games and report every contrast."""
    _model_check(model_manifest)
    rows = sorted(locked_rows, key=lambda row: row["game_id"])
    dates = [row["nba_date"] for row in rows]
    if len(rows) < EVAL_MIN_GAMES or len(set(dates)) < EVAL_MIN_DATES:
        raise ValueError("Evaluation requires at least 100 settled games across 10 later NBA dates")
    for row in rows:
        _check_hash(row, "prediction_sha256")
        if row["model_sha256"] != model_manifest["model_sha256"]:
            raise ValueError("All evaluation forecasts must use the one frozen model")
        feature = _feature(row)
        expected = _prediction(feature, model_manifest, _utc(row["prediction_issued_at_utc"]))
        if any(expected[name] != row[name] for name in expected):
            raise ValueError("A saved evaluation forecast does not reproduce from the frozen model")
    outcomes = _paired(rows, [_outcome(row) for row in outcome_rows], _utc(_now()))
    labels = [row["home_win"] for row in outcomes]
    losses = {arm: probability_losses(labels, [row[f"probability_{arm.lower()}"] for row in rows])[:, :2]
              for arm in ARMS}
    return {
        "scope": "preliminary_paired_prospective_evaluation",
        "games": len(rows), "nba_dates": len(set(dates)), "first_nba_date": min(dates), "last_nba_date": max(dates),
        "model_sha256": model_manifest["model_sha256"], "prediction_rows_sha256": _hash(rows),
        "outcome_rows_sha256": _hash(outcomes),
        "score_by_arm": {arm: dict(zip(METRICS, values.mean(axis=0).tolist(), strict=True))
                         for arm, values in losses.items()},
        "paired_differences": _paired_intervals(dates, losses),
        "interval_method": {"method": "paired_NBA_date_cluster_percentile", "confidence": 0.95,
                            "replicates": BOOTSTRAP_REPS, "seed": BOOTSTRAP_SEED,
                            "interpretation": "Descriptive uncertainty conditional on the frozen fits"},
        "contrast_direction": "Positive means the second arm has lower loss",
    }
