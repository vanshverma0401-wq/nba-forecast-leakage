"""Replay strict NBA forecasts from fixtures and separate completed outcomes."""

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from .draft import OUTPUT, _digest, _read_output, _verify_freeze
from .experiments import _pipeline
from .features import STRICT_FEATURES, _season_start


GAME_COLUMNS = ("game_id", "season_id", "game_date", "home_team_id", "away_team_id")
OUTCOME_COLUMNS = ("home_points", "away_points", "home_win")
REPLAY_DIR = Path("artifacts/followups/2026-12-07-pregame-replay")
MODELS = ("logistic", "boosted")


def _ordered(frame, *, fixture):
    required = list(GAME_COLUMNS if fixture else (*GAME_COLUMNS, *OUTCOME_COLUMNS))
    missing = set(required) - set(frame)
    extras = set(frame) - {*required, "neutral_site"} if fixture else set()
    if missing or extras:
        raise ValueError(f"Invalid {'fixture' if fixture else 'completed game'} fields. "
                         f"Missing {sorted(missing)}. Unexpected {sorted(extras)}.")
    columns = [*required, *(["neutral_site"] if "neutral_site" in frame else [])]
    ordered = frame[columns].copy()
    identity = list(GAME_COLUMNS)
    if ordered[identity].isna().any().any():
        raise ValueError("Game identifiers and dates must be present")
    ordered[identity] = ordered[identity].astype(str)
    ordered["game_date"] = pd.to_datetime(ordered.game_date, format="ISO8601").dt.normalize()
    if ordered.game_date.isna().any() or ordered.game_date.dt.tz is not None:
        raise ValueError("Game dates must be valid NBA dates without a timezone")
    if ordered.game_id.duplicated().any():
        raise ValueError("Each game ID must be unique in its input ledger")
    if (ordered.home_team_id == ordered.away_team_id).any():
        raise ValueError("Game teams must be distinct")
    appearances = pd.concat([ordered[["game_date", side]].rename(columns={side: "team"})
                             for side in ("home_team_id", "away_team_id")])
    if appearances.duplicated().any():
        raise ValueError("A team cannot have multiple games on the same NBA date")
    if "neutral_site" not in ordered:
        ordered["neutral_site"] = None
    return ordered.sort_values(["game_date", "game_id"]).itertuples(index=False)


def _neutral(flag):
    if pd.isna(flag):
        return 0
    if flag not in (0, 1, False, True):
        raise ValueError("neutral_site must be boolean, numeric 0/1, or missing")
    return int(flag)


@dataclass
class _History:
    wins: list[int] = field(default_factory=list)
    margin: float = 0.0
    dates: list[pd.Timestamp] = field(default_factory=list)

    def values(self, day):
        recent = self.wins[-10:]
        rest = min((day - self.dates[-1]).days - 1, 7) if self.dates else float("nan")
        denominator = len(self.wins) + 2
        return {"recent_win_rate": sum(recent) / len(recent) if recent else .5,
                "season_win_rate": (sum(self.wins) + 1) / denominator,
                "season_margin": self.margin / denominator,
                "rest": rest, "b2b": int(rest == 0),
                "four_in_six": int(1 + sum((day - date).days <= 5 for date in self.dates) >= 4),
                "history_missing": int(not self.dates)}


class _PregameState:
    def __init__(self):
        self.histories = defaultdict(_History)
        self.ratings = defaultdict(lambda: 1500.)
        self.active_year = None
        self.completed_ids = set()

    def _advance_season(self, season_id):
        year = _season_start(season_id)
        if self.active_year is not None and year != self.active_year:
            if year < self.active_year:
                raise ValueError("Season order must agree with NBA date order")
            weight = .75 ** (year - self.active_year)
            for team in self.ratings:
                self.ratings[team] = 1500 + weight * (self.ratings[team] - 1500)
            self.histories.clear()
        self.active_year = year

    def complete(self, game):
        self._advance_season(game.season_id)
        home, away = game.home_team_id, game.away_team_id
        home_points, away_points = float(game.home_points), float(game.away_points)
        if (not home_points.is_integer() or not away_points.is_integer()
                or min(home_points, away_points) < 0 or home_points == away_points
                or game.home_win not in (0, 1) or game.home_win != int(home_points > away_points)):
            raise ValueError(f"Scores and outcome disagree for completed game {game.game_id}")
        advantage = 0 if _neutral(game.neutral_site) else 65
        difference = self.ratings[home] - self.ratings[away]
        probability = 1 / (1 + 10 ** (-(difference + advantage) / 400))
        change = 20 * (game.home_win - probability)
        self.ratings[home] += change
        self.ratings[away] -= change
        margin = home_points - away_points
        for team, outcome, team_margin in ((home, game.home_win, margin), (away, 1 - game.home_win, -margin)):
            history = self.histories[team]
            history.wins.append(outcome)
            history.margin += team_margin
            history.dates.append(game.game_date)
        self.completed_ids.add(game.game_id)

    def predict_features(self, fixture):
        self._advance_season(fixture.season_id)
        if fixture.game_id in self.completed_ids:
            raise ValueError(f"Fixture {fixture.game_id} is already completed before its forecast date")
        home, away = fixture.home_team_id, fixture.away_team_id
        home_stats = self.histories[home].values(fixture.game_date)
        away_stats = self.histories[away].values(fixture.game_date)
        row = {key: getattr(fixture, key) for key in GAME_COLUMNS}
        row["game_date"] = fixture.game_date.date().isoformat()
        row.update(elo_diff=self.ratings[home] - self.ratings[away], neutral_site=_neutral(fixture.neutral_site))
        for name in ("recent_win_rate", "season_win_rate", "season_margin"):
            row[f"{name}_diff"] = home_stats[name] - away_stats[name]
        for side, stats in (("home", home_stats), ("away", away_stats)):
            row.update({f"{side}_{field}": stats[field] for field in ("rest", "b2b", "four_in_six", "history_missing")})
        return row


def replay_features(fixtures, completed_games):
    """Build strict features before each NBA date, with outcome-free fixture rows."""
    fixtures = _ordered(fixtures, fixture=True)
    completed = _ordered(completed_games, fixture=False)
    state = _PregameState()
    pending = next(completed, None)
    rows = []
    for fixture in fixtures:
        while pending is not None and pending.game_date < fixture.game_date:
            state.complete(pending)
            pending = next(completed, None)
        rows.append(state.predict_features(fixture))
    return pd.DataFrame(rows, columns=[*GAME_COLUMNS, *STRICT_FEATURES])


@dataclass
class PregameModel:
    model: str
    configuration: dict
    fit_cutoff: str
    train_count: int
    estimator: object

    def predict(self, features):
        if (pd.to_datetime(features.game_date) <= pd.Timestamp(self.fit_cutoff)).any():
            raise ValueError("Forecast dates must follow the model fit cutoff")
        with threadpool_limits(limits=1):
            return self.estimator.predict_proba(features[STRICT_FEATURES])[:, 1]


def fit_pregame(training, model, configuration, *, first_forecast_date):
    if model not in MODELS:
        raise ValueError(f"Pregame models must be one of {MODELS}")
    cutoff = pd.to_datetime(training.game_date).max()
    if pd.isna(cutoff) or cutoff >= pd.Timestamp(first_forecast_date):
        raise ValueError("Training must finish before the first forecast date to set the fit cutoff")
    estimator = _pipeline(model, configuration, training_count=len(training))
    with threadpool_limits(limits=1):
        estimator.fit(training[STRICT_FEATURES], training.home_win.astype(int))
    return PregameModel(model, configuration, cutoff.date().isoformat(), len(training), estimator)


def save_model(bundle, path):
    joblib.dump({**vars(bundle), "feature_columns": STRICT_FEATURES, "sklearn_version": sklearn.__version__}, path)


def load_model(path):
    payload = joblib.load(path)
    if payload.pop("feature_columns") != STRICT_FEATURES or payload.pop("sklearn_version") != sklearn.__version__:
        raise ValueError("Saved pregame model's feature contract or sklearn version differs")
    return PregameModel(**payload)


def reference_inputs(input_dir):
    _verify_freeze(input_dir)
    games = _read_output(input_dir / "games.csv.gz")
    features = _read_output(input_dir / "features.csv.gz")
    if set(games.game_id) != set(features.game_id):
        raise ValueError("Frozen outcome and feature ledgers contain different game IDs")
    predictions = _read_output(input_dir / "predictions_final.csv.gz")
    reference = predictions.query("experiment == 'protocol' and protocol == 'P4' and recipe == 'strict'")
    return games, features, reference


def reference_configuration(reference, model):
    values = reference.loc[reference.model == model, "configuration"].drop_duplicates()
    if len(values) != 1 or values.isna().any():
        raise ValueError(f"Expected one recorded P4 configuration for {model}")
    return json.loads(values.item())


def replay_study(input_dir, output_dir):
    games, features, reference = reference_inputs(input_dir)
    test_rows = features.loc[features.season_id == "22025"]
    target = games.set_index("game_id").loc[test_rows.game_id].reset_index()
    fixtures = target[[*GAME_COLUMNS, "neutral_site"]]
    rebuilt = replay_features(fixtures, games)
    reference_features = test_rows.set_index("game_id").loc[rebuilt.game_id]
    np.testing.assert_allclose(rebuilt[STRICT_FEATURES], reference_features[STRICT_FEATURES], rtol=0, atol=1e-12)
    train = features.loc[features.season_id < "22025"]
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Choose an empty output directory for a pregame replay")
    output_dir.mkdir(parents=True, exist_ok=True)
    rows, model_manifest = [], {}
    for model in MODELS:
        bundle = fit_pregame(train, model, reference_configuration(reference, model),
                             first_forecast_date=rebuilt.game_date.min())
        model_path = output_dir / f"{model}.joblib"
        save_model(bundle, model_path)
        probability = load_model(model_path).predict(rebuilt)
        saved = reference.loc[reference.model == model].set_index("game_id").loc[rebuilt.game_id, "probability"]
        np.testing.assert_allclose(probability, saved, rtol=1e-11, atol=1e-12)
        rows.append(rebuilt[list(GAME_COLUMNS)].assign(model=model, probability=probability))
        model_manifest[model] = {"sha256": _digest(model_path), "fit_cutoff": bundle.fit_cutoff,
                                 "train_count": bundle.train_count, "configuration": bundle.configuration,
                                 "max_probability_error": float(np.max(np.abs(probability - saved)))}
    rebuilt.to_csv(output_dir / "pregame_features.csv.gz", index=False)
    pd.concat(rows, ignore_index=True).to_csv(output_dir / "predictions.csv.gz", index=False)
    metadata = {"test_games": len(rebuilt), "strict_feature_columns": STRICT_FEATURES,
                "cutoff": "Strictly earlier NBA dates", "models": model_manifest,
                "inputs_sha256": {name: _digest(input_dir / name) for name in
                                  ("games.csv.gz", "features.csv.gz", "predictions_final.csv.gz", "freeze.json")},
                "output_sha256": {name: _digest(output_dir / name) for name in
                                  ("pregame_features.csv.gz", "predictions.csv.gz")}}
    (output_dir / "replay.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Replayed {len(rebuilt):,} games for both strict models and matched frozen P4 forecasts.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default=OUTPUT, type=Path)
    parser.add_argument("--output-dir", default=REPLAY_DIR, type=Path)
    args = parser.parse_args(argv)
    replay_study(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
