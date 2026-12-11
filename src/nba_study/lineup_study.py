"""Lock eligible lineup features and advance the three-arm prospective comparison."""

from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from requests.exceptions import RequestException

from .draft import OUTPUT as DRAFT_DIR
from .lineup_capture import OUTPUT as CAPTURE_DIR
from .lineup_comparison import (EVAL_MIN_DATES, EVAL_MIN_GAMES, TRAIN_MIN_DATES, TRAIN_MIN_GAMES,
                                evaluate_lineup_comparison, fit_lineup_comparison, predict_lineup_comparison)
from .lineup_reconciliation import reconcile_baseline
from .pregame_live import LOG_URL, PILOT_DIR, _request, _snapshot, fixture_inventory, verified_outcomes, verify_pilot_artifacts
from .pregame_replay import GAME_COLUMNS, OUTCOME_COLUMNS, load_model, reference_inputs, replay_features
from .starter_continuity import STUDY_DIR, build_continuity


def _now():
    return datetime.now(timezone.utc)


def _read(path):
    return json.loads(path.read_bytes())


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _record_hash(data):
    bytes_ = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return sha256(bytes_).hexdigest()


def _publish_once(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".publish-") as staging:
        file = Path(staging) / "data.json"
        file.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        os.link(file, path)


def record_capture(capture_path, game_ids):
    """Daily collector callback. Issue a feature row only during its live window."""
    path = Path(capture_path)
    day = path.parent.parent
    destinations = {key: day / f"study-{key}" for key in game_ids}
    saved = []
    for key, directory in destinations.items():
        if directory.exists():
            row = _read(directory / "study_forecast.json")
            if row["game_id"] != key or _digest(directory / "baseline_forecast.json") != row["baseline_sha256"]:
                raise ValueError(f"Existing prospective feature row is inconsistent for {key}")
            saved.append(key)
    outstanding = [key for key, directory in destinations.items() if not directory.exists()]
    if not outstanding:
        return {"saved": saved, "excluded": {}}
    rows, excluded = build_continuity(path, outstanding)
    if not rows:
        return {"saved": saved, "excluded": excluded}
    capture = _read(path)
    document = _read(path.parent / capture["sources"]["schedule"]["filename"])
    year = int(document["leagueSchedule"]["seasonYear"].split("-")[0])
    inventory = fixture_inventory(document, year)
    confirmed = inventory.loc[inventory.game_date.lt(capture["nba_date"]) & inventory.status.eq(3) & ~inventory.postponed]
    try:
        logs = _request("logs", year)
        current = verified_outcomes(confirmed, logs[0], require_all=True)
    except (RequestException, ValueError) as error:
        excluded.update({key: f"Pregame team logs unavailable: {error}" for key in rows})
        return {"saved": saved, "excluded": excluded}
    original = verify_pilot_artifacts(PILOT_DIR, input_dir=DRAFT_DIR)
    pilot = _read(PILOT_DIR / "pilot.json")
    model = load_model(PILOT_DIR / "logistic.joblib")
    historical, _, _ = reference_inputs(DRAFT_DIR)
    fields = [*GAME_COLUMNS, *OUTCOME_COLUMNS, "neutral_site"]
    targets = inventory.loc[inventory.game_id.isin(rows), [*GAME_COLUMNS, "neutral_site"]]
    pregame = replay_features(targets, pd.concat([historical[fields], current[fields]], ignore_index=True))
    probabilities = dict(zip(pregame.game_id, model.predict(pregame)))
    captured = {game["game_id"]: game for game in capture["games"]}
    fitted_path = STUDY_DIR / "model.json"
    fitted = _read(fitted_path) if fitted_path.exists() else None
    for game_id, row in rows.items():
        try:
            game = captured[game_id]
            cutoff = pd.Timestamp(row["cutoff_utc"])
            if pd.Timestamp(logs[2]) >= cutoff or pd.Timestamp(_now()) >= cutoff:
                raise ValueError("Team logs or feature processing reached the cutoff")
            destination = destinations[game_id]
            with TemporaryDirectory(dir=day, prefix=".lineup-study-") as folder:
                staged = Path(folder) / "row"
                staged.mkdir()
                logs_source = _snapshot(staged, "game_logs", logs, LOG_URL)
                pregame.loc[pregame.game_id.eq(game_id)].to_csv(staged / "pregame_features.csv", index=False)
                now = _now()
                if pd.Timestamp(now) >= cutoff:
                    raise ValueError("Baseline forecast reached the cutoff")
                forecast_utc = now.isoformat()
                probability = float(probabilities[game_id])
                row.update(forecast_utc=forecast_utc, baseline_home_win_probability=probability)
                baseline = {
                    "game_id": game_id, "matchup": game["matchup"], "forecast_utc": forecast_utc,
                    "cutoff_utc": row["cutoff_utc"], "scheduled_tipoff_utc": game["scheduled_tipoff_utc"],
                    "baseline_home_win_probability": probability, "new_model_fits": 0,
                    "model_sha256": pilot["model_sha256"], "original_model_manifest_sha256": original["pilot_manifest_sha256"],
                    "capture_path": str(path.relative_to(day)), "capture_sha256": row["capture_sha256"],
                    "verified_prior_current_season_games": len(current), "game_logs_source": logs_source,
                    "pregame_features_sha256": _digest(staged / "pregame_features.csv"),
                    "continuity_row_sha256": _record_hash(row),
                    "role": "Frozen logistic benchmark for lineup collection",
                }
                base_file = staged / "baseline_forecast.json"
                base_file.write_text(json.dumps(baseline, indent=2) + "\n")
                prediction = None
                if fitted is not None and row["nba_date"] > fitted["last_training_nba_date"]:
                    prediction = predict_lineup_comparison(row, fitted)
                evidence = {**row, "baseline_sha256": _digest(base_file), "comparison_forecast": prediction}
                (staged / "study_forecast.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
                if pd.Timestamp(_now()) >= cutoff:
                    raise ValueError("Forecast evidence was not saved before the cutoff")
                staged.rename(destination)
            saved.append(game_id)
        except (ValueError, OSError) as error:
            excluded[game_id] = str(error)
    return {"saved": saved, "excluded": excluded}


def _settled(directory, row):
    baseline = directory / "baseline_forecast.json"
    if _digest(baseline) != row["baseline_sha256"]:
        raise ValueError("Frozen baseline changed")
    source = _read(baseline)
    if (source["game_id"] != row["game_id"] or source["forecast_utc"] != row["forecast_utc"]
            or source["baseline_home_win_probability"] != row["baseline_home_win_probability"]):
        raise ValueError("Study feature row disagrees with its locked baseline")
    feature = {key: value for key, value in row.items() if key not in ("baseline_sha256", "comparison_forecast")}
    if _record_hash(feature) != source["continuity_row_sha256"]:
        raise ValueError("Starter-continuity evidence changed after the forecast")
    cutoff = pd.Timestamp(row["cutoff_utc"])
    for side in ("home", "away"):
        for receipt in row[side]["prior_games"]:
            if (pd.Timestamp(receipt["source_retrieved_at_utc"]) >= cutoff
                    or _digest(Path(receipt["source_path"])) != receipt["source_sha256"]):
                raise ValueError("Earlier starter source failed its locked time or checksum")
    if row["historical_demo"] or pd.Timestamp(source["scheduled_tipoff_utc"]) >= pd.Timestamp(_now()):
        return None
    for path in sorted(directory.glob("reconciliations/*/reconciliation.json"), reverse=True):
        result = _read(path)
        if result["resolution"] == "scored":
            outcomes_path = path.parent / "outcomes.csv"
            if (result["game_id"] != row["game_id"]
                    or result["artifact_verification"]["baseline_sha256"] != row["baseline_sha256"]
                    or _digest(outcomes_path) != result["outcomes_sha256"]
                    or any(_digest(path.parent / f"{role}.json") != result["sources"][role]["sha256"]
                           for role in ("schedule", "logs"))):
                raise ValueError("Settled game proof disagrees with its locked artifacts")
            values = pd.read_csv(outcomes_path, dtype={"game_id": str}).to_dict("records")
            if len(values) != 1 or any(values[0][key] != result[key] for key in ("game_id", "resolution", *OUTCOME_COLUMNS)):
                raise ValueError("Saved final disagrees with the reconciled outcome row")
            return {"game_id": row["game_id"], "home_win": result["home_win"],
                    "settled_at_utc": result["checked_at_utc"]}
        if result["resolution"] in {"fixture_changed", "not_listed"}:
            return None
        break
    _, result = reconcile_baseline(baseline)
    if result["resolution"] != "scored":
        return None
    return {"game_id": row["game_id"], "home_win": result["home_win"], "settled_at_utc": result["checked_at_utc"]}


def _enough(pairs, min_games, min_dates):
    return len(pairs) >= min_games and len({features["nba_date"] for features, _ in pairs}) >= min_dates


def advance_study():
    """Settle available games, freeze the two adjustments, or report the paired holdout."""
    model_path = STUDY_DIR / "model.json"
    comparison_path = STUDY_DIR / "comparison.json"
    marker = STUDY_DIR / "comparison_complete.json"
    if marker.exists():
        receipt = _read(marker)
        if (receipt.get("comparison_path") != comparison_path.name or not comparison_path.is_file()
                or receipt.get("comparison_sha256") != _digest(comparison_path)):
            raise ValueError("The comparison completion receipt does not match its saved report")
        return {"status": "comparison_complete", "report": str(comparison_path)}
    model = _read(model_path) if model_path.exists() else None
    pairs, failures = [], {}
    for path in sorted(CAPTURE_DIR.glob("*/study-*/study_forecast.json")):
        try:
            row = _read(path)
            outcome = _settled(path.parent, row)
            if outcome is not None:
                pairs.append((row, outcome))
        except (ValueError, OSError, KeyError) as error:
            failures[path.parent.name] = str(error)
    holdout = [(row["comparison_forecast"], outcome) for row, outcome in pairs
               if row["comparison_forecast"] is not None]
    status = {"settled_feature_games": len(pairs), "settled_feature_dates": len({row["nba_date"] for row, _ in pairs}),
              "settled_holdout_games": len(holdout), "settled_holdout_dates": len({row["nba_date"] for row, _ in holdout}),
              "excluded": failures}
    if model is None:
        if _enough(pairs, TRAIN_MIN_GAMES, TRAIN_MIN_DATES):
            features, outcomes = zip(*pairs)
            fitted = fit_lineup_comparison(features, outcomes)
            _publish_once(model_path, fitted)
            status["status"] = "fit_locked"
        else:
            status["status"] = "collecting_training_games"
    elif _enough(holdout, EVAL_MIN_GAMES, EVAL_MIN_DATES):
        predictions, outcomes = zip(*holdout)
        report = evaluate_lineup_comparison(predictions, outcomes, model)
        if comparison_path.exists():
            if _read(comparison_path) != report:
                raise ValueError("Existing prospective comparison differs from the replay")
        else:
            _publish_once(comparison_path, report)
        _publish_once(marker, {"comparison_path": comparison_path.name, "comparison_sha256": _digest(comparison_path)})
        status.update(status="comparison_complete", report=str(comparison_path))
    else:
        status["status"] = "collecting_holdout_games"
    print(json.dumps(status, indent=2))
    return status


if __name__ == "__main__":
    advance_study()
