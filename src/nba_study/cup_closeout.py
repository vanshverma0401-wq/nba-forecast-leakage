"""Verify and settle the single frozen Spurs–Celtics Cup demonstration."""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import requests

from .draft import OUTPUT as DRAFT_DIR
from .features import STRICT_FEATURES
from .pregame_live import PILOT_DIR, SCHEDULE_URL, _request
from .pregame_replay import GAME_COLUMNS, OUTCOME_COLUMNS, load_model, replay_features


CUP_DIR = Path("artifacts/followups/cup-final-2026-12-11")
FORECAST_SHA256 = "8d29e06c9b3c97c7c1397ec4828760fb3b73cf0ce75a2bc483769b5cac33983f"
GAME_ID = "0062600001"
BOX_URL = f"https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{GAME_ID}.json"


def _now():
    return datetime.now(timezone.utc)


def _utc(value):
    stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        raise ValueError("Cup timestamps require an explicit timezone")
    return stamp.astimezone(timezone.utc)


def _bound(path, expected):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Frozen Cup input hash differs: {Path(path).name}")
    return raw


def _table(path):
    return pd.read_csv(path, dtype={key: str for key in GAME_COLUMNS}, low_memory=False)


def _schedule_game(document):
    if document["leagueSchedule"]["seasonYear"] != "2026-27":
        raise ValueError("Cup schedule has the wrong season")
    games = [game for day in document["leagueSchedule"]["gameDates"] for game in day["games"]
             if str(game["gameId"]) == GAME_ID]
    if len(games) != 1:
        raise ValueError("Cup game is missing or duplicated in the official schedule")
    return games[0]


def _same_fixture(game, forecast, *, schedule):
    fixture = forecast["fixture"]
    if (str(game.get("gameId")) != fixture["game_id"]
            or any(str(game[f"{side}Team"]["teamId"]) != fixture[f"{side}_team_id"] for side in ("home", "away"))):
        return False
    if schedule:
        return (str(game["gameDateEst"])[:10] == fixture["game_date"]
                and _utc(game["gameDateTimeUTC"]) == _utc(forecast["scheduled_tipoff_utc"])
                and game.get("isNeutral") is True
                and game.get("postponedStatus") in (None, "", "A", "N"))
    return "gameTimeUTC" not in game or _utc(game["gameTimeUTC"]) == _utc(forecast["scheduled_tipoff_utc"])


def _verify_forecast():
    forecast = json.loads(_bound(CUP_DIR / "forecast.json", FORECAST_SHA256))
    fixture = forecast["fixture"]
    tip, cutoff, issued = (_utc(forecast[key]) for key in ("scheduled_tipoff_utc", "cutoff_utc", "forecast_utc"))
    probability = forecast["home_win_probability"]
    if (fixture["game_id"] != GAME_ID or fixture["season_id"] != "22026" or fixture["neutral_site"] is not True
            or forecast["paired_study_eligible"] is not False or forecast["new_model_fits"] != 0
            or cutoff != tip - timedelta(minutes=15) or not issued < cutoff
            or isinstance(probability, bool) or not isinstance(probability, (float, int)) or not 0 < probability < 1):
        raise ValueError("Frozen Cup forecast violates its standalone pregame contract")
    for name in ("schedule", "confirmation", "logs"):
        source = forecast["sources"][name]
        raw = _bound(CUP_DIR / f"{name}.json", source["sha256"])
        if _utc(source["retrieved_at_utc"]) > issued:
            raise ValueError("Original Cup source was retrieved after forecast issuance")
        if name != "logs":
            game = _schedule_game(json.loads(raw))
            if not _same_fixture(game, forecast, schedule=True) or game["gameStatus"] != 1:
                raise ValueError("Original schedule does not verify the frozen pregame Cup fixture")
    bindings = [(CUP_DIR / "history.csv", "history_sha256"),
                (CUP_DIR / "pregame_features.csv", "pregame_features_sha256"),
                (DRAFT_DIR / "games.csv.gz", "historical_games_sha256"),
                (PILOT_DIR / "logistic.joblib", "model_sha256"),
                (PILOT_DIR / "pilot.json", "original_model_manifest_sha256")]
    for path, field in bindings:
        _bound(path, forecast[field])
    pilot = json.loads((PILOT_DIR / "pilot.json").read_bytes())
    if pilot["model_sha256"] != forecast["model_sha256"]:
        raise ValueError("Cup model and original model manifest disagree")
    historical = _table(DRAFT_DIR / "games.csv.gz")
    history = _table(CUP_DIR / "history.csv")
    if (history.game_date.ge(fixture["game_date"]).any() or historical.game_date.ge(fixture["game_date"]).any()
            or not history.game_id.str.startswith("00226").all() or not history.season_id.eq("22026").all()):
        raise ValueError("Frozen Cup history includes current/future or nonregular outcomes")
    columns = [*GAME_COLUMNS, *OUTCOME_COLUMNS, "neutral_site"]
    rebuilt = replay_features(pd.DataFrame([fixture]), pd.concat([historical[columns], history[columns]], ignore_index=True))
    saved = _table(CUP_DIR / "pregame_features.csv")
    pd.testing.assert_frame_equal(saved, rebuilt, check_dtype=False, check_exact=False, rtol=0, atol=1e-12)
    model = load_model(PILOT_DIR / "logistic.joblib")
    error = abs(float(model.predict(saved)[0]) - probability)
    if not np.isfinite(error) or error > 1e-12:
        raise ValueError("Frozen Cup model does not reproduce the saved probability")
    return forecast, {"forecast_manifest_sha256": FORECAST_SHA256, "model_sha256": forecast["model_sha256"],
                      "pregame_features_sha256": forecast["pregame_features_sha256"],
                      "replayed_probability_absolute_error": error, "current_history_games": len(history)}


def _fetch_schedule():
    document, raw, received, parameters = _request("schedule", 2026)
    return document, raw, {"url": SCHEDULE_URL, "retrieved_at_utc": received, "parameters": parameters}


def _fetch_boxscore():
    response = requests.get(BOX_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=(5, 15))
    response.raise_for_status()
    raw = response.content
    receipt = {"url": BOX_URL, "retrieved_at_utc": _now().isoformat(), "http_status": response.status_code,
               "headers": {key: response.headers[key] for key in ("Date", "Last-Modified", "ETag") if key in response.headers}}
    return json.loads(raw), raw, receipt


def _fresh(receipt, name, forecast, checked):
    expected = SCHEDULE_URL if name == "schedule" else BOX_URL
    if receipt["url"] != expected or not _utc(forecast["scheduled_tipoff_utc"]) <= _utc(receipt["retrieved_at_utc"]) <= checked:
        raise ValueError(f"Official {name} receipt is not a fresh post-tip observation")


def _score(value):
    if isinstance(value, bool):
        raise ValueError("NBA score is not an integer")
    number = float(value)
    if not math.isfinite(number) or not number.is_integer() or number < 0:
        raise ValueError("NBA score is not a nonnegative integer")
    return int(number)


def _final(schedule, boxscore, forecast):
    game, box = _schedule_game(schedule), boxscore["game"]
    if not _same_fixture(game, forecast, schedule=True) or not _same_fixture(box, forecast, schedule=False):
        return "fixture_changed", {}
    for item, pending in ((game, "awaiting_final"), (box, "awaiting_boxscore")):
        if item["gameStatus"] != 3 or ("gameStatusText" in item and not item["gameStatusText"].lower().startswith("final")):
            return pending, {}
    scores = [_score(game[f"{side}Team"]["score"]) for side in ("home", "away")]
    actual = [_score(box[f"{side}Team"]["score"]) for side in ("home", "away")]
    if scores != actual or scores[0] == scores[1]:
        return "source_disagreement", {}
    outcome = int(scores[0] > scores[1])
    probability = float(forecast["home_win_probability"])
    return "scored", {"home_points": scores[0], "away_points": scores[1], "home_win": outcome,
                       "winner": "BOS" if outcome else "SAS", "prediction_correct": bool(outcome == int(probability >= .5)),
                       "log_loss": -math.log(probability if outcome else 1 - probability),
                       "brier": (probability - outcome) ** 2}


def _saved_final(forecast):
    directory = CUP_DIR / "settlement"
    completion = json.loads((directory / "completion.json").read_bytes())
    if (completion["forecast_manifest_sha256"] != FORECAST_SHA256
            or set(completion["sha256"]) != {"schedule.json", "boxscore.json", "result.json"}):
        raise ValueError("Saved Cup settlement has an invalid completion manifest")
    files = {name: json.loads(_bound(directory / name, expected)) for name, expected in completion["sha256"].items()}
    result = files["result.json"]
    if (result["forecast_manifest_sha256"] != FORECAST_SHA256 or result["status"] != "scored"
            or result["home_win_probability"] != forecast["home_win_probability"]
            or result["forecast_utc"] != forecast["forecast_utc"] or result["matchup"] != forecast["matchup"]
            or result["model_sha256"] != forecast["model_sha256"] or result["paired_study_eligible"] is not False
            or result["final_verified"] is not True):
        raise ValueError("Saved Cup settlement belongs to a different forecast")
    checked = _utc(result["checked_at_utc"])
    for name in ("schedule", "boxscore"):
        _fresh(result["sources"][name], name, forecast, checked)
        if result["sources"][name]["sha256"] != completion["sha256"][f"{name}.json"]:
            raise ValueError("Saved final source receipt and payload disagree")
    status, expected = _final(files["schedule.json"], files["boxscore.json"], forecast)
    if status != "scored" or any(result[key] != value for key, value in expected.items()):
        raise ValueError("Saved Cup scores or metrics do not reproduce")
    return {**result, "reused_receipt": True}


def settle_cup():
    """Verify local originals; do nothing pre-tip; persist only matching finals."""
    base = {"game_id": GAME_ID, "paired_study_eligible": False, "forecast_verified": False, "final_verified": False}
    try:
        forecast, verification = _verify_forecast()
        base.update(forecast_verified=True, **verification, matchup=forecast["matchup"],
                    forecast_utc=forecast["forecast_utc"], home_win_probability=forecast["home_win_probability"])
        checked = _now()
        if (CUP_DIR / "settlement").exists():
            return _saved_final(forecast)
        if checked < _utc(forecast["scheduled_tipoff_utc"]):
            return {**base, "status": "pre_tip", "scheduled_tipoff_utc": forecast["scheduled_tipoff_utc"]}
    except (OSError, ValueError, KeyError, TypeError, AssertionError, ImportError) as exc:
        return {**base, "status": "verification_failed", "error": str(exc)}
    try:
        schedule, schedule_raw, schedule_receipt = _fetch_schedule()
        _fresh(schedule_receipt, "schedule", forecast, _now())
        game = _schedule_game(schedule)
        if not _same_fixture(game, forecast, schedule=True):
            return {**base, "status": "fixture_changed"}
        if game["gameStatus"] != 3:
            return {**base, "status": "awaiting_final"}
        boxscore, box_raw, box_receipt = _fetch_boxscore()
        _fresh(box_receipt, "boxscore", forecast, _now())
        if json.loads(schedule_raw) != schedule or json.loads(box_raw) != boxscore:
            raise ValueError("Official decoded final differs from its raw response")
        status, scores = _final(schedule, boxscore, forecast)
        if status != "scored":
            return {**base, "status": status}
        sources = {name: {**receipt, "sha256": sha256(raw).hexdigest()} for name, receipt, raw in (
            ("schedule", schedule_receipt, schedule_raw), ("boxscore", box_receipt, box_raw))}
        result = {**base, **scores, "status": "scored", "final_verified": True, "reused_receipt": False,
                  "checked_at_utc": _now().isoformat(), "sources": sources,
                  "checker_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                  "interpretation": "One standalone Cup demonstration; descriptive only, outside the regular-season paired study"}
        with TemporaryDirectory(prefix=".cup-final-", dir=CUP_DIR) as folder:
            staged = Path(folder) / "settlement"
            staged.mkdir()
            for name, raw in (("schedule.json", schedule_raw), ("boxscore.json", box_raw)):
                (staged / name).write_bytes(raw)
            (staged / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            completion = {"schema_version": 1, "forecast_manifest_sha256": FORECAST_SHA256,
                          "sha256": {name: sha256((staged / name).read_bytes()).hexdigest()
                                     for name in ("schedule.json", "boxscore.json", "result.json")}}
            (staged / "completion.json").write_text(json.dumps(completion, indent=2) + "\n")
            destination = CUP_DIR / "settlement"
            if destination.exists():
                return _saved_final(forecast)
            try:
                staged.rename(destination)
            except OSError:
                if destination.exists():
                    return _saved_final(forecast)
                raise
        return result
    except (requests.RequestException, OSError, ValueError, KeyError, TypeError) as exc:
        return {**base, "status": "source_error", "error": str(exc)}


if __name__ == "__main__":
    print(json.dumps(settle_cup(), indent=2, allow_nan=False))
