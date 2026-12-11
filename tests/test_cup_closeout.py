from datetime import datetime, timedelta, timezone
from hashlib import sha256
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from nba_study.pregame_replay import GAME_COLUMNS, OUTCOME_COLUMNS, replay_features


TIP = datetime(2026, 12, 12, 1, tzinfo=timezone.utc)
FIXTURE = {"game_id": "0062600001", "game_date": "2026-12-11", "season_id": "22026",
           "neutral_site": True, "home_team_id": "1610612738", "away_team_id": "1610612759"}


def module():
    return importlib.import_module("nba_study.cup_closeout")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return digest(path)


def schedule(status, home=110, away=105, *, tip=TIP):
    return {"leagueSchedule": {"seasonYear": "2026-27", "gameDates": [{"games": [{
        "gameId": FIXTURE["game_id"], "gameDateEst": "2026-12-11T00:00:00Z",
        "gameDateTimeUTC": tip.isoformat(), "gameStatus": status,
        "gameStatusText": "Final" if status == 3 else "In Progress", "isNeutral": True,
        "postponedStatus": "N", "homeTeam": {"teamId": 1610612738, "score": home},
        "awayTeam": {"teamId": 1610612759, "score": away}}]}]}}


def boxscore(status=3, home=110, away=105):
    return {"game": {"gameId": FIXTURE["game_id"], "gameTimeUTC": TIP.isoformat(),
                     "gameStatus": status, "gameStatusText": "Final" if status == 3 else "In Progress",
                     "homeTeam": {"teamId": 1610612738, "score": home},
                     "awayTeam": {"teamId": 1610612759, "score": away}}}


def response(document, name, stamp=TIP + timedelta(hours=3)):
    url = ("https://stats.nba.com/stats/scheduleleaguev2" if name == "schedule" else
           "https://cdn.nba.com/static/json/liveData/boxscore/boxscore_0062600001.json")
    return document, json.dumps(document).encode(), {"url": url,
                                                    "retrieved_at_utc": stamp.isoformat()}


@pytest.fixture
def locked(tmp_path, monkeypatch):
    m = module()
    root, pilot, draft = tmp_path / "cup", tmp_path / "pilot", tmp_path / "draft"
    root.mkdir(); pilot.mkdir(); draft.mkdir()
    monkeypatch.setattr(m, "CUP_DIR", root)
    monkeypatch.setattr(m, "PILOT_DIR", pilot)
    monkeypatch.setattr(m, "DRAFT_DIR", draft)
    earlier = pd.DataFrame([{**FIXTURE, "game_id": "0022500001", "game_date": "2025-10-21",
                             "season_id": "22025", "home_points": 100, "away_points": 95, "home_win": 1,
                             "neutral_site": False}])
    earlier.to_csv(draft / "games.csv.gz", index=False)
    current = pd.DataFrame([{**FIXTURE, "game_id": "0022600001", "game_date": "2026-10-20",
                             "home_points": 108, "away_points": 110, "home_win": 0, "neutral_site": False}])
    current.to_csv(root / "history.csv", index=False)
    features = replay_features(pd.DataFrame([FIXTURE]), pd.concat([earlier, current], ignore_index=True))
    features.to_csv(root / "pregame_features.csv", index=False)
    (pilot / "logistic.joblib").write_bytes(b"frozen model placeholder")
    write(pilot / "pilot.json", {"model_sha256": digest(pilot / "logistic.joblib")})
    sources = {}
    for name in ["schedule", "confirmation", "logs"]:
        payload = schedule(1, 0, 0) if name != "logs" else {"resultSets": []}
        source_hash = write(root / f"{name}.json", payload)
        sources[name] = {"url": f"https://official.example/{name}", "sha256": source_hash,
                         "retrieved_at_utc": (TIP - timedelta(hours=18, minutes=1)).isoformat()}
    forecast = {"role": "Standalone Cup demonstration", "paired_study_eligible": False,
                "fixture": FIXTURE, "matchup": "SAS@BOS", "scheduled_tipoff_utc": TIP.isoformat(),
                "cutoff_utc": (TIP - timedelta(minutes=15)).isoformat(),
                "forecast_utc": (TIP - timedelta(hours=18)).isoformat(), "home_win_probability": .49,
                "sources": sources, "new_model_fits": 0, "model_sha256": digest(pilot / "logistic.joblib"),
                "original_model_manifest_sha256": digest(pilot / "pilot.json"),
                "history_sha256": digest(root / "history.csv"),
                "pregame_features_sha256": digest(root / "pregame_features.csv"),
                "historical_games_sha256": digest(draft / "games.csv.gz"), "pending_prior_game_ids": []}
    pin = write(root / "forecast.json", forecast)
    monkeypatch.setattr(m, "FORECAST_SHA256", pin)
    monkeypatch.setattr(m, "load_model", lambda path: SimpleNamespace(predict=lambda frame: [.49]))
    monkeypatch.setattr(m, "_now", lambda: TIP + timedelta(hours=4))
    monkeypatch.setattr(m, "_fetch_schedule", lambda: response(schedule(3), "schedule"))
    monkeypatch.setattr(m, "_fetch_boxscore", lambda: response(boxscore(), "boxscore"))
    return m, root, pilot, draft


def test_pre_tip_verifies_local_forecast_without_network_or_writes(locked, monkeypatch):
    m, root, _, _ = locked
    before = {p: p.read_bytes() for p in root.iterdir()}
    monkeypatch.setattr(m, "_now", lambda: TIP - timedelta(seconds=1))
    monkeypatch.setattr(m, "_fetch_schedule", lambda: pytest.fail("Pre-tip must not request"))
    result = m.settle_cup()
    assert result["status"] == "pre_tip" and result["forecast_verified"]
    assert result["paired_study_eligible"] is False
    assert {p: p.read_bytes() for p in root.iterdir()} == before
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("name", ["forecast.json", "schedule.json", "confirmation.json", "logs.json",
                                   "history.csv", "pregame_features.csv", "model", "pilot", "historical"])
def test_changed_original_input_fails_closed_without_requests(locked, monkeypatch, name):
    m, root, pilot, draft = locked
    path = {"model": pilot / "logistic.joblib", "pilot": pilot / "pilot.json",
            "historical": draft / "games.csv.gz"}.get(name, root / name)
    path.write_bytes(path.read_bytes() + b" ")
    monkeypatch.setattr(m, "_fetch_schedule", lambda: pytest.fail("Changed original must not request"))
    result = m.settle_cup()
    assert result["status"] == "verification_failed"
    assert not (root / "settlement").exists()


def test_model_probability_must_reproduce_the_original(locked, monkeypatch):
    m, root, _, _ = locked
    monkeypatch.setattr(m, "load_model", lambda path: SimpleNamespace(predict=lambda frame: [.5]))
    result = m.settle_cup()
    assert result["status"] == "verification_failed"
    assert not (root / "settlement").exists()


@pytest.mark.parametrize("kind", ["schedule_live", "box_live", "score_disagreement", "fixture_changed"])
def test_no_receipts_are_persisted_until_both_matching_finals(locked, monkeypatch, kind):
    m, root, _, _ = locked
    if kind == "schedule_live":
        monkeypatch.setattr(m, "_fetch_schedule", lambda: response(schedule(2), "schedule"))
        monkeypatch.setattr(m, "_fetch_boxscore", lambda: pytest.fail("Nonfinal schedule must not request box"))
    elif kind == "box_live":
        monkeypatch.setattr(m, "_fetch_boxscore", lambda: response(boxscore(2), "boxscore"))
    elif kind == "score_disagreement":
        monkeypatch.setattr(m, "_fetch_boxscore", lambda: response(boxscore(home=111), "boxscore"))
    else:
        monkeypatch.setattr(m, "_fetch_schedule", lambda: response(schedule(3, tip=TIP + timedelta(hours=1)), "schedule"))
    result = m.settle_cup()
    assert result["status"] in ("awaiting_final", "awaiting_boxscore", "source_disagreement", "fixture_changed")
    assert not (root / "settlement").exists()


def test_agreeing_finals_are_written_once_and_reused_without_network(locked, monkeypatch):
    m, root, _, _ = locked
    originals = {p: p.read_bytes() for p in root.iterdir()}
    result = m.settle_cup()
    assert result["status"] == "scored" and result["final_verified"]
    assert result["home_points"] == 110 and result["away_points"] == 105 and result["home_win"] == 1
    assert result["log_loss"] == pytest.approx(-__import__('math').log(.49))
    assert result["brier"] == pytest.approx(.51 ** 2)
    assert result["prediction_correct"] is False
    assert all(p.read_bytes() == body for p, body in originals.items())
    files = {p: p.read_bytes() for p in (root / "settlement").iterdir()}
    monkeypatch.setattr(m, "_fetch_schedule", lambda: pytest.fail("Saved final must be reused"))
    repeated = m.settle_cup()
    assert repeated["status"] == "scored" and repeated["reused_receipt"]
    assert {p: p.read_bytes() for p in (root / "settlement").iterdir()} == files
    json.dumps(repeated, allow_nan=False)


def test_corrupt_saved_final_is_never_replaced(locked, monkeypatch):
    m, root, _, _ = locked
    assert m.settle_cup()["status"] == "scored"
    path = root / "settlement" / "boxscore.json"
    path.write_bytes(path.read_bytes() + b" ")
    monkeypatch.setattr(m, "_fetch_schedule", lambda: pytest.fail("Corrupt final must not be replaced"))
    assert m.settle_cup()["status"] == "verification_failed"
    assert path.read_bytes().endswith(b" ")


def test_stale_posttip_source_is_not_scored_or_saved(locked, monkeypatch):
    m, root, _, _ = locked
    monkeypatch.setattr(m, "_fetch_schedule", lambda: response(schedule(3), "schedule", stamp=TIP - timedelta(seconds=1)))
    monkeypatch.setattr(m, "_fetch_boxscore", lambda: pytest.fail("Stale schedule must not request box"))
    result = m.settle_cup()
    assert result["status"] == "source_error"
    assert not (root / "settlement").exists()


def test_wrong_boxscore_team_never_counts_as_a_final(locked, monkeypatch):
    m, root, _, _ = locked
    document = boxscore()
    document["game"]["homeTeam"]["teamId"] = 1610612759
    monkeypatch.setattr(m, "_fetch_boxscore", lambda: response(document, "boxscore"))
    assert m.settle_cup()["status"] == "fixture_changed"
    assert not (root / "settlement").exists()
