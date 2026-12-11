import json
from hashlib import sha256
from types import SimpleNamespace

import pandas as pd
import pytest

from nba_study import lineup_reconciliation, lineup_study
from nba_study.pregame_replay import GAME_COLUMNS, OUTCOME_COLUMNS


GAME = "0022600002"
PREVIOUS_GAME = "0022600001"
DAY = "2026-12-10"
FORECAST = "2026-12-10T22:09:00+00:00"
CUTOFF = "2026-12-10T22:15:00+00:00"
TIPOFF = "2026-12-10T22:30:00+00:00"
AFTER_FINAL = "2026-12-11T01:00:00+00:00"


def _schedule(status):
    def game(game_id, day, tipoff, state):
        return {
            "gameId": game_id, "gameDateEst": day, "gameDateTimeUTC": tipoff, "gameStatus": state,
            "postponedStatus": "N", "isNeutral": False,
            "homeTeam": {"teamId": "1", "teamTricode": "HME"},
            "awayTeam": {"teamId": "2", "teamTricode": "AWY"},
        }
    return {"leagueSchedule": {"seasonYear": "2026-27", "gameDates": [{"games": [
        game(PREVIOUS_GAME, "2026-12-08", "2026-12-08T22:30:00Z", 3),
        game(GAME, DAY, TIPOFF, status),
    ]}]}}


def _logs():
    rows = []
    for game_id, day in ((PREVIOUS_GAME, "2026-12-08"), (GAME, DAY)):
        rows.extend([[game_id, "22026", "1", "HME", day, "HME vs. AWY", 108, "W"],
                     [game_id, "22026", "2", "AWY", day, "AWY @ HME", 101, "L"]])
    return {"resultSets": [{"name": "LeagueGameLog", "headers": [
        "GAME_ID", "SEASON_ID", "TEAM_ID", "TEAM_ABBREVIATION", "GAME_DATE", "MATCHUP", "PTS", "WL",
    ], "rowSet": rows}]}


@pytest.fixture
def live_capture(tmp_path, monkeypatch):
    day = tmp_path / "captures" / DAY
    captured = day / "observation"
    captured.mkdir(parents=True)
    source_bodies = {"schedule": json.dumps(_schedule(1)).encode(),
                     "lineups": b'{"games":[]}', "injury_index": b"index", "injury_report": b"test PDF"}
    sources = {}
    for name, content in source_bodies.items():
        filename = f"{name}.json"
        (captured / filename).write_bytes(content)
        sources[name] = {"filename": filename, "sha256": sha256(content).hexdigest(),
                         "retrieved_at_utc": "2026-12-10T22:08:00Z"}
    sources["injury_report"].update(issued_utc="2026-12-10T22:00:00Z",
                                    last_modified_utc="2026-12-10T22:00:04Z")
    capture = {
        "nba_date": DAY, "began_at_utc": "2026-12-10T22:07:00Z", "completed_at_utc": "2026-12-10T22:08:01Z",
        "deadline_minutes_before_tip": 15, "sources": sources,
        "games": [{"game_id": GAME, "matchup": "AWY@HME", "home_team_id": "1", "away_team_id": "2",
                   "cutoff_utc": CUTOFF, "scheduled_tipoff_utc": TIPOFF, "schedule_pregame": True,
                   "schedule_observed_before_cutoff": True, "both_inputs_eligible": True,
                   "lineups": {"status": "confirmed_both"}, "injury_report": {"status": "complete"}}],
    }
    path = captured / "capture.json"
    path.write_text(json.dumps(capture))
    clock = {"now": pd.Timestamp(FORECAST)}
    calls = []
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    (pilot / "pilot.json").write_text(json.dumps({"model_sha256": "a" * 64}))
    source_receipt = {"source_path": str(captured / "lineups.json"),
                      "source_sha256": sources["lineups"]["sha256"], "source_retrieved_at_utc": "2026-12-10T22:08:00Z"}

    def features(capture_path, ids):
        assert capture_path == path and ids == [GAME]
        return {GAME: {"game_id": GAME, "nba_date": DAY, "cutoff_utc": CUTOFF,
                       "capture_sha256": sha256(path.read_bytes()).hexdigest(), "historical_demo": False,
                       "late_out_difference": 1, "starter_continuity_difference": -1,
                       "home": {"prior_games": [source_receipt]}, "away": {"prior_games": [source_receipt]}}}, {}

    def request(kind, year):
        calls.append((kind, year))
        document = _schedule(3) if kind == "schedule" else _logs()
        if kind == "logs" and clock["now"] < pd.Timestamp(TIPOFF):
            # The original capture has access only to the earlier fixture.
            document["resultSets"][0]["rowSet"] = document["resultSets"][0]["rowSet"][:2]
        return document, json.dumps(document).encode(), clock["now"].isoformat(), {}

    def predict(frame):
        assert "home_win" not in frame and len(frame) == 1
        return [0.6]

    class FakeDateTime:
        @classmethod
        def now(cls, timezone=None):
            return clock["now"].to_pydatetime()

    monkeypatch.setattr(lineup_study, "_now", lambda: clock["now"])
    monkeypatch.setattr(lineup_reconciliation, "datetime", FakeDateTime)
    monkeypatch.setattr(lineup_study, "CAPTURE_DIR", day.parent)
    monkeypatch.setattr(lineup_study, "STUDY_DIR", tmp_path / "study")
    monkeypatch.setattr(lineup_study, "PILOT_DIR", pilot)
    monkeypatch.setattr(lineup_study, "build_continuity", features)
    historical = pd.DataFrame(columns=[*GAME_COLUMNS, *OUTCOME_COLUMNS, "neutral_site"])
    monkeypatch.setattr(lineup_study, "reference_inputs", lambda *_: (historical, None, None))
    for module in (lineup_study, lineup_reconciliation):
        monkeypatch.setattr(module, "_request", request)
        monkeypatch.setattr(module, "verify_pilot_artifacts", lambda *args, **kwargs: {"pilot_manifest_sha256": "b" * 64})
        monkeypatch.setattr(module, "load_model", lambda *_: SimpleNamespace(predict=predict))
    monkeypatch.setattr(lineup_study, "reconcile_baseline",
                        lambda baseline: lineup_reconciliation.reconcile_baseline(baseline, pilot_dir=pilot))
    return path, day / f"study-{GAME}", clock, calls


def test_production_callback_locks_once_and_counts_only_verified_settlement(live_capture):
    capture, locked, clock, calls = live_capture
    expected = {"saved": [GAME], "excluded": {}}
    assert lineup_study.record_capture(capture, [GAME]) == expected
    original = {file.name: file.read_bytes() for file in locked.iterdir()}
    forecast = json.loads(original["study_forecast.json"])
    assert forecast["forecast_utc"] == FORECAST
    assert forecast["baseline_home_win_probability"] == 0.6
    assert forecast["comparison_forecast"] is None and "home_win" not in forecast
    assert forecast["baseline_sha256"] == sha256(original["baseline_forecast.json"]).hexdigest()
    assert lineup_study.record_capture(capture, [GAME]) == expected
    assert lineup_study.advance_study()["settled_feature_games"] == 0
    assert calls == [("logs", 2026)]

    clock["now"] = pd.Timestamp(AFTER_FINAL)
    status = lineup_study.advance_study()
    assert status["status"] == "collecting_training_games" and not status["excluded"]
    assert status["settled_feature_games"] == 1 and status["settled_feature_dates"] == 1
    assert status["settled_holdout_games"] == 0
    assert calls == [("logs", 2026), ("schedule", 2026), ("logs", 2026)]
    final, = locked.glob("reconciliations/*/reconciliation.json")
    result = json.loads(final.read_bytes())
    assert result["resolution"] == "scored" and result["home_win"] == 1
    assert result["log_loss"] == pytest.approx(0.5108256)
    assert not (lineup_study.STUDY_DIR / "model.json").exists()
    assert not (lineup_study.STUDY_DIR / "comparison.json").exists()
    assert all((locked / name).read_bytes() == body for name, body in original.items())

    assert lineup_study.advance_study() == status
    assert len(calls) == 3


def test_production_callback_does_not_publish_at_cutoff(live_capture):
    capture, locked, clock, _ = live_capture
    clock["now"] = pd.Timestamp(CUTOFF)
    result = lineup_study.record_capture(capture, [GAME])
    assert not result["saved"] and "cutoff" in result["excluded"][GAME]
    assert not locked.exists()


def test_unverified_stop_marker_does_not_claim_comparison_complete(tmp_path, monkeypatch):
    monkeypatch.setattr(lineup_study, "STUDY_DIR", tmp_path)
    (tmp_path / "comparison_complete.json").write_text(
        json.dumps({"comparison_path": "comparison.json", "comparison_sha256": "incorrect"})
    )
    (tmp_path / "comparison.json").write_text("{}")
    with pytest.raises(ValueError, match="comparison completion"):
        lineup_study.advance_study()
