import json
from hashlib import sha256

import pandas as pd
import pytest

from nba_study import lineup_reconciliation as reconciliation


def _locked():
    forecast = pd.DataFrame([{"game_id": "0022601230", "season_id": "22026", "game_date": "2026-12-08",
                              "home_team_id": "1", "away_team_id": "2", "neutral_site": False,
                              "tipoff_utc": "2026-12-09T02:30:00Z", "forecast_utc": "2026-12-09T02:09:06Z",
                              "probability": .4}])
    return forecast, 2026, {"baseline_sha256": "archived-hash"}


def _schedule(status, *, tipoff="2026-12-09T02:30:00Z"):
    fixture = {"gameId": "0022601230", "gameDateEst": "2026-12-08", "gameDateTimeUTC": tipoff,
               "gameStatus": status, "postponedStatus": "N", "isNeutral": False,
               "homeTeam": {"teamId": "1", "teamTricode": "HME"},
               "awayTeam": {"teamId": "2", "teamTricode": "AWY"}}
    return {"leagueSchedule": {"seasonYear": "2026-27", "gameDates": [{"games": [fixture]}]}}


def _logs(rows):
    return {"resultSets": [{"name": "LeagueGameLog", "headers": [
        "GAME_ID", "SEASON_ID", "TEAM_ID", "TEAM_ABBREVIATION", "GAME_DATE", "MATCHUP", "PTS", "WL"
    ], "rowSet": rows}]}


def test_changed_parent_capture_stops_before_any_request(tmp_path, monkeypatch):
    original, forecast = tmp_path / "parent", tmp_path / "forecast"
    original.mkdir()
    forecast.mkdir()
    (original / "capture.json").write_text("{}")
    baseline = forecast / "baseline_forecast.json"
    baseline.write_text(json.dumps({
        "forecast_utc": "2026-12-09T02:09:06Z", "cutoff_utc": "2026-12-09T02:15:00Z",
        "scheduled_tipoff_utc": "2026-12-09T02:30:00Z", "new_model_fits": 0,
        "baseline_home_win_probability": 0.4, "capture_path": "parent/capture.json",
        "capture_sha256": "0" * 64,
    }))
    monkeypatch.setattr(reconciliation, "_request", lambda *_: pytest.fail("unexpected request"))
    destination = tmp_path / "attempt"
    with pytest.raises(ValueError, match="hash mismatch: capture.json"):
        reconciliation.reconcile_baseline(baseline, output_dir=destination)
    assert not destination.exists()


@pytest.mark.parametrize(("status", "rows", "tipoff", "resolution"), [
    (2, [], "2026-12-09T02:30:00Z", "pending"),
    (3, [], "2026-12-09T03:30:00Z", "fixture_changed"),
    (3, [["0022601230", "22026", "1", "HME", "2026-12-08", "HME vs. AWY", 108, "W"]],
     "2026-12-09T02:30:00Z", "final_awaiting_log"),
    (3, [["0022601230", "22026", "1", "HME", "2026-12-08", "HME vs. AWY", 108, "W"],
         ["0022601230", "22026", "2", "AWY", "2026-12-08", "AWY @ HME", 101, "L"]],
     "2026-12-09T02:30:00Z", "scored"),
])
def test_reconciliation_saves_evidence_and_only_scores_verified_final(tmp_path, monkeypatch, status, rows, tipoff, resolution):
    calls = []
    monkeypatch.setattr(reconciliation, "verify_baseline", lambda *args, **kwargs: _locked())

    def request(kind, year):
        calls.append(kind)
        document = _schedule(status, tipoff=tipoff) if kind == "schedule" else _logs(rows)
        return document, json.dumps(document).encode(), "2026-12-09T04:45:00Z", {}

    monkeypatch.setattr(reconciliation, "_request", request)
    run, summary = reconciliation.reconcile_baseline(tmp_path / "baseline.json", output_dir=tmp_path / "round")
    assert summary["resolution"] == resolution
    assert calls == (["schedule", "logs"] if rows else ["schedule"])
    raw = (run / "schedule.json").read_bytes()
    assert sha256(raw).hexdigest() == summary["sources"]["schedule"]["sha256"]
    outcome = pd.read_csv(run / "outcomes.csv").iloc[0]
    if resolution == "scored":
        assert summary["log_loss"] == pytest.approx(.916290731874155)
        assert summary["brier"] == pytest.approx(.36)
        assert outcome.home_points == 108 and outcome.away_points == 101
    else:
        assert summary["log_loss"] is None and summary["brier"] is None
        assert pd.isna(outcome.home_win)
