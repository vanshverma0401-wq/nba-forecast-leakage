"""Pilot integrity and saved-as-of replay without network calls or model fits."""

import hashlib
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from nba_study.pregame_live import (
    fixture_inventory, reconcile_games, replay_pilot_asof, resolve_pilot,
    verified_outcomes, verify_pilot_artifacts,
)
from nba_study.pregame_replay import GAME_COLUMNS, replay_features


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def saved_pilot(tmp_path):
    pilot, inputs, code = [tmp_path / name for name in ("pilot", "inputs", "code")]
    for directory in (pilot, inputs, code):
        directory.mkdir()
    forecast_time = "2026-12-07T02:00:00+00:00"

    def game(identifier, day, status):
        return {"gameId": identifier, "gameDateEst": day, "gameDateTimeUTC": "2026-12-08T00:00:00Z",
                "gameStatus": status, "postponedStatus": "N", "isNeutral": False,
                "homeTeam": {"teamId": "1", "teamTricode": "HME"},
                "awayTeam": {"teamId": "2", "teamTricode": "AWY"}}

    schedule = {"leagueSchedule": {"seasonYear": "2026-27", "gameDates": [{"games": [
        game("0022600001", "2026-11-01", 3), game("0022601212", "2026-12-07", 1),
    ]}]}}
    logs = {"resultSets": [{"name": "LeagueGameLog", "headers": [
        "GAME_ID", "SEASON_ID", "TEAM_ID", "TEAM_ABBREVIATION", "GAME_DATE", "MATCHUP", "PTS", "WL"
    ], "rowSet": [
        ["0022600001", "22026", "1", "HME", "2026-11-01", "HME vs. AWY", 100, "W"],
        ["0022600001", "22026", "2", "AWY", "2026-11-01", "AWY @ HME", 90, "L"],
    ]}]}
    inventory = fixture_inventory(schedule, 2026)
    history = verified_outcomes(inventory[inventory.status == 3], logs, require_all=True)
    historical = pd.DataFrame([{"game_id": "0022500001", "season_id": "22025", "game_date": "2025-11-01",
                                "home_team_id": "1", "away_team_id": "2", "home_points": 100,
                                "away_points": 90, "home_win": 1, "neutral_site": False}])
    fixtures = inventory.loc[inventory.status == 1, [*GAME_COLUMNS, "neutral_site", "tipoff_utc"]]
    features = replay_features(fixtures[[*GAME_COLUMNS, "neutral_site"]], pd.concat([historical, history]))
    historical.to_csv(inputs / "games.csv.gz", index=False)
    (inputs / "features.csv.gz").write_bytes(b"synthetic-locked-features")
    (inputs / "predictions_final.csv.gz").write_bytes(b"synthetic-locked-predictions")
    (inputs / "freeze.json").write_text("{}")
    features.to_csv(pilot / "pregame_features.csv", index=False)
    history.to_csv(pilot / "available_current_history.csv", index=False)
    (pilot / "logistic.joblib").write_bytes(b"synthetic-model")
    forecasts = fixtures.assign(forecast_utc=forecast_time, model="logistic", probability=.6,
                               model_sha256=digest(pilot / "logistic.joblib"),
                               features_sha256=digest(pilot / "pregame_features.csv"))
    forecasts.to_csv(pilot / "forecasts.csv", index=False)
    sources = {}
    for name, document in (("schedule_initial", schedule), ("schedule_confirmation", schedule), ("game_logs", logs)):
        path = pilot / f"{name}.json"
        path.write_text(json.dumps(document))
        sources[name] = {"sha256": digest(path), "retrieved_at_utc": "2026-12-07T01:59:00+00:00"}
    for name in ("pregame_live.py", "pregame_replay.py", "experiments.py"):
        (code / name).write_text(f"# captured synthetic {name}\n")
    metadata = {"season_start_year": 2026, "forecast_utc": forecast_time, "nba_date": "2026-12-07",
                "forecasts": 1, "model_sha256": digest(pilot / "logistic.joblib"),
                "fit_cutoff": "2025-11-01", "configuration": {"C": 10.}, "training_games": 1,
                "current_season_completed_games": 1, "sources": sources,
                "code_sha256": {path.name: digest(path) for path in code.iterdir()},
                "input_sha256": {path.name: digest(path) for path in inputs.iterdir()},
                "output_sha256": {name: digest(pilot / name) for name in
                                   ("forecasts.csv", "pregame_features.csv", "available_current_history.csv")}}
    (pilot / "pilot.json").write_text(json.dumps(metadata))
    return pilot, inputs, code, metadata, forecasts, inventory


@pytest.fixture
def early_slate(saved_pilot, monkeypatch, tmp_path):
    from nba_study import daily_baseline, pregame_live
    from nba_study.draft import _read_output

    pilot, inputs, _, metadata, _, _ = saved_pilot
    metadata["code_sha256"] = {}
    (pilot / "pilot.json").write_text(json.dumps(metadata))
    historical = _read_output(inputs / "games.csv.gz")
    now = pd.Timestamp("2026-12-07T15:00:00Z")
    model = SimpleNamespace(model="logistic", fit_cutoff=metadata["fit_cutoff"],
                            train_count=metadata["training_games"], configuration=metadata["configuration"],
                            predict=lambda features: np.full(len(features), 0.6))
    calls = []

    def fetch(kind, year):
        assert year == 2026 and kind in {"schedule", "logs"}
        calls.append(kind)
        path = pilot / ("schedule_initial.json" if kind == "schedule" else "game_logs.json")
        return json.loads(path.read_bytes()), path.read_bytes(), now.isoformat(), {}

    monkeypatch.setattr(pregame_live, "_request", fetch)
    monkeypatch.setattr(daily_baseline, "_request", fetch)
    monkeypatch.setattr(pregame_live, "reference_inputs", lambda _: (historical, historical, None))
    monkeypatch.setattr(pregame_live, "load_model", lambda _: model)
    monkeypatch.setattr(pregame_live, "fit_pregame", lambda *a, **kw: pytest.fail("unexpected refit"))
    monkeypatch.setattr(daily_baseline, "_now", lambda: now.to_pydatetime())
    monkeypatch.setattr(pd.Timestamp, "now", lambda **kwargs: now)
    options = {"root": tmp_path / "daily", "pilot": pilot, "inputs": inputs}
    return daily_baseline, now.date(), options, calls


def test_early_forecast_without_lineups_is_first_issue_only_and_verified(early_slate):
    daily, day, options, calls = early_slate
    result = daily.issue_day(day, **options)
    assert result["scheduled"] == result["verified_locks"] == 1
    assert result["forecasts"]["0022601212"]["home_probability"] == .6
    assert calls.count("logs") == 1
    batch, = options["root"].glob("*/batch-*")
    original = (batch / "forecasts.csv").read_bytes()
    assert daily.issue_day(day, **options) == result
    assert calls.count("logs") == 1 and (batch / "forecasts.csv").read_bytes() == original
    assert not list(options["root"].rglob("study_forecast.json"))
    (batch / "game_logs.json").write_text("{}")
    with pytest.raises(ValueError, match="hash mismatch"):
        daily.issue_day(day, **options)


def test_early_batch_crossing_deadline_is_discarded(early_slate, monkeypatch):
    daily, day, options, _ = early_slate
    start = pd.Timestamp("2026-12-07T15:00:00Z")
    cutoff = pd.Timestamp("2026-12-07T23:45:00Z")
    times = iter([start, start, start, cutoff])
    monkeypatch.setattr(pd.Timestamp, "now", lambda **kwargs: next(times))
    with pytest.raises(ValueError, match="cutoff before saving"):
        daily.issue_day(day, **options)
    assert not list(options["root"].rglob("forecasts.csv"))


def test_missing_prior_final_blocks_only_affected_teams(early_slate):
    daily, day, options, _ = early_slate
    schedule = json.loads((options["pilot"] / "schedule_initial.json").read_bytes())
    games = schedule["leagueSchedule"]["gameDates"][0]["games"]
    games[0]["gameStatus"] = 2
    games.append(dict(games[1], gameId="0022601213", homeTeam={"teamId": "3", "teamTricode": "AAA"},
                      awayTeam={"teamId": "4", "teamTricode": "BBB"}))
    plan = daily.plan_day(schedule, day)
    inventory = fixture_inventory(schedule, 2026)
    selected, blocked = daily._candidates(plan, inventory, {}, daily._now())
    assert selected == ["0022601213"] and blocked == {"0022601212": "earlier_team_game_pending"}
    selected, blocked = daily._candidates(plan, inventory, {}, pd.Timestamp("2026-12-07T23:45:00Z"))
    assert not selected and set(blocked.values()) == {"fixture_unavailable_or_cutoff_passed"}


@pytest.mark.parametrize("group,name", [
    ("pilot", "forecasts.csv"), ("pilot", "pregame_features.csv"),
    ("pilot", "available_current_history.csv"), ("pilot", "logistic.joblib"),
    ("pilot", "game_logs.json"), ("pilot", "schedule_initial.json"),
    ("pilot", "schedule_confirmation.json"), ("inputs", "games.csv.gz"),
    ("inputs", "features.csv.gz"), ("inputs", "predictions_final.csv.gz"),
    ("inputs", "freeze.json"), ("code", "pregame_replay.py"),
])
def test_every_declared_hash_is_checked_before_network(saved_pilot, group, name):
    pilot, inputs, code, _, _, _ = saved_pilot
    root = {"pilot": pilot, "inputs": inputs, "code": code}[group]
    path = root / name
    path.write_bytes(path.read_bytes() + b"tampered")
    with patch("nba_study.pregame_live._request") as request:
        with pytest.raises(ValueError, match=name.replace(".", r"\.")):
            resolve_pilot(pilot, input_dir=inputs, code_dir=code)
        request.assert_not_called()
    assert not (pilot / "reconciliations").exists()


def test_neutral_change_is_flagged_and_legacy_column_omission_is_supported(saved_pilot):
    _, _, _, _, forecasts, inventory = saved_pilot
    final = inventory.loc[inventory.game_id.isin(forecasts.game_id)].copy()
    final["status"], final["neutral_site"] = 3, True
    outcomes = pd.DataFrame([{"game_id": "0022601212", "home_points": 100, "away_points": 90, "home_win": 1}])
    result = reconcile_games(forecasts, final, outcomes)
    assert result.resolution.tolist() == ["fixture_changed"]
    assert result.home_win.isna().all()
    assert reconcile_games(forecasts.drop(columns="neutral_site"), final, outcomes).resolution.tolist() == ["scored"]
    forecasts["neutral_site"] = "False"
    final["neutral_site"] = False
    assert reconcile_games(forecasts, final, outcomes).resolution.tolist() == ["scored"]


def test_saved_asof_replay_is_read_only_and_never_requests_or_refits(saved_pilot):
    pilot, inputs, code, metadata, _, _ = saved_pilot
    before = {str(path): path.read_bytes() for root in (pilot, inputs, code) for path in root.iterdir()}
    model = SimpleNamespace(model="logistic", configuration={"C": 10.}, fit_cutoff="2025-11-01", train_count=1,
                            predict=lambda features: np.full(len(features), .6))
    with patch("nba_study.pregame_live._request") as request, \
            patch("nba_study.pregame_live.fit_pregame") as fit, \
            patch("nba_study.pregame_live.load_model", return_value=model):
        result = replay_pilot_asof(pilot, input_dir=inputs, code_dir=code)
        request.assert_not_called()
        fit.assert_not_called()
    assert result["games"] == 1
    assert result["max_probability_error"] == 0
    assert result["max_feature_error"] == 0
    assert result["as_of_forecast_utc"] == metadata["forecast_utc"]
    assert before == {str(path): path.read_bytes() for root in (pilot, inputs, code) for path in root.iterdir()}


def test_source_captured_after_forecast_is_rejected(saved_pilot):
    pilot, inputs, code, metadata, _, _ = saved_pilot
    metadata["sources"]["game_logs"]["retrieved_at_utc"] = "2026-12-07T02:00:01+00:00"
    (pilot / "pilot.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="after.*forecast"):
        verify_pilot_artifacts(pilot, input_dir=inputs, code_dir=code)


def test_reconciliation_tracks_all_games_when_team_logs_arrive_at_different_times(saved_pilot):
    pilot, inputs, code, metadata, forecast, inventory = saved_pilot
    ids = ["0022601212", "0022601213", "0022601214", "0022601215"]
    forecasts = pd.concat([forecast.assign(game_id=game_id) for game_id in ids], ignore_index=True)
    current = pd.concat([inventory.loc[inventory.status == 1].assign(game_id=game_id)
                         for game_id in ids], ignore_index=True)
    current["status"] = [3, 3, 3, 1]
    current.loc[2, "tipoff_utc"] += pd.Timedelta(minutes=5)
    logs = json.loads((pilot / "game_logs.json").read_text())
    logs["resultSets"][0]["rowSet"] = [
        [ids[0], "22026", "1", "HME", "2026-12-07", "HME vs. AWY", 108, "W"],
        [ids[0], "22026", "2", "AWY", "2026-12-07", "AWY @ HME", 101, "L"],
        [ids[1], "22026", "1", "HME", "2026-12-07", "HME vs. AWY", 100, "W"],
        [ids[2], "22026", "1", "HME", "2026-12-07", "HME vs. AWY", 100, "W"],
        [ids[2], "22026", "2", "AWY", "2026-12-07", "AWY @ HME", 99, "L"],
        [ids[2], "22026", "2", "AWY", "2026-12-07", "AWY @ HME", 99, "L"],
    ]
    timestamp = "2026-12-08T04:00:00+00:00"
    responses = [({}, b"{}", timestamp, {}), (logs, json.dumps(logs).encode(), timestamp, {})]
    ledger_before = (pilot / "forecasts.csv").read_bytes()
    with patch("nba_study.pregame_live._verified_pilot", return_value=(metadata, forecasts, {})), \
            patch("nba_study.pregame_live.fixture_inventory", return_value=current), \
            patch("nba_study.pregame_live._request", side_effect=responses):
        resolve_pilot(pilot, input_dir=inputs, code_dir=code)

    directory, = (pilot / "reconciliations").iterdir()
    outcomes = pd.read_csv(directory / "outcomes.csv", dtype={"game_id": str}).set_index("game_id")
    assert outcomes.resolution.to_dict() == dict(zip(ids, [
        "scored", "final_awaiting_log", "fixture_changed", "pending",
    ]))
    assert outcomes.loc[ids[0], ["home_points", "away_points", "home_win"]].tolist() == [108, 101, 1]
    assert outcomes.loc[ids[1]:, ["home_points", "away_points", "home_win"]].isna().all().all()
    assert (pilot / "forecasts.csv").read_bytes() == ledger_before


def _postfinal_documents(pilot, *, extra_history=True):
    schedule = json.loads((pilot / "schedule_initial.json").read_text())
    games = schedule["leagueSchedule"]["gameDates"][0]["games"]
    games[-1]["gameStatus"] = 3
    logs = json.loads((pilot / "game_logs.json").read_text())
    rows = logs["resultSets"][0]["rowSet"]
    rows.extend([
        ["0022601212", "22026", "1", "HME", "2026-12-07", "HME vs. AWY", 108, "W"],
        ["0022601212", "22026", "2", "AWY", "2026-12-07", "AWY @ HME", 101, "L"],
    ])
    if extra_history:
        # An earlier NBA date that was unavailable when the original pilot locked.
        earlier = dict(games[0], gameId="0022600002", gameDateEst="2026-11-15")
        later = dict(games[0], gameId="0022601213", gameDateEst="2026-12-08")
        games.extend([earlier, later])
        for identifier, day in [("0022600002", "2026-11-15"), ("0022601213", "2026-12-08")]:
            rows.extend([[identifier, "22026", "1", "HME", day, "HME vs. AWY", 80, "L"],
                         [identifier, "22026", "2", "AWY", day, "AWY @ HME", 90, "W"]])
    return schedule, logs


def _postfinal_model(pilot):
    original = pd.read_csv(pilot / "pregame_features.csv").season_margin_diff.iloc[0]
    return SimpleNamespace(model="logistic", configuration={"C": 10.}, fit_cutoff="2025-11-01", train_count=1,
                           predict=lambda frame: .6 + .001 * (frame.season_margin_diff.to_numpy() - original))


def test_postfinal_replay_excludes_targets_later_and_originally_unavailable_games(saved_pilot):
    import nba_study.pregame_live as live
    pilot, inputs, code, _, _, _ = saved_pilot
    schedule, logs = _postfinal_documents(pilot)
    assert hasattr(live, "replay_pilot_postfinal"), "Post-finals as-of-eligibility replay is missing"
    with patch.object(live, "load_model", return_value=_postfinal_model(pilot)), \
            patch.object(live, "_request") as request, patch.object(live, "fit_pregame") as fit:
        report = live.replay_pilot_postfinal(pilot, schedule, logs, input_dir=inputs, code_dir=code)
        # All fresh target, later and earlier-but-unavailable scores can change freely.
        for row in logs["resultSets"][0]["rowSet"]:
            if row[0] != "0022600001":
                row[-2] += 50
        mutated = live.replay_pilot_postfinal(pilot, schedule, logs, input_dir=inputs, code_dir=code)
        request.assert_not_called()
        fit.assert_not_called()
    assert report["verified"] is True
    assert report["original_history_ids"] == ["0022600001"]
    assert report["excluded_fresh_log_ids"] == ["0022600002", "0022601212", "0022601213"]
    assert report["replay_rows"] == mutated["replay_rows"]
    assert report["max_feature_error"] == report["max_probability_error"] == 0


def test_postfinal_replay_explicitly_flags_revision_of_an_original_history_result(saved_pilot):
    import nba_study.pregame_live as live
    pilot, inputs, code, _, _, _ = saved_pilot
    schedule, logs = _postfinal_documents(pilot)
    logs["resultSets"][0]["rowSet"][0][-2] = 200
    assert hasattr(live, "replay_pilot_postfinal"), "Post-finals revision audit is missing"
    with patch.object(live, "load_model", return_value=_postfinal_model(pilot)):
        report = live.replay_pilot_postfinal(pilot, schedule, logs, input_dir=inputs, code_dir=code)
    assert report["verified"] is False
    assert report["revisions_alter_replay"] is True
    assert report["history_revisions"][0]["game_id"] == "0022600001"
    assert "home_points" in report["history_revisions"][0]["changed_columns"]
    assert report["max_feature_error"] > 0
    assert report["max_probability_error"] > 0


def test_postfinal_replay_records_missing_original_history_instead_of_adding_new_history(saved_pilot):
    import nba_study.pregame_live as live
    pilot, inputs, code, _, _, _ = saved_pilot
    schedule, logs = _postfinal_documents(pilot)
    logs["resultSets"][0]["rowSet"] = [r for r in logs["resultSets"][0]["rowSet"] if r[0] != "0022600001"]
    assert hasattr(live, "replay_pilot_postfinal"), "Post-finals missing-history audit is missing"
    with patch.object(live, "load_model") as model:
        report = live.replay_pilot_postfinal(pilot, schedule, logs, input_dir=inputs, code_dir=code)
        model.assert_not_called()
    assert report["verified"] is False
    assert report["status"] == "history_unavailable"
    assert report["missing_original_history_ids"] == ["0022600001"]
    assert report["replay_rows"] == []


def test_postfinal_replay_waits_for_the_whole_locked_cohort(saved_pilot):
    import nba_study.pregame_live as live
    pilot, inputs, code, _, _, _ = saved_pilot
    schedule, logs = _postfinal_documents(pilot)
    schedule["leagueSchedule"]["gameDates"][0]["games"][1]["gameStatus"] = 1
    assert hasattr(live, "replay_pilot_postfinal"), "Post-finals eligibility gate is missing"
    with pytest.raises(ValueError, match="fully accounted"):
        live.replay_pilot_postfinal(pilot, schedule, logs, input_dir=inputs, code_dir=code)


def test_postfinal_fixture_change_is_accounted_but_never_scored(saved_pilot):
    import nba_study.pregame_live as live
    pilot, inputs, code, _, _, _ = saved_pilot
    schedule, logs = _postfinal_documents(pilot)
    schedule["leagueSchedule"]["gameDates"][0]["games"][1]["isNeutral"] = True
    assert hasattr(live, "replay_pilot_postfinal"), "Post-finals fixture accounting is missing"
    with patch.object(live, "load_model", return_value=_postfinal_model(pilot)):
        report = live.replay_pilot_postfinal(pilot, schedule, logs, input_dir=inputs, code_dir=code)
    assert report["fixture_accounting"] == {"0022601212": "fixture_changed"}
    assert report["valid_final_ids"] == []
    assert report["verified"] is True


def test_reconciliation_persists_separate_postfinal_evidence_and_keeps_the_original_lock(saved_pilot):
    import nba_study.pregame_live as live
    pilot, inputs, code, _, _, _ = saved_pilot
    schedule, logs = _postfinal_documents(pilot)
    timestamp = "2026-12-08T04:00:00+00:00"
    responses = [(doc, json.dumps(doc).encode(), timestamp, {}) for doc in (schedule, logs)]
    before = {path.name: digest(path) for path in pilot.iterdir() if path.is_file()}
    with patch.object(live, "_request", side_effect=responses), \
            patch.object(live, "load_model", return_value=_postfinal_model(pilot)), \
            patch.object(live, "fit_pregame") as fit:
        resolve_pilot(pilot, input_dir=inputs, code_dir=code)
        fit.assert_not_called()
    directory, = (pilot / "reconciliations").iterdir()
    assert (directory / "postfinal_replay.json").is_file(), "Reconciliation lacks durable post-finals replay evidence"
    report = json.loads((directory / "postfinal_replay.json").read_text())
    summary = json.loads((directory / "reconciliation.json").read_text())
    assert report["verified"] is True
    assert report["sources"]["logs"]["sha256"] == digest(directory / "logs.json")
    assert summary["postfinal_replay"]["sha256"] == digest(directory / "postfinal_replay.json")
    assert before == {path.name: digest(path) for path in pilot.iterdir() if path.is_file()}


def test_originally_pending_game_can_disappear_from_fresh_history_without_entering_replay(saved_pilot):
    import nba_study.pregame_live as live
    pilot, inputs, code, metadata, _, _ = saved_pilot
    schedule, logs = _postfinal_documents(pilot, extra_history=False)
    # This earlier pending game involved other teams and was omitted from the availability ledger.
    for name in ("schedule_initial", "schedule_confirmation"):
        document = json.loads((pilot / f"{name}.json").read_text())
        pending = dict(document["leagueSchedule"]["gameDates"][0]["games"][0],
                       gameId="0022600002", gameDateEst="2026-11-15", gameStatus=1,
                       homeTeam={"teamId": "3", "teamTricode": "THR"},
                       awayTeam={"teamId": "4", "teamTricode": "FOR"})
        document["leagueSchedule"]["gameDates"][0]["games"].append(pending)
        path = pilot / f"{name}.json"
        path.write_text(json.dumps(document))
        metadata["sources"][name]["sha256"] = digest(path)
    (pilot / "pilot.json").write_text(json.dumps(metadata))
    with patch.object(live, "load_model", return_value=_postfinal_model(pilot)):
        report = live.replay_pilot_postfinal(pilot, schedule, logs, input_dir=inputs, code_dir=code)
    assert report["verified"] is True
    assert report["original_history_ids"] == ["0022600001"]


def test_postfinal_acceptance_requires_exact_features_even_within_numeric_tolerance(saved_pilot):
    import nba_study.pregame_live as live
    pilot, inputs, code, _, _, _ = saved_pilot
    schedule, logs = _postfinal_documents(pilot)
    original_replay = live.replay_features

    def tiny_change(*args, **kwargs):
        frame = original_replay(*args, **kwargs)
        frame["season_margin_diff"] += 5e-13
        return frame

    with patch.object(live, "load_model", return_value=_postfinal_model(pilot)), \
            patch.object(live, "replay_features", side_effect=tiny_change):
        report = live.replay_pilot_postfinal(pilot, schedule, logs, input_dir=inputs, code_dir=code)
    assert report["strict_features_equal_exactly"] is False
    assert report["verified"] is False, "Closeout must require exact strict-feature equality"
    assert report["strict_features_within_tolerance"] is True


def test_reconciliation_keeps_settled_outcomes_when_postfinal_validation_fails(saved_pilot):
    import nba_study.pregame_live as live
    pilot, inputs, code, _, _, _ = saved_pilot
    schedule, logs = _postfinal_documents(pilot)
    timestamp = "2026-12-08T04:00:00+00:00"
    responses = [(doc, json.dumps(doc).encode(), timestamp, {}) for doc in (schedule, logs)]
    with patch.object(live, "_request", side_effect=responses), \
            patch.object(live, "replay_pilot_postfinal", side_effect=ValueError("Malformed fresh history")):
        resolve_pilot(pilot, input_dir=inputs, code_dir=code)
    directory, = (pilot / "reconciliations").iterdir()
    outcomes = pd.read_csv(directory / "outcomes.csv")
    report = json.loads((directory / "postfinal_replay.json").read_text())
    assert outcomes.resolution.tolist() == ["scored"]
    assert report["verified"] is False
    assert report["status"] == "validation_failed"
    assert "Malformed fresh history" in report["error"]
    assert (directory / "reconciliation.json").is_file()


def test_normal_reconciliation_does_not_close_early_terminal_fixture_flags(saved_pilot):
    import nba_study.pregame_live as live
    pilot, inputs, code, _, _, _ = saved_pilot
    schedule, _ = _postfinal_documents(pilot)
    schedule["leagueSchedule"]["gameDates"][0]["games"][1]["isNeutral"] = True
    response = (schedule, json.dumps(schedule).encode(), "2026-12-07T03:00:00+00:00", {})
    with patch.object(live, "_request", side_effect=[response]) as request, \
            patch.object(live, "replay_pilot_postfinal") as replay:
        resolve_pilot(pilot, input_dir=inputs, code_dir=code)
        assert request.call_count == 1
        replay.assert_not_called()
    directory, = (pilot / "reconciliations").iterdir()
    summary = json.loads((directory / "reconciliation.json").read_text())
    assert summary["postfinal_replay"]["status"] == "not_ready"
    assert summary["postfinal_replay"]["reason"] == "original_tipoff_window_not_elapsed"
