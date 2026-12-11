from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import importlib
import json
from pathlib import Path

import pytest


DAY = date(2026, 12, 10)
START = datetime(2026, 12, 10, 23, 40, tzinfo=timezone.utc)


class Clock:
    def __init__(self, stamp=START):
        self.stamp = stamp
        self.sleeps = []

    def now(self):
        return self.stamp

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.stamp += timedelta(seconds=seconds)

    def monotonic(self):
        return self.stamp.timestamp()


def module():
    return importlib.import_module("nba_study.lineup_daily")


def schedule(*, games=True, nonregular=False):
    rows = []
    if games:
        for i, tip in enumerate(["2026-12-11T00:00:00Z", "2026-12-11T00:30:00Z"], 1):
            rows.append({"gameId": f"002260000{i}", "gameDateEst": "2026-12-10T00:00:00Z",
                         "gameDateTimeUTC": tip, "gameStatus": 1, "postponedStatus": "A", "isNeutral": False,
                         "homeTeam": {"teamId": 1610612738, "teamTricode": "BOS"},
                         "awayTeam": {"teamId": 1610612737, "teamTricode": "ATL"}})
    if nonregular:
        rows.append({"gameId": "0062600001", "gameDateEst": "2026-12-10T00:00:00Z",
                     "gameDateTimeUTC": "2026-12-11T01:00:00Z"})
    return {"leagueSchedule": {"seasonYear": "2026-27", "gameDates": [{"games": rows}]}}


def fetched(document, clock):
    body = json.dumps(document).encode()
    return document, body, clock.now().isoformat(), {"Season": "2026-27", "LeagueID": "00"}


def observation(output, name, clock, *, source_time=None):
    from nba_study import lineup_capture
    stamp = source_time or clock.now()
    directory = Path(output) / DAY.isoformat() / name
    directory.mkdir(parents=True)
    body = json.dumps({"observed": stamp.isoformat()}).encode()
    (directory / "response.json").write_bytes(body)
    sources = {key: {"filename": "response.json", "sha256": sha256(body).hexdigest(),
                     "retrieved_at_utc": stamp.isoformat(),
                     "issued_utc": (stamp - timedelta(minutes=5)).isoformat(),
                     "last_modified_utc": (stamp - timedelta(minutes=4)).isoformat()}
               for key in ["schedule", "lineups", "injury_report"]}
    games = []
    for raw in schedule()["leagueSchedule"]["gameDates"][0]["games"]:
        tip = datetime.fromisoformat(raw["gameDateTimeUTC"].replace("Z", "+00:00"))
        games.append({"game_id": raw["gameId"], "home_team_id": "1610612738", "away_team_id": "1610612737",
                      "matchup": "ATL@BOS", "scheduled_tipoff_utc": tip.isoformat(),
                      "cutoff_utc": (tip - timedelta(minutes=15)).isoformat(), "schedule_pregame": True,
                      "schedule_observed_before_cutoff": True, "both_inputs_eligible": True,
                      "lineups": {"status": "confirmed_both"}, "injury_report": {"status": "complete"}})
    manifest = {"schema_version": 1, "nba_date": DAY.isoformat(), "deadline_minutes_before_tip": 15,
                "collector_sha256": sha256(Path(lineup_capture.__file__).read_bytes()).hexdigest(),
                "sources": sources, "games": games}
    (directory / "capture.json").write_text(json.dumps(manifest))
    return directory, manifest


def invoke(tmp_path, clock, document=None, **kwargs):
    return module().run_day(DAY, output_dir=tmp_path / "captures", stop_marker=tmp_path / "stop.json",
                            schedule_fetch=lambda year: fetched(document or schedule(), clock),
                            now=clock.now, sleep=clock.sleep, monotonic=clock.monotonic, **kwargs)


def test_dry_run_lists_regular_windows_and_never_waits_or_writes(tmp_path):
    clock = Clock()
    def forbidden(*args, **kwargs):
        pytest.fail("Dry run must not prepare or capture")
    result = invoke(tmp_path, clock, schedule(nonregular=True), dry_run=True,
                    capture=forbidden, prepare=forbidden)
    assert result["status"] == "dry_run"
    assert result["regular_games"] == 2
    assert result["excluded_nonregular_ids"] == ["0062600001"]
    assert len(result["windows"]) == 2
    assert not list(tmp_path.iterdir())
    assert clock.sleeps == []


def test_no_game_day_calls_prepare_once_without_capture(tmp_path):
    clock = Clock()
    calls = []
    def forbidden(*args, **kwargs):
        pytest.fail("No regular games must not capture")
    result = invoke(tmp_path, clock, schedule(games=False, nonregular=True),
                    prepare=lambda: calls.append("prepare"), capture=forbidden)
    assert result["status"] == "no_regular_games"
    assert calls == ["prepare"]
    assert clock.sleeps == []


def test_groups_reuse_capture_and_invoke_each_game_callback_once(tmp_path):
    clock = Clock()
    captures, callbacks = [], []
    def capture(day, *, output_dir):
        captures.append(clock.now())
        return observation(output_dir, f"capture-{len(captures)}", clock)
    def on_capture(path, ids):
        assert path.name == "capture.json" and path.is_file()
        callbacks.append((tuple(ids), clock.now()))
    result = invoke(tmp_path, clock, capture=capture, on_capture=on_capture)
    assert result["status"] == "day_complete"
    assert result["counts"]["timely"] == 2
    assert len(captures) == 1
    assert [x[0] for x in callbacks] == [("0022600001",), ("0022600002",)]
    assert max(clock.sleeps) <= 60
    assert clock.now() < datetime(2026, 12, 11, 0, 15, tzinfo=timezone.utc)
    again = invoke(tmp_path, clock, capture=capture, on_capture=on_capture)
    assert again["status"] == "day_complete"
    assert len(callbacks) == 2


def test_completion_marker_after_prepare_stops_before_schedule(tmp_path):
    clock = Clock()
    stop = tmp_path / "stop.json"
    def prepare():
        comparison = tmp_path / "comparison.json"
        comparison.write_text('{"complete": true}')
        stop.write_text(json.dumps({"comparison_path": comparison.name,
                                    "comparison_sha256": sha256(comparison.read_bytes()).hexdigest()}))
    def forbidden(*args, **kwargs):
        pytest.fail("Completed study must not request schedule")
    result = module().run_day(DAY, output_dir=tmp_path / "captures", stop_marker=stop,
                              prepare=prepare, schedule_fetch=forbidden, now=clock.now)
    assert result["status"] == "comparison_complete"


def test_invalid_stop_marker_fails_closed_before_prepare_or_fetch(tmp_path):
    stop = tmp_path / "stop.json"
    stop.write_text('{"comparison_path":"missing.json","comparison_sha256":"wrong"}')
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid stop marker must stop all side effects")
    result = module().run_day(DAY, output_dir=tmp_path / "captures", stop_marker=stop,
                              prepare=forbidden, schedule_fetch=forbidden, dry_run=True)
    assert result["status"] == "invalid_stop_marker"


def test_stop_marker_is_observed_during_wait(tmp_path):
    clock = Clock(START - timedelta(hours=1))
    def sleep(seconds):
        clock.sleep(seconds)
        comparison = tmp_path / "comparison.json"
        comparison.write_text("{}")
        (tmp_path / "stop.json").write_text(json.dumps({"comparison_path": comparison.name,
            "comparison_sha256": sha256(comparison.read_bytes()).hexdigest()}))
    def forbidden(*args, **kwargs):
        pytest.fail("Stopped worker must not capture")
    result = module().run_day(DAY, output_dir=tmp_path / "captures", stop_marker=tmp_path / "stop.json",
                              schedule_fetch=lambda year: fetched(schedule(), clock), now=clock.now,
                              sleep=sleep, monotonic=clock.monotonic, capture=forbidden)
    assert result["status"] == "comparison_complete"
    assert len(clock.sleeps) == 1


def test_callback_is_not_called_if_capture_returns_after_deadline(tmp_path):
    clock = Clock()
    document = schedule()
    document["leagueSchedule"]["gameDates"][0]["games"] = document["leagueSchedule"]["gameDates"][0]["games"][:1]
    calls = []
    def capture(day, *, output_dir):
        observed = clock.now()
        clock.stamp += timedelta(minutes=6)
        return observation(output_dir, "returned-late", clock, source_time=observed)
    result = invoke(tmp_path, clock, document, capture=capture, on_capture=lambda *args: calls.append(args))
    assert calls == []
    assert result["games"][0]["callback_status"] == "missed"


def test_durable_callback_claim_is_not_repeated_after_interruption(tmp_path):
    clock = Clock()
    document = schedule()
    document["leagueSchedule"]["gameDates"][0]["games"] = document["leagueSchedule"]["gameDates"][0]["games"][:1]
    calls = []
    def capture(day, *, output_dir):
        return observation(output_dir, "before-interrupt", clock)
    def on_capture(*args):
        calls.append(args)
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        invoke(tmp_path, clock, document, capture=capture, on_capture=on_capture)
    result = invoke(tmp_path, clock, document, capture=capture, on_capture=on_capture)
    assert len(calls) == 1
    assert result["games"][0]["callback_status"] == "interrupted"


def test_competing_worker_does_not_prepare_or_fetch(tmp_path):
    import fcntl
    directory = tmp_path / "captures" / DAY.isoformat() / "daily"
    directory.mkdir(parents=True)
    with (directory / "worker.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        def forbidden(*args, **kwargs):
            pytest.fail("Competing worker must not access sources")
        result = module().run_day(DAY, output_dir=tmp_path / "captures", stop_marker=tmp_path / "stop.json",
                                  schedule_fetch=forbidden, prepare=forbidden)
    assert result["status"] == "already_running"


def test_partial_saved_result_retries_only_unsaved_ids(tmp_path):
    clock = Clock()
    document = schedule()
    document["leagueSchedule"]["gameDates"][0]["games"][1]["gameDateTimeUTC"] = "2026-12-11T00:00:00Z"
    calls, captures = [], []
    def capture(day, *, output_dir):
        captures.append(True)
        directory, manifest = observation(output_dir, "captured", clock)
        manifest["games"][1]["scheduled_tipoff_utc"] = manifest["games"][0]["scheduled_tipoff_utc"]
        manifest["games"][1]["cutoff_utc"] = manifest["games"][0]["cutoff_utc"]
        (directory / "capture.json").write_text(json.dumps(manifest))
        return directory, manifest
    def on_capture(path, ids):
        calls.append(tuple(ids))
        if len(calls) == 1:
            return {"saved": [ids[0]], "excluded": {ids[1]: "logs_not_ready"}}
        return {"saved": list(ids), "excluded": {}}
    result = invoke(tmp_path, clock, document, capture=capture, on_capture=on_capture)
    assert calls == [("0022600001", "0022600002"), ("0022600002",)]
    assert len(captures) == 1
    assert result["locked_study_rows"] == 2
    assert result["callback_counts"]["locked"] == 2
    assert clock.sleeps == [60]


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_detach_transfers_exclusive_lock_and_prevents_idle_sleep_on_mac(tmp_path, monkeypatch, platform):
    import os
    from types import SimpleNamespace
    seen = []
    def fake_popen(command, **kwargs):
        fd = kwargs["pass_fds"][0]
        assert os.fstat(fd).st_ino > 0
        assert kwargs["start_new_session"] and kwargs["close_fds"]
        assert "--lock-fd" in command and "--detach" not in command
        competing = module().run_day(DAY, output_dir=tmp_path / "captures", stop_marker=tmp_path / "stop.json")
        assert competing["status"] == "already_running"
        seen.append(command)
        return SimpleNamespace(pid=12345)
    monkeypatch.setattr(module().subprocess, "Popen", fake_popen)
    monkeypatch.setattr(module().sys, "platform", platform)
    result = module().launch_detached(DAY, output_dir=tmp_path / "captures", stop_marker=tmp_path / "stop.json",
                                      callback="example:record_capture", prepare="example:advance_study")
    assert result["status"] == "launched" and result["pid"] == 12345
    assert len(seen) == 1
    python_command = [module().sys.executable, "-m", "nba_study.lineup_daily"]
    start = ["/usr/bin/caffeinate", "-i"] + python_command if platform == "darwin" else python_command
    assert seen[0][:len(start)] == start
    assert Path(result["log"]).stat().st_mode & 0o777 == 0o600


def test_callback_must_explicitly_account_for_every_candidate_before_retry(tmp_path):
    clock = Clock()
    document = schedule()
    document["leagueSchedule"]["gameDates"][0]["games"] = document["leagueSchedule"]["gameDates"][0]["games"][:1]
    calls = []
    def capture(day, *, output_dir):
        return observation(output_dir, "captured", clock)
    def callback(path, ids):
        calls.append(ids)
        return {"saved": [], "excluded": {}}
    result = invoke(tmp_path, clock, document, capture=capture, on_capture=callback)
    assert len(calls) == 1
    assert result["games"][0]["callback_status"] == "failed"
    assert result["locked_study_rows"] == 0
