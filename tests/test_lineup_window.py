from datetime import datetime, timedelta, timezone
from hashlib import sha256
import importlib
import json
from pathlib import Path

import pytest


UTC = timezone.utc
START = datetime(2026, 12, 10, 23, 35, tzinfo=UTC)
CUTOFF = START + timedelta(minutes=10)


class Clock:
    def __init__(self, now=START):
        self.value = now
        self.sleeps = []

    def now(self):
        return self.value

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.value += timedelta(seconds=seconds)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return sha256(path.read_bytes()).hexdigest()


def fixture(game_id="0022601216", cutoff=CUTOFF):
    return {"game_id": game_id, "matchup": "NYK@CHA", "home_team_id": "1610612766",
            "away_team_id": "1610612752", "scheduled_tipoff_utc": (cutoff + timedelta(minutes=15)).isoformat(),
            "cutoff_utc": cutoff.isoformat(), "schedule_pregame": True,
            "schedule_observed_before_cutoff": True, "lineups": {"status": "source_unavailable"},
            "injury_report": {"status": "incomplete_submission"}, "both_inputs_eligible": False}


def make_slate(tmp_path, fixtures=None):
    fixtures = fixtures or [fixture()]
    directory = tmp_path / "2026-12-10" / "initial"
    schedule = {"leagueSchedule": {"gameDates": [{"games": [
        {"gameId": x["game_id"], "gameDateEst": "2026-12-10T00:00:00Z",
         "gameDateTimeUTC": x["scheduled_tipoff_utc"], "gameStatus": 1,
         "homeTeam": {"teamId": int(x["home_team_id"]), "teamTricode": "CHA"},
         "awayTeam": {"teamId": int(x["away_team_id"]), "teamTricode": "NYK"}}
        for x in fixtures]}]}}
    digest = write_json(directory / "schedule.json", schedule)
    from nba_study import lineup_capture
    manifest = {"schema_version": 1, "nba_date": "2026-12-10", "deadline_minutes_before_tip": 15,
                "collector_sha256": sha256(Path(lineup_capture.__file__).read_bytes()).hexdigest(),
                "sources": {"schedule": {"filename": "schedule.json", "sha256": digest}},
                "games": fixtures}
    path = directory / "capture.json"
    return path, write_json(path, manifest)


def observation(slate, name, at, *, eligible=True, cutoff=None):
    original = json.loads(slate.read_text())
    manifest = json.loads(slate.read_text())
    directory = slate.parent.parent / name
    digest = write_json(directory / "response.json", {"observed": at.isoformat()})
    manifest["sources"] = {
        source: {"filename": "response.json", "sha256": digest, "retrieved_at_utc": at.isoformat(),
                 "issued_utc": (at - timedelta(minutes=5)).isoformat(),
                 "last_modified_utc": (at - timedelta(minutes=4)).isoformat()}
        for source in ("schedule", "lineups", "injury_report")}
    for game in manifest["games"]:
        game["lineups"] = {"status": "confirmed_both" if eligible else "unconfirmed"}
        game["injury_report"] = {"status": "complete"}
        game["both_inputs_eligible"] = eligible
        if cutoff is not None:
            game["cutoff_utc"] = cutoff.isoformat()
            game["scheduled_tipoff_utc"] = (cutoff + timedelta(minutes=15)).isoformat()
    write_json(directory / "capture.json", manifest)
    return directory, manifest


def module():
    return importlib.import_module("nba_study.lineup_window")


def test_nothing_due_never_fetches_or_sleeps(tmp_path):
    slate, pin = make_slate(tmp_path)
    clock = Clock(START - timedelta(hours=1))
    def forbidden(*args, **kwargs):
        pytest.fail("Nothing due must not fetch")
    result = module().run_window(slate, expected_sha256=pin, now=clock.now, sleep=forbidden,
                                 capture=forbidden, dry_run=True)
    assert result["status"] == "nothing_due"
    assert result["due_count"] == result["attempts"] == 0
    assert result["counts"]["not_due"] == 1


def test_changed_pinned_manifest_is_rejected_before_fetch(tmp_path):
    slate, pin = make_slate(tmp_path)
    slate.write_text(slate.read_text() + " ")
    with pytest.raises(ValueError, match="pinned slate"):
        module().run_window(slate, expected_sha256=pin, dry_run=True)


def test_corrupt_schedule_source_is_rejected(tmp_path):
    slate, pin = make_slate(tmp_path)
    (slate.parent / "schedule.json").write_text("{}")
    with pytest.raises(ValueError, match="source hash"):
        module().run_window(slate, expected_sha256=pin, dry_run=True)


def test_retry_stops_at_first_timely_success_and_saves_receipt(tmp_path):
    slate, pin = make_slate(tmp_path)
    clock = Clock()
    calls = []
    def capture(day, *, output_dir):
        calls.append((day.isoformat(), Path(output_dir)))
        return observation(slate, f"observed-{len(calls)}", clock.now(), eligible=len(calls) == 2)
    result = module().run_window(slate, expected_sha256=pin, now=clock.now,
                                 sleep=clock.sleep, capture=capture)
    assert result["counts"]["timely"] == 1
    assert result["attempts"] == 2
    assert clock.sleeps == [60]
    assert calls == [("2026-12-10", tmp_path)] * 2
    saved = json.loads(Path(result["receipt"]).read_text())
    assert saved["slate_sha256"] == pin
    assert saved["games"][0]["status"] == "timely"


def test_existing_timely_capture_prevents_another_fetch(tmp_path):
    slate, pin = make_slate(tmp_path)
    observation(slate, "prior", START - timedelta(minutes=2))
    def forbidden(*args, **kwargs):
        pytest.fail("Already captured must not fetch")
    result = module().run_window(slate, expected_sha256=pin, now=lambda: START,
                                 capture=forbidden, dry_run=True)
    assert result["attempts"] == 0
    assert result["counts"]["timely"] == 1


@pytest.mark.parametrize("moved_deadline", [False, True])
def test_inflight_late_capture_is_saved_but_never_accepted(tmp_path, moved_deadline):
    slate, pin = make_slate(tmp_path)
    clock = Clock(CUTOFF - timedelta(seconds=20))
    calls = []
    def capture(*args, **kwargs):
        calls.append(True)
        clock.value = CUTOFF + timedelta(seconds=1)
        return observation(slate, "late", clock.now(),
                           cutoff=CUTOFF + timedelta(minutes=30) if moved_deadline else None)
    result = module().run_window(slate, expected_sha256=pin, now=clock.now,
                                 sleep=clock.sleep, capture=capture)
    assert len(calls) == 1
    assert result["counts"]["missed"] == 1
    assert result["counts"]["timely"] == 0
    assert result["games"][0]["last_decision"]
    assert (slate.parent.parent / "late" / "capture.json").is_file()


def test_dry_run_of_due_window_has_no_writes_or_fetches(tmp_path):
    slate, pin = make_slate(tmp_path)
    before = set(tmp_path.rglob("*"))
    def forbidden(*args, **kwargs):
        pytest.fail("Dry run must not fetch or sleep")
    result = module().run_window(slate, expected_sha256=pin, now=lambda: START,
                                 sleep=forbidden, capture=forbidden, dry_run=True)
    assert result["status"] == "dry_run"
    assert result["due_count"] == 1
    assert set(tmp_path.rglob("*")) == before


def test_future_group_is_not_added_during_selected_window(tmp_path):
    slate, pin = make_slate(tmp_path, [fixture(), fixture("0022601217", CUTOFF + timedelta(minutes=30))])
    clock = Clock(CUTOFF - timedelta(seconds=30))
    def capture(*args, **kwargs):
        clock.value = CUTOFF
        return observation(slate, "late", clock.now(), eligible=False)
    result = module().run_window(slate, expected_sha256=pin, now=clock.now,
                                 sleep=clock.sleep, capture=capture)
    assert result["attempts"] == 1
    assert result["due_count"] == 1
    assert result["counts"]["missed"] == result["counts"]["not_due"] == 1


def test_at_or_after_original_deadline_does_not_fetch(tmp_path):
    slate, pin = make_slate(tmp_path)
    def forbidden(*args, **kwargs):
        pytest.fail("Expired cutoff must not fetch")
    result = module().run_window(slate, expected_sha256=pin, now=lambda: CUTOFF,
                                 capture=forbidden, sleep=forbidden, dry_run=True)
    assert result["status"] == "nothing_due"
    assert result["counts"]["missed"] == 1


def test_retries_end_at_deadline_with_sleep_shortened_to_remaining_time(tmp_path):
    slate, pin = make_slate(tmp_path)
    clock = Clock(CUTOFF - timedelta(seconds=90))
    calls = []
    def capture(*args, **kwargs):
        calls.append(clock.now())
        return observation(slate, f"attempt-{len(calls)}", clock.now(), eligible=False)
    result = module().run_window(slate, expected_sha256=pin, now=clock.now,
                                 sleep=clock.sleep, capture=capture)
    assert calls == [CUTOFF - timedelta(seconds=90), CUTOFF - timedelta(seconds=30)]
    assert clock.sleeps == [60, 30]
    assert result["counts"]["missed"] == 1


def test_saved_success_requires_hashed_source_bodies(tmp_path):
    slate, pin = make_slate(tmp_path)
    directory, manifest = observation(slate, "invalid", START)
    for receipt in manifest["sources"].values():
        del receipt["filename"]
        del receipt["sha256"]
    write_json(directory / "capture.json", manifest)
    result = module().run_window(slate, expected_sha256=pin, now=lambda: START, dry_run=True)
    assert result["counts"]["timely"] == 0
    assert result["counts"]["pending"] == 1
    assert result["games"][0]["last_decision"]["reason"].endswith("missing_source_body")
