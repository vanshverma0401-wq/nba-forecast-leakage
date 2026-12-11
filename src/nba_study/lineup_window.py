"""Run one finite, pinned-slate capture window; this module schedules no jobs."""

import argparse
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import time

from . import lineup_capture


PINNED_SLATE_SHA256 = "627c6f91d3761c77ccc23fa64c4d126b83f410f0a81f41b3965d539105da1e82"
LOOKAHEAD = timedelta(minutes=12)
POLL_SECONDS = 60
MAX_ATTEMPTS = 13


def _now():
    return datetime.now(timezone.utc)


def _utc(value):
    stamp = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        raise ValueError("Window timestamps need an explicit timezone")
    return stamp.astimezone(timezone.utc)


def _sources(directory, manifest):
    sources = manifest["sources"]
    for receipt in sources.values():
        if not isinstance(receipt, dict) or "filename" not in receipt:
            continue
        name = receipt["filename"]
        if not isinstance(name, str) or Path(name).name != name:
            raise ValueError("Capture source filename must be a local basename")
        if sha256((directory / name).read_bytes()).hexdigest() != receipt.get("sha256"):
            raise ValueError(f"Capture source hash differs: {name}")
    return sources


def load_slate(path, *, expected_sha256=PINNED_SLATE_SHA256):
    """Verify the pinned manifest, source bytes, collector and original fixtures."""
    path = Path(path).resolve()
    body = path.read_bytes()
    if sha256(body).hexdigest() != expected_sha256:
        raise ValueError("The pinned slate manifest hash differs")
    manifest = json.loads(body)
    day = date.fromisoformat(manifest["nba_date"])
    if (manifest.get("schema_version") != 1 or manifest.get("deadline_minutes_before_tip") != 15
            or path.parent.parent.name != day.isoformat()):
        raise ValueError("The pinned slate layout or deadline contract differs")
    collector = sha256(Path(lineup_capture.__file__).read_bytes()).hexdigest()
    if manifest.get("collector_sha256") != collector:
        raise ValueError("The pinned slate collector code hash differs")
    sources = _sources(path.parent, manifest)
    schedule = json.loads((path.parent / sources["schedule"]["filename"]).read_bytes())
    raw_games = [game for item in schedule["leagueSchedule"]["gameDates"] for game in item["games"]
                 if game["gameDateEst"][:10] == day.isoformat()]
    indexed = {game["gameId"]: game for game in raw_games}
    games = {game["game_id"]: game for game in manifest["games"]}
    if not games or len(games) != len(manifest["games"]) or len(indexed) != len(raw_games) or set(games) != set(indexed):
        raise ValueError("The pinned slate must account for each scheduled fixture exactly once")
    for game_id, game in games.items():
        raw = indexed[game_id]
        if (not game_id.startswith("002") or raw["gameStatus"] != 1
                or not game.get("schedule_pregame")
                or any(str(game[f"{side}_team_id"]) != str(raw[f"{side}Team"]["teamId"])
                       for side in ("home", "away"))
                or game["matchup"] != f"{raw['awayTeam']['teamTricode']}@{raw['homeTeam']['teamTricode']}"
                or _utc(game["scheduled_tipoff_utc"]) != _utc(raw["gameDateTimeUTC"])
                or _utc(game["cutoff_utc"]) != _utc(raw["gameDateTimeUTC"]) - lineup_capture.LEAD_TIME):
            raise ValueError(f"The pinned slate fixture differs from its raw schedule: {game_id}")
    return path, manifest


def _decision(game, pinned, sources, observed_at):
    identity = ("game_id", "home_team_id", "away_team_id", "matchup")
    if (any(str(game.get(key)) != str(pinned[key]) for key in identity)
            or _utc(game["scheduled_tipoff_utc"]) != _utc(pinned["scheduled_tipoff_utc"])
            or _utc(game["cutoff_utc"]) != _utc(pinned["cutoff_utc"])):
        return False, "pinned_fixture_changed"
    deadline = _utc(pinned["cutoff_utc"])
    for name in ("schedule", "lineups", "injury_report"):
        receipt = sources.get(name)
        if not isinstance(receipt, dict) or not receipt.get("retrieved_at_utc"):
            return False, f"{name}_missing_retrieval_time"
        if not receipt.get("filename") or not receipt.get("sha256"):
            return False, f"{name}_missing_source_body"
        received = _utc(receipt["retrieved_at_utc"])
        if received >= deadline:
            return False, f"{name}_received_at_or_after_cutoff"
        if received > observed_at:
            return False, f"{name}_receipt_in_future"
    injury = sources["injury_report"]
    lineup_capture.require_report_before_cutoff(
        _utc(injury["issued_utc"]), _utc(injury["last_modified_utc"]), deadline)
    valid = (game.get("both_inputs_eligible") is True and game.get("schedule_pregame") is True
             and game.get("schedule_observed_before_cutoff") is True
             and game.get("lineups", {}).get("status") == "confirmed_both"
             and game.get("injury_report", {}).get("status") == "complete")
    return valid, "timely" if valid else "inputs_not_eligible"


def run_window(slate, *, dry_run=False, expected_sha256=PINNED_SLATE_SHA256,
               now=None, sleep=None, capture=None):
    """Select future cutoffs within 12 minutes once, then poll only that set.

    No capture invocation begins at or after its original cutoff. An already-running
    capture may finish later; its raw evidence is retained but not accepted.
    Existing successful captures are reused. Dry runs never fetch or write.
    """
    now, sleep, capture = now or _now, sleep or time.sleep, capture or lineup_capture.capture_day
    path, pinned = load_slate(slate, expected_sha256=expected_sha256)
    day = date.fromisoformat(pinned["nba_date"])
    parent = path.parent.parent
    started = _utc(now())
    fixtures = {game["game_id"]: game for game in pinned["games"]}
    due = {key for key, game in fixtures.items() if started < _utc(game["cutoff_utc"]) <= started + LOOKAHEAD}
    states = {key: {"game_id": key, "matchup": game["matchup"], "cutoff_utc": game["cutoff_utc"],
                    "selected_this_window": key in due, "status": "pending" if key in due else "not_due"}
              for key, game in fixtures.items()}
    invalid, errors, observations = [], [], []

    def inspect(candidate, observed_at):
        try:
            manifest = json.loads(candidate.read_bytes())
            if (manifest.get("collector_sha256") != pinned["collector_sha256"]
                    or manifest.get("nba_date") != pinned["nba_date"]
                    or manifest.get("deadline_minutes_before_tip") != 15):
                raise ValueError("Capture collector, date or deadline contract differs")
            sources = _sources(candidate.parent, manifest)
            listed = {game["game_id"]: game for game in manifest["games"]}
            if len(listed) != len(manifest["games"]):
                raise ValueError("Duplicate capture game IDs")
            for key, state in states.items():
                if key not in listed or state["status"] == "timely":
                    continue
                game = listed[key]
                valid, reason = _decision(game, fixtures[key], sources, observed_at)
                state["last_capture"] = str(candidate.relative_to(parent))
                state["last_decision"] = {"reason": reason, "lineups": game.get("lineups"),
                                           "injury_report": game.get("injury_report")}
                if valid:
                    state["status"] = "timely"
                    state["timely_capture"] = state["last_capture"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            invalid.append({"capture": str(candidate), "error": str(exc)})

    def expire(observed_at):
        for key, state in states.items():
            if state["status"] != "timely" and _utc(fixtures[key]["cutoff_utc"]) <= observed_at:
                state["status"] = "missed"

    for candidate in sorted(parent.glob("*/capture.json")):
        inspect(candidate, started)
    expire(started)
    attempts = 0
    if not dry_run:
        while attempts < MAX_ATTEMPTS:
            current = _utc(now())
            expire(current)
            pending = [key for key in due if states[key]["status"] == "pending"]
            if not pending:
                break
            attempts += 1
            try:
                directory, _ = capture(day, output_dir=parent.parent)
                candidate = Path(directory) / "capture.json"
                observations.append(str(candidate))
                inspect(candidate, _utc(now()))
            except Exception as exc:
                errors.append({"attempt": attempts, "error": f"{type(exc).__name__}: {exc}"})
            current = _utc(now())
            expire(current)
            pending = [key for key in due if states[key]["status"] == "pending"]
            if pending and attempts < MAX_ATTEMPTS:
                remaining = min((_utc(fixtures[key]["cutoff_utc"]) - current).total_seconds() for key in pending)
                if remaining > 0:
                    sleep(min(POLL_SECONDS, remaining))
    finished = _utc(now())
    expire(finished)
    counts = {name: 0 for name in ("timely", "missed", "pending", "not_due")}
    counts.update(Counter(state["status"] for state in states.values()))
    status = ("nothing_due" if not due else "dry_run" if dry_run else
              "attempt_limit" if any(states[key]["status"] == "pending" for key in due) else "window_complete")
    result = {"schema_version": 1, "status": status, "nba_date": day.isoformat(),
              "slate_sha256": expected_sha256, "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "started_at_utc": started.isoformat(), "completed_at_utc": finished.isoformat(),
              "lookahead_minutes": 12, "poll_seconds": POLL_SECONDS, "due_count": len(due),
              "attempts": attempts, "counts": counts, "games": list(states.values()),
              "observations": observations, "invalid_observations": invalid, "errors": errors}
    if not dry_run:
        directory = parent / "window_runs"
        directory.mkdir(exist_ok=True)
        receipt = directory / f"{started.strftime('%Y%m%dT%H%M%S%fZ')}.json"
        result["receipt"] = str(receipt)
        with receipt.open("x") as stream:
            stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slate", required=True, type=Path, help="The pinned initial capture.json")
    parser.add_argument("--dry-run", action="store_true", help="Verify and report without fetching, sleeping or writing")
    parser.add_argument("--at", help="UTC/offset timestamp for a dry run only; actual UTC is used otherwise")
    args = parser.parse_args()
    if args.at and not args.dry_run:
        parser.error("--at is allowed only with --dry-run")
    try:
        stamp = _utc(args.at) if args.at else None
        result = run_window(args.slate, dry_run=args.dry_run, now=(lambda: stamp) if stamp else None)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    report = {key: result[key] for key in ("status", "nba_date", "due_count", "attempts", "counts")}
    report["games"] = [{key: game[key] for key in ("game_id", "matchup", "cutoff_utc", "status")}
                       for game in result["games"] if game["selected_this_window"] or game["status"] == "missed"]
    if "receipt" in result:
        report["receipt"] = result["receipt"]
    report["errors"] = result["errors"]
    report["invalid_observation_count"] = len(result["invalid_observations"])
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
