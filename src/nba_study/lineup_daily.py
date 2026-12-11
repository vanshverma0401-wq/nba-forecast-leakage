"""Collect one NBA day's regular-season deadline groups, then exit.

Scheduling belongs to the caller. Detached workers are finite child processes,
not services, and share the foreground worker's exclusive per-day file lock.
"""

import argparse
from collections import Counter, defaultdict
from datetime import date, timedelta
import fcntl
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from . import lineup_capture, lineup_window
from .pregame_live import SCHEDULE_URL, _request


STOP_MARKER = Path("artifacts/followups/lineup-study/comparison_complete.json")
MAX_WAIT = timedelta(hours=26)
TERMINAL = {"day_complete", "no_regular_games", "comparison_complete"}
_utc = lineup_window._utc


def _digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def _atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    payload = (json.dumps(value, indent=2, allow_nan=False, default=str) + "\n").encode()
    descriptor, name = tempfile.mkstemp(prefix=".daily-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def stop_status(marker):
    """A malformed completion marker also stops collection, with an error."""
    marker = Path(marker)
    if not marker.exists():
        return None
    try:
        value = json.loads(marker.read_bytes())
        name = value["comparison_path"]
        if not isinstance(name, str) or Path(name).name != name or not name:
            raise ValueError("comparison_path must be a relative basename")
        if _digest(marker.parent / name) != value["comparison_sha256"]:
            raise ValueError("Comparison file hash differs from completion marker")
        return {"status": "comparison_complete", "stop_marker": str(marker),
                "comparison_sha256": value["comparison_sha256"]}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"status": "invalid_stop_marker", "stop_marker": str(marker), "error": str(exc)}


def plan_day(document, nba_date):
    """Keep original regular-season fixtures and exclude other competition types."""
    year = nba_date.year if nba_date.month >= 9 else nba_date.year - 1
    schedule = document["leagueSchedule"]
    if schedule["seasonYear"] != f"{year}-{(year + 1) % 100:02d}":
        raise ValueError("Official schedule season differs from the requested date")
    fixtures, excluded, seen = [], [], set()
    for item in schedule["gameDates"]:
        for game in item["games"]:
            if str(game["gameDateEst"])[:10] != nba_date.isoformat():
                continue
            key = str(game["gameId"])
            if key in seen:
                raise ValueError("Duplicate game ID in official daily schedule")
            seen.add(key)
            if not key.startswith(f"002{year % 100:02d}"):
                excluded.append(key)
                continue
            tip = _utc(game["gameDateTimeUTC"])
            home, away = game["homeTeam"], game["awayTeam"]
            if not home.get("teamId") or not away.get("teamId"):
                raise ValueError("Regular-season fixture has unknown teams")
            pregame = int(game["gameStatus"]) == 1 and game.get("postponedStatus") in (None, "", "A", "N")
            fixtures.append({"game_id": key, "matchup": f"{away['teamTricode']}@{home['teamTricode']}",
                             "home_team_id": str(home["teamId"]), "away_team_id": str(away["teamId"]),
                             "scheduled_tipoff_utc": tip.isoformat(),
                             "cutoff_utc": (tip - lineup_capture.LEAD_TIME).isoformat(),
                             "schedule_pregame": pregame})
    fixtures.sort(key=lambda value: (value["cutoff_utc"], value["game_id"]))
    groups = defaultdict(list)
    for game in fixtures:
        groups[game["cutoff_utc"]].append(game["game_id"])
    windows = [{"opens_utc": (_utc(cutoff) - lineup_window.LOOKAHEAD).isoformat(),
                "cutoff_utc": cutoff, "game_ids": keys} for cutoff, keys in sorted(groups.items())]
    return {"nba_date": nba_date.isoformat(), "regular_games": len(fixtures), "games": fixtures,
            "windows": windows, "excluded_nonregular_ids": sorted(excluded)}


def _codes():
    return {Path(module.__file__).name: _digest(module.__file__)
            for module in (sys.modules[__name__], lineup_capture, lineup_window)}


def _identity(function):
    return None if function is None else f"{function.__module__}:{function.__qualname__}"


def _lock(directory, inherited=None):
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = directory / "worker.lock"
    if inherited is None:
        descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    else:
        descriptor = inherited
        stat, expected = os.fstat(descriptor), path.stat()
        if (stat.st_dev, stat.st_ino) != (expected.st_dev, expected.st_ino):
            raise ValueError("Inherited worker lock is not this day's lock")
    handle = os.fdopen(descriptor, "a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def run_day(nba_date=None, *, output_dir=lineup_capture.OUTPUT, stop_marker=STOP_MARKER,
            on_capture=None, prepare=None, dry_run=False, now=None, sleep=None,
            monotonic=None, schedule_fetch=None, capture=None, _lock_fd=None):
    """Run once, with at-most-once durable callback claims before original cutoffs.

    ``prepare()`` runs once at startup, including no-game days. The capture hook
    receives ``(capture_json_path, tuple(game_ids))``. A ``saved``/``excluded``
    result locks only explicitly saved IDs; explicitly unsaved IDs may retry.
    The hook must itself freeze and validate forecast completion times. An
    interrupted/failed hook has unknown side effects and is not invoked again.
    Dry runs request only the schedule and neither call hooks nor write or wait.
    """
    now, sleep = now or lineup_capture._now, sleep or time.sleep
    monotonic = monotonic or time.monotonic
    schedule_fetch = schedule_fetch or (lambda year: _request("schedule", year))
    capture = capture or lineup_capture.capture_day
    started = _utc(now())
    nba_date = nba_date or started.astimezone(lineup_capture.EASTERN).date()
    output_dir, stop_marker = Path(output_dir).resolve(), Path(stop_marker).resolve()
    stopped = stop_status(stop_marker)
    if stopped:
        return {**stopped, "nba_date": nba_date.isoformat()}
    year = nba_date.year if nba_date.month >= 9 else nba_date.year - 1
    if dry_run:
        document, _, _, _ = schedule_fetch(year)
        return {**plan_day(document, nba_date), "status": "dry_run",
                "prepare_configured": prepare is not None, "callback_configured": on_capture is not None}
    directory = output_dir / nba_date.isoformat() / "daily"
    lock = _lock(directory, inherited=_lock_fd)
    if lock is None:
        return {"status": "already_running", "nba_date": nba_date.isoformat()}
    with lock:
        state_path, plan_path = directory / "state.json", directory / "plan.json"
        hook_ids = {"prepare": _identity(prepare), "on_capture": _identity(on_capture)}
        if state_path.exists():
            state = json.loads(state_path.read_bytes())
            if state["code_sha256"] != _codes() or state["hooks"] != hook_ids:
                raise ValueError("Daily runner code or hooks changed within a pinned day")
            if state["status"] in TERMINAL:
                return state
        else:
            state = {"schema_version": 1, "nba_date": nba_date.isoformat(), "status": "starting",
                     "started_at_utc": started.isoformat(), "code_sha256": _codes(), "hooks": hook_ids,
                     "prepare_status": "pending" if prepare else "not_requested", "games": [],
                     "observations": [], "errors": [], "invalid_observations": []}

        def save():
            state["updated_at_utc"] = _utc(now()).isoformat()
            _atomic(state_path, state)

        def finish(status):
            state["status"] = status
            state["counts"] = dict(Counter(game["status"] for game in state["games"]))
            state["callback_counts"] = dict(Counter(game["callback_status"] for game in state["games"]))
            state["locked_study_rows"] = sum(game["callback_status"] == "locked" for game in state["games"])
            save()
            return state

        if state["prepare_status"] in ("claimed", "failed"):
            return finish("prepare_interrupted" if state["prepare_status"] == "claimed" else "prepare_failed")
        if prepare and state["prepare_status"] == "pending":
            state["prepare_status"] = "claimed"
            save()
            try:
                state["prepare_result"] = prepare()
                state["prepare_status"] = "completed"
            except Exception as exc:
                state["prepare_status"] = "failed"
                state["errors"].append({"stage": "prepare", "error": f"{type(exc).__name__}: {exc}"})
                return finish("prepare_failed")
            save()
        stopped = stop_status(stop_marker)
        if stopped:
            state["stop"] = stopped
            return finish(stopped["status"])
        if plan_path.exists():
            if _digest(plan_path) != state.get("plan_sha256"):
                raise ValueError("Pinned daily plan changed")
            plan = json.loads(plan_path.read_bytes())
            if _digest(directory / "schedule.json") != plan["source"]["sha256"]:
                raise ValueError("Pinned daily schedule bytes changed")
        else:
            document, body, received, parameters = schedule_fetch(year)
            if json.loads(body) != document:
                raise ValueError("Official schedule body differs from decoded schedule")
            plan = plan_day(document, nba_date)
            (directory / "schedule.json").write_bytes(body)
            plan["source"] = {"url": SCHEDULE_URL, "retrieved_at_utc": received,
                              "parameters": parameters, "sha256": sha256(body).hexdigest()}
            _atomic(plan_path, plan)
            state["plan_sha256"] = _digest(plan_path)
            state["games"] = [{**game, "status": "pending" if game["schedule_pregame"] else "not_pregame",
                               "callback_status": ("pending" if game["schedule_pregame"] else "not_applicable")
                               if on_capture else "not_requested",
                               "callback_attempts": 0}
                              for game in plan["games"]]
            save()
        state.update({key: plan[key] for key in ("regular_games", "windows", "excluded_nonregular_ids")})
        if not state["games"]:
            return finish("no_regular_games")
        fixtures = {game["game_id"]: game for game in plan["games"]}
        games = {game["game_id"]: game for game in state["games"]}
        last_deadline = max(_utc(game["cutoff_utc"]) for game in state["games"])
        if last_deadline - _utc(now()) > MAX_WAIT:
            return finish("date_outside_worker_horizon")
        wall_end = monotonic() + max(0, (last_deadline - _utc(now())).total_seconds())
        for game in games.values():
            if game["callback_status"] == "claimed":
                game["callback_status"] = "interrupted"

        def check_stop():
            stopped = stop_status(stop_marker)
            if stopped:
                state["stop"] = stopped
                return stopped["status"]
            if monotonic() > wall_end and _utc(now()) < last_deadline:
                return "wall_clock_limit"
            return None

        def inspect(path, *, required=False):
            try:
                manifest = json.loads(path.read_bytes())
                if (manifest.get("nba_date") != nba_date.isoformat()
                        or manifest.get("collector_sha256") != state["code_sha256"]["lineup_capture.py"]
                        or manifest.get("deadline_minutes_before_tip") != 15):
                    raise ValueError("Capture code, date or deadline contract differs")
                sources = lineup_window._sources(path.parent, manifest)
                listed = {game["game_id"]: game for game in manifest["games"]}
                if len(listed) != len(manifest["games"]):
                    raise ValueError("Duplicate capture game IDs")
                valid_ids = set()
                for key in games.keys() & listed.keys():
                    valid, reason = lineup_window._decision(listed[key], fixtures[key], sources, _utc(now()))
                    game = games[key]
                    game["last_decision"] = reason
                    game["last_capture"] = str(path.relative_to(output_dir / nba_date.isoformat()))
                    if valid:
                        game.update(status="timely", capture_path=game["last_capture"])
                        valid_ids.add(key)
                return valid_ids
            except (OSError, ValueError, KeyError, TypeError) as exc:
                if required:
                    raise ValueError(f"Saved timely capture is invalid: {path}") from exc
                state["invalid_observations"].append({"capture": str(path), "error": str(exc)})
                return set()

        for game in games.values():
            if game["status"] == "timely":
                path = output_dir / nba_date.isoformat() / game["capture_path"]
                if game["game_id"] not in inspect(path, required=True):
                    raise ValueError("Saved timely capture no longer validates")
        for path in sorted((output_dir / nba_date.isoformat()).glob("*/capture.json")):
            inspect(path)

        def expire(keys):
            current = _utc(now())
            for key in keys:
                game = games[key]
                if current >= _utc(game["cutoff_utc"]):
                    if game["status"] == "pending":
                        game["status"] = "missed"
                    if game["callback_status"] in ("pending", "retryable"):
                        game["callback_status"] = "missed"

        def callback_pending(key):
            game = games[key]
            return (game["status"] == "timely" and game["callback_status"] in ("pending", "retryable")
                    and game.get("callback_attempts", 0) < lineup_window.MAX_ATTEMPTS)

        def callbacks(keys):
            if on_capture is None:
                return
            grouped = defaultdict(list)
            for key in keys:
                game = games[key]
                if callback_pending(key) and _utc(now()) < _utc(game["cutoff_utc"]):
                    grouped[game["capture_path"]].append(key)
            for relative, candidates in grouped.items():
                stopped = check_stop()
                if stopped:
                    return stopped
                for key in candidates:
                    games[key]["callback_status"] = "claimed"
                    games[key]["callback_claimed_at_utc"] = _utc(now()).isoformat()
                    games[key]["callback_attempts"] = games[key].get("callback_attempts", 0) + 1
                save()
                timely = tuple(sorted(key for key in candidates if _utc(now()) < _utc(games[key]["cutoff_utc"])))
                for key in set(candidates) - set(timely):
                    games[key]["callback_status"] = "missed"
                if not timely:
                    save()
                    continue
                try:
                    result = on_capture(output_dir / nba_date.isoformat() / relative, timely)
                    contract = isinstance(result, dict) and "saved" in result and "excluded" in result
                    if contract:
                        saved, excluded = result["saved"], result["excluded"]
                        if (not isinstance(saved, list) or not isinstance(excluded, dict)
                                or len(set(saved)) != len(saved) or not set(saved).issubset(timely)
                                or not set(excluded).issubset(timely) or set(saved) & set(excluded)
                                or set(saved) | set(excluded) != set(timely)):
                            raise ValueError("Callback saved/excluded IDs do not match its candidates")
                    completed = _utc(now())
                    for key in timely:
                        before_cutoff = completed < _utc(games[key]["cutoff_utc"])
                        outcome = "completed"
                        if contract:
                            outcome = ("locked" if key in saved else "retryable") if before_cutoff else "returned_after_cutoff"
                            if outcome == "retryable" and games[key]["callback_attempts"] >= lineup_window.MAX_ATTEMPTS:
                                outcome = "unsaved"
                        games[key].update(callback_status=outcome, callback_result=result,
                                          callback_completed_at_utc=completed.isoformat(),
                                          callback_completed_before_cutoff=before_cutoff)
                except Exception as exc:
                    for key in timely:
                        games[key]["callback_status"] = "failed"
                    state["errors"].append({"stage": "callback", "game_ids": list(timely),
                                            "error": f"{type(exc).__name__}: {exc}"})
                save()

        for window in plan["windows"]:
            keys = window["game_ids"]
            expire(keys)
            if all(games[key]["status"] != "pending" and not callback_pending(key) for key in keys):
                continue
            while _utc(now()) < _utc(window["opens_utc"]):
                stopped = check_stop()
                if stopped:
                    return finish(stopped)
                sleep(min(60, (_utc(window["opens_utc"]) - _utc(now())).total_seconds()))
            attempts = 0
            while _utc(now()) < _utc(window["cutoff_utc"]):
                stopped = check_stop() or callbacks(keys)
                if stopped:
                    return finish(stopped)
                if all(games[key]["status"] != "pending" and not callback_pending(key) for key in keys):
                    break
                if attempts >= lineup_window.MAX_ATTEMPTS:
                    break
                attempts += 1
                if any(games[key]["status"] == "pending" for key in keys):
                    try:
                        captured, _ = capture(nba_date, output_dir=output_dir)
                        path = Path(captured) / "capture.json"
                        state["observations"].append(str(path.relative_to(output_dir)))
                        inspect(path)
                    except Exception as exc:
                        state["errors"].append({"stage": "capture", "error": f"{type(exc).__name__}: {exc}"})
                expire(keys)
                stopped = check_stop()
                if not stopped and any(games[key]["callback_status"] == "pending" for key in keys):
                    stopped = callbacks(keys)
                save()
                if stopped:
                    return finish(stopped)
                if all(games[key]["status"] != "pending" and not callback_pending(key) for key in keys):
                    break
                remaining = (_utc(window["cutoff_utc"]) - _utc(now())).total_seconds()
                if remaining > 0 and attempts < lineup_window.MAX_ATTEMPTS:
                    sleep(min(60, remaining))
            expire(keys)
            for key in keys:
                if games[key]["status"] == "pending":
                    games[key]["status"] = "attempt_limit"
            save()
        return finish("day_complete")


def launch_detached(nba_date, *, output_dir=lineup_capture.OUTPUT, stop_marker=STOP_MARKER,
                    callback=None, prepare=None):
    """Launch one finite worker, transferring its acquired OS lock to the child."""
    stopped = stop_status(stop_marker)
    if stopped:
        return stopped
    output_dir = Path(output_dir).resolve()
    directory = output_dir / nba_date.isoformat() / "daily"
    lock = _lock(directory)
    if lock is None:
        return {"status": "already_running", "nba_date": nba_date.isoformat()}
    with lock:
        state_path = directory / "state.json"
        if state_path.exists() and json.loads(state_path.read_bytes())["status"] in TERMINAL:
            return {"status": "already_complete", "nba_date": nba_date.isoformat(), "state": str(state_path)}
        logs = directory / "logs"
        logs.mkdir(exist_ok=True, mode=0o700)
        log = logs / f"{lineup_capture._now().strftime('%Y%m%dT%H%M%S%fZ')}.log"
        command = [sys.executable, "-m", "nba_study.lineup_daily", "--nba-date", nba_date.isoformat(),
                   "--output-dir", str(output_dir), "--stop-marker", str(Path(stop_marker).resolve()),
                   "--lock-fd", str(lock.fileno())]
        for flag, value in (("--callback", callback), ("--prepare", prepare)):
            if value:
                command.extend([flag, value])
        if sys.platform == "darwin":
            command = ["/usr/bin/caffeinate", "-i", *command]
        descriptor = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                     start_new_session=True, close_fds=True, pass_fds=(lock.fileno(),))
        return {"status": "launched", "pid": child.pid, "nba_date": nba_date.isoformat(), "log": str(log)}


def _hook(spec):
    if not spec:
        return None
    module, attribute = spec.split(":", 1)
    function = getattr(importlib.import_module(module), attribute)
    if not callable(function):
        raise ValueError("Hook must resolve to a callable")
    return function


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nba-date", type=date.fromisoformat,
                        default=lineup_capture._now().astimezone(lineup_capture.EASTERN).date())
    parser.add_argument("--output-dir", type=Path, default=lineup_capture.OUTPUT)
    parser.add_argument("--stop-marker", type=Path, default=STOP_MARKER)
    parser.add_argument("--callback", help="module:function called with capture.json path and game IDs")
    parser.add_argument("--prepare", help="module:function called once at startup, including no-game days")
    parser.add_argument("--dry-run", action="store_true", help="Read schedule and report windows without waiting or writing")
    parser.add_argument("--detach", action="store_true", help="Launch a finite child with a private log and per-day lock")
    parser.add_argument("--lock-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.detach and (args.dry_run or args.lock_fd is not None):
        parser.error("--detach cannot be combined with --dry-run or an inherited lock")
    try:
        if args.detach:
            result = launch_detached(args.nba_date, output_dir=args.output_dir, stop_marker=args.stop_marker,
                                     callback=args.callback, prepare=args.prepare)
        elif stop_status(args.stop_marker):
            result = {**stop_status(args.stop_marker), "nba_date": args.nba_date.isoformat()}
        else:
            result = run_day(args.nba_date, output_dir=args.output_dir, stop_marker=args.stop_marker,
                             on_capture=_hook(args.callback) if not args.dry_run else None,
                             prepare=_hook(args.prepare) if not args.dry_run else None,
                             dry_run=args.dry_run, _lock_fd=args.lock_fd)
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        parser.error(str(exc))
    report = {key: result[key] for key in ("status", "nba_date", "regular_games", "counts", "callback_counts", "locked_study_rows",
                                          "windows", "excluded_nonregular_ids", "pid", "log", "error") if key in result}
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
