"""Supervise live NBA collection in the Mac Studio user's login session."""

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import plistlib
import socket
import sys
import time
import traceback

from . import daily_baseline, lineup_daily, lineup_study
from .cup_closeout import settle_cup
from .lineup_capture import EASTERN, OUTPUT
from .lineup_daily import _atomic, _lock, stop_status, STOP_MARKER


LABEL = "local.nba-forecast-study.collector"
SERVICE = Path("artifacts/studio")
CALLBACK = "nba_study.lineup_study:record_capture"


def launch_agent(root):
    """Run from the Studio's local disk, independent of any app or remote session."""
    return {
        "Label": LABEL,
        "WorkingDirectory": str(root),
        "ProgramArguments": [str(root / ".venv/bin/python"), "-B", "-u", "-m", "nba_study.studio_collector"],
        "EnvironmentVariables": {"PYTHONPATH": "src:.tools/nba-lineup-pdf", "OPENBLAS_NUM_THREADS": "1",
                                 "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"},
        "RunAtLoad": True, "KeepAlive": {"SuccessfulExit": False}, "ThrottleInterval": 60,
        "StandardOutPath": str(root / SERVICE / "service.log"),
        "StandardErrorPath": str(root / SERVICE / "errors.log"),
    }


def install_plist():
    root = Path.cwd().resolve()
    if root != (Path.home() / "Developer/nba-forecast-study").resolve():
        raise ValueError("Run from the installed Studio project directory")
    path = Path.home() / "Library/LaunchAgents" / (LABEL + ".plist")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = plistlib.dumps(launch_agent(root))
    if path.exists() and path.read_bytes() != payload:
        raise FileExistsError(f"An existing launch agent differs: {path}")
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(payload)
    print(path)


def supervise_worker(day):
    # The worker owns the daily file lock. A dead or interrupted worker can
    # resume its pinned plan, including exactly-once claims for each fixture.
    result = lineup_daily.launch_detached(day, callback=CALLBACK)
    state_path = OUTPUT / day.isoformat() / "daily/state.json"
    if state_path.exists():
        state = json.loads(state_path.read_bytes())
        result.update(day_status=state["status"], scheduled=len(state["games"]),
                      inputs=sum(g["status"] == "timely" for g in state["games"]),
                      locks=sum(g["callback_status"] == "locked" for g in state["games"]),
                      errors=state["errors"][-3:], invalid=len(state["invalid_observations"]))
    return result


def settle(day):
    daily_baseline.settle_earlier(day)
    return {"through": (day - timedelta(days=1)).isoformat()}


def run_service():
    started = datetime.now(timezone.utc).isoformat()
    state = {"host": socket.gethostname(), "started_utc": started, "pid": os.getpid(),
             "tasks": {}, "failures": {}}
    next_run = {}
    while True:
        now = datetime.now(timezone.utc)
        eastern = now.astimezone(EASTERN)
        day = eastern.date()
        if state.get("nba_date") != day.isoformat():
            state.update(nba_date=day.isoformat(), tasks={}, failures={})
            next_run.clear()
        stopped = stop_status(STOP_MARKER)
        if stopped:
            _atomic(SERVICE / "status.json", {**state, **stopped, "checked_utc": now.isoformat()})
            if stopped["status"] != "comparison_complete":
                raise ValueError(stopped)
            return

        # A long-running late-lineup worker is independent of every other task.
        # Throttle retries for public feeds while quickly recovering a dead worker.
        tasks = [
            ("lineups", lambda: supervise_worker(day), 60),
            ("baseline", lambda: daily_baseline.issue_day(day), 3 * 3600),
            ("paired_study", lineup_study.advance_study, 3600),
            ("early_finals", lambda: settle(day), 3600),
            ("cup", settle_cup, 1800),
        ]
        for name, task, interval in tasks:
            if time.monotonic() < next_run.get(name, 0):
                continue
            if datetime.now(EASTERN).date() != day:
                break
            try:
                result = task()
                if name == "baseline":
                    if result["blocked"]:
                        interval = 900
                    result = {k: v for k, v in result.items() if k != "forecasts"}
                state["tasks"][name] = {"checked_utc": datetime.now(timezone.utc).isoformat(),
                                        "result": result}
                state["failures"].pop(name, None)
            except Exception as error:
                traceback.print_exc()
                state["failures"][name] = f"{type(error).__name__}: {error}"
                interval = min(interval, 300)
            next_run[name] = time.monotonic() + interval
            state["checked_utc"] = datetime.now(timezone.utc).isoformat()
            _atomic(SERVICE / "status.json", state)
        time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-plist", action="store_true")
    args = parser.parse_args()
    if socket.gethostname().lower() != "mac-studio.local" or sys.platform != "darwin":
        parser.error("This collector belongs on Mac-Studio.local")
    os.umask(0o077)
    SERVICE.mkdir(parents=True, exist_ok=True)
    if args.install_plist:
        install_plist()
        return
    lock = _lock(SERVICE)
    if lock is None:
        raise RuntimeError("Studio supervisor is already running")
    with lock:
        run_service()


if __name__ == "__main__":
    main()
