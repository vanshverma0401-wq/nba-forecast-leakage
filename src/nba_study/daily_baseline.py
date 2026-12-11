"""Lock the regular-season slate before lineup collection and score earlier locks."""

import argparse
from datetime import date, datetime, timezone
import json
from pathlib import Path

from .draft import OUTPUT, _digest, _read_output
from .lineup_capture import EASTERN
from .lineup_daily import _atomic, _lock, plan_day
from .lineup_window import _utc
from .pregame_live import (PILOT_DIR, _request, fixture_inventory, forecast_pilot,
                           replay_pilot_asof, resolve_pilot)


ROOT = Path("artifacts/followups/daily-baselines")


def _now():
    return datetime.now(timezone.utc)


def _read(path):
    return json.loads(path.read_bytes())


def _verified_batch(directory, pilot, inputs):
    metadata = _read(directory / "pilot.json")
    if (metadata.get("role") != "early_regular_season_baseline"
            or metadata["nba_date"] != directory.parent.name
            or metadata["original_model_manifest_sha256"] != _digest(pilot / "pilot.json")
            or metadata["model_sha256"] != _digest(pilot / "logistic.joblib")
            or metadata["new_model_fits"] != 0):
        raise ValueError("Early forecast disagrees with the frozen model or date")
    replay_pilot_asof(directory, input_dir=inputs, code_dir=directory / "source")
    ledger = _read_output(directory / "forecasts.csv")
    schedule = _read(directory / "schedule_initial.json")
    games = plan_day(schedule, date.fromisoformat(metadata["nba_date"]))["games"]
    pinned = {game["game_id"]: game for game in games}
    for row in ledger.itertuples():
        game = pinned[row.game_id]
        if (not game["schedule_pregame"] or row.home_team_id != game["home_team_id"]
                or row.away_team_id != game["away_team_id"]
                or _utc(row.cutoff_utc) != _utc(game["cutoff_utc"])
                or _utc(row.forecast_utc) >= _utc(game["cutoff_utc"])):
            raise ValueError("Early lock differs from its scheduled fixture or deadline")
    return ledger


def _candidates(plan, inventory, locked, now):
    earlier = inventory.loc[(inventory.game_date < plan["nba_date"])
                            & ~inventory.postponed & inventory.status.ne(3)]
    waiting = set(earlier.home_team_id) | set(earlier.away_team_id)
    selected, blocked = [], {}
    for game in plan["games"]:
        key = game["game_id"]
        if key in locked:
            continue
        if not game["schedule_pregame"] or now >= _utc(game["cutoff_utc"]):
            blocked[key] = "fixture_unavailable_or_cutoff_passed"
        elif game["home_team_id"] in waiting or game["away_team_id"] in waiting:
            blocked[key] = "earlier_team_game_pending"
        else:
            selected.append(key)
    return selected, blocked


def issue_day(day, *, root=ROOT, pilot=PILOT_DIR, inputs=OUTPUT):
    """Append only previously unissued games, even after a restart or changed slate."""
    year = day.year if day.month >= 9 else day.year - 1
    directory = root / day.isoformat()
    lock = _lock(root)
    if lock is None:
        raise RuntimeError("A daily forecast batch is already in progress")
    with lock:
        schedule = _request("schedule", year)
        plan = plan_day(schedule[0], day)
        inventory = fixture_inventory(schedule[0], year)
        wanted = {row["game_id"] for row in plan["games"]}
        locked = {}

        def include(batch):
            ledger = _verified_batch(batch, pilot, inputs)
            for row in ledger.itertuples():
                if row.game_id in locked:
                    raise ValueError(f"Multiple early locks for {row.game_id}")
                locked[row.game_id] = {"matchup": f"{row.away_code}@{row.home_code}",
                                       "home_probability": row.probability, "forecast_utc": row.forecast_utc,
                                       "cutoff_utc": row.cutoff_utc, "batch": str(batch.relative_to(root)),
                                       "manifest_sha256": _digest(batch / "pilot.json")}

        for manifest in sorted(root.glob("*/batch-*/pilot.json")):
            if manifest.parent.parent == directory or wanted.intersection(
                    _read_output(manifest.parent / "forecasts.csv").game_id):
                include(manifest.parent)
        selected, blocked = _candidates(plan, inventory, locked, _now())
        if selected:
            batch = directory / _now().strftime("batch-%Y%m%dT%H%M%S%fZ")
            forecast_pilot(inputs, batch, year, nba_date=day.isoformat(), frozen_pilot=pilot,
                           game_ids=selected)
            include(batch)
        report = {"nba_date": plan["nba_date"], "checked_at_utc": _now().isoformat(),
                  "scheduled": len(wanted), "verified_locks": len(wanted.intersection(locked)),
                  "forecasts": {key: locked[key] for key in sorted(wanted.intersection(locked))},
                  "blocked": blocked, "excluded_nonregular_ids": plan["excluded_nonregular_ids"]}
        _atomic(directory / "coverage.json", report)
        return report


def settle_earlier(day, *, root=ROOT, pilot=PILOT_DIR, inputs=OUTPUT):
    """Use the original pilot's official schedule and team-log reconciliation."""
    for manifest in sorted(root.glob("*/batch-*/pilot.json")):
        batch = manifest.parent
        if batch.parent.name >= day.isoformat():
            continue
        receipts = sorted(batch.glob("reconciliations/*/reconciliation.json"))
        if receipts:
            last = _read(receipts[-1])
            if (last["artifact_verification"]["pilot_manifest_sha256"] == _digest(manifest)
                    and last["postfinal_replay"]["status"] != "not_ready"
                    and set(last["counts"]) <= {"scored", "fixture_changed", "not_listed"}):
                continue
        _verified_batch(batch, pilot, inputs)
        resolve_pilot(batch, input_dir=inputs, code_dir=batch / "source")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nba-date", type=date.fromisoformat, default=_now().astimezone(EASTERN).date())
    args = parser.parse_args()
    report = issue_day(args.nba_date)
    print(json.dumps(report, indent=2))
    settle_earlier(_now().astimezone(EASTERN).date())


if __name__ == "__main__":
    main()
