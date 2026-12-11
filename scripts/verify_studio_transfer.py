"""Verify the private December 11 migration before enabling a new writer."""

import argparse
from datetime import date, datetime, timezone
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory

from nba_study.daily_baseline import ROOT, _verified_batch
from nba_study.draft import OUTPUT, _digest, _verify_freeze
from nba_study.lineup_capture import OUTPUT as CAPTURES, capture_day
from nba_study.lineup_daily import _atomic, plan_day
from nba_study.lineup_reconciliation import verify_baseline
from nba_study.lineup_study import _settled
from nba_study.pregame_live import PILOT_DIR, _request, fixture_inventory, replay_pilot_asof, verified_outcomes
from nba_study.starter_continuity import HISTORY_DIR, _historical_starters, _history_snapshot, _prior_team_games


def read(path):
    return json.loads(path.read_bytes())


def check_saved():
    _verify_freeze(OUTPUT)
    pilot = replay_pilot_asof(PILOT_DIR)
    if pilot["games"] != 4 or pilot["new_model_fits"] or pilot["max_probability_error"] > 1e-12:
        raise ValueError("Original pilot replay failed")
    day = CAPTURES / "2026-12-10"
    closeout = read(day / "daily/slate-closeout.json")
    checked = set()
    for game in closeout["games"]:
        folder = day / ("study-" + game["game_id"])
        study = folder / "study_forecast.json"
        _, _, proof = verify_baseline(folder / "baseline_forecast.json")
        if (_digest(day / game["receipt"]) != game["receipt_sha256"] or _digest(study) != game["study_sha256"]
                or proof["baseline_sha256"] != game["baseline_sha256"]
                or _settled(folder, read(study))["home_win"] != game["home_win"]):
            raise ValueError("A settled lineup forecast failed verification")
        checked.add(game["game_id"])
    if len(checked) != 4:
        raise ValueError("Expected four settled lineup forecasts")
    batch, = (ROOT / "2026-12-12").glob("batch-*")
    ledger = _verified_batch(batch, PILOT_DIR, OUTPUT)
    if len(ledger) != 8 or _digest(batch / "pilot.json") != "9d3083086f7c03f725ca07f87a9e3c3c4400d5dd79ca2045cdebac3c8e37f9f6":
        raise ValueError("The eight Air forecasts do not match their original manifest")
    cup = Path("artifacts/followups/cup-final-2026-12-11")
    if _digest(cup / "forecast.json") != "8d29e06c9b3c97c7c1397ec4828760fb3b73cf0ce75a2bc483769b5cac33983f":
        raise ValueError("Cup lock changed")
    for role, receipt in read(cup / "forecast.json")["sources"].items():
        if _digest(cup / (role + ".json")) != receipt["sha256"]:
            raise ValueError(f"Cup {role} input changed")
    return {"original_pilot": pilot["games"], "model_sha256": pilot["model_sha256"],
            "settled_lineup_games": len(checked), "cup": 1, "early_ids": sorted(ledger.game_id)}


def check_feeds(ids):
    # Probe a completed day in a temporary folder. It never contributes a forecast.
    with TemporaryDirectory() as scratch:
        folder, observation = capture_day(date(2026, 12, 10), output_dir=Path(scratch))
        sources = observation["sources"]
        if (sources["lineups"].get("http_status") != 200 or sources["lineups"].get("parse_error")
                or not sources["injury_report"] or not (folder / "schedule.json").is_file()):
            raise ValueError("Official schedule, lineup or injury PDF probe failed")
        schedule = read(folder / "schedule.json")
    inventory = fixture_inventory(schedule, 2026)
    plan = plan_day(schedule, date(2026, 12, 12))
    if sorted(g["game_id"] for g in plan["games"]) != ids:
        raise ValueError("Next official slate changed")
    finals = inventory.loc[(inventory.game_date < "2026-12-12") & inventory.status.eq(3) & ~inventory.postponed]
    outcomes = verified_outcomes(finals, _request("logs", 2026)[0], require_all=True)
    history = {}
    for game in inventory.loc[inventory.game_id.isin(ids)].to_dict("records"):
        for team, prior in _prior_team_games(inventory, game).values():
            for fixture in prior:
                history.setdefault(fixture["game_date"], []).append((team, fixture))
    for day, records in history.items():
        _, _, starters = _history_snapshot(day, {g["game_id"] for _, g in records}, HISTORY_DIR)
        for team, fixture in records:
            _historical_starters(fixture, team, starters)
    return {"official_finals": len(outcomes), "injury_pdf_utc": sources["injury_report"]["issued_utc"],
            "lineup_http": sources["lineups"]["http_status"], "starter_histories": sum(map(len, history.values())),
            "first_window_utc": plan["windows"][0]["opens_utc"], "last_cutoff_utc": plan["windows"][-1]["cutoff_utc"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    options = parser.parse_args()
    report = {"host": socket.gethostname(), **check_saved()}
    if options.live:
        report["feeds"] = check_feeds(report["early_ids"])
    report["verified_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic(Path("artifacts/studio/preflight.json"), report)
    print(json.dumps(report, indent=2))
