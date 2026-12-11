"""Capture pre-tip NBA lineup and injury evidence with observed timestamps."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import pandas as pd
import requests

from .injury_reports import EASTERN, NBA_ARCHIVE, fetch_report, require_report_before_cutoff
from .pregame_live import SCHEDULE_URL, _request, _snapshot, fixture_inventory


OUTPUT = Path("artifacts/followups/lineup-captures")
LINEUPS_URL = "https://stats.nba.com/js/data/leaders/00_daily_lineups_{date}.json"
INJURY_INDEX = "https://www.nba.com/players/injury-report"
REPORT_LINK = re.compile(re.escape(NBA_ARCHIVE) + r"/Injury-Report_(\d{4}-\d{2}-\d{2}_\d{2}_\d{2}[AP]M)\.pdf")
POSITIONS = {"PG", "SG", "SF", "PF", "C"}
LEAD_TIME = timedelta(minutes=15)


def _now():
    return datetime.now(timezone.utc)


def _utc(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError("Observation and cutoff timestamps must have a timezone")
    return stamp.tz_convert("UTC")


def _starter_rows(team, expected_team_id):
    if str(team["teamId"]) != str(expected_team_id):
        return {"status": "team_mismatch", "players": []}
    players = [player for player in team["players"] if player.get("position")]
    fields = ("personId", "teamId", "playerName", "position", "rosterStatus", "lineupStatus", "timestamp")
    evidence = [{key: player.get(key) for key in fields} for player in players]
    ids = [player.get("personId") for player in players]
    if (len(players) != 5 or {player.get("position") for player in players} != POSITIONS
            or not all(isinstance(key, int) and not isinstance(key, bool) and key > 0 for key in ids)
            or len(set(ids)) != 5
            or not all(str(player.get("teamId")) == str(expected_team_id) for player in players)):
        return {"status": "missing_or_invalid_five", "players": evidence}
    states = {player.get("lineupStatus") for player in players}
    if states == {"Confirmed"} and all(player.get("rosterStatus") == "Active" for player in players):
        status = "confirmed"
    elif states == {"Expected"}:
        status = "expected"
    else:
        status = "mixed_or_inactive"
    return {"status": status, "players": evidence}


def assess_lineup(fixture, game, receipt, cutoff):
    if not receipt.get("retrieved_at_utc"):
        return {"status": "missing_retrieval_time"}
    if _utc(receipt["retrieved_at_utc"]) >= _utc(cutoff):
        return {"status": "received_at_or_after_cutoff"}
    if game is None:
        return {"status": "source_unavailable" if receipt.get("http_status") != 200 else "game_missing"}
    if game.get("gameStatus") != 1:
        return {"status": "game_not_pregame"}
    try:
        sides = {side: _starter_rows(game[f"{side}Team"], fixture[f"{side}_team_id"])
                 for side in ("home", "away")}
    except (KeyError, TypeError, AttributeError):
        return {"status": "schema_invalid"}
    if all(team["status"] == "confirmed" for team in sides.values()):
        ids = {player["personId"] for team in sides.values() for player in team["players"]}
        status = "confirmed_both" if len(ids) == 10 else "overlapping_player_ids"
    else:
        status = "unconfirmed"
    return {"status": status, **sides}


def assess_injury(fixture, reports, receipt, cutoff):
    if receipt is None:
        return {"status": "source_unavailable"}
    if _utc(receipt["retrieved_at_utc"]) >= _utc(cutoff):
        return {"status": "received_at_or_after_cutoff"}
    try:
        require_report_before_cutoff(_utc(receipt["issued_utc"]), _utc(receipt["last_modified_utc"]), _utc(cutoff))
    except ValueError:
        return {"status": "publication_not_before_cutoff"}
    matchup = f"{fixture['away_code']}@{fixture['home_code']}"
    teams = reports.get((fixture["game_date"], matchup), {})
    sides = {}
    for side in ("home", "away"):
        code = fixture[f"{side}_code"]
        players = teams.get(code)
        if code not in teams:
            sides[side] = {"status": "missing"}
        elif players is None:
            sides[side] = {"status": "not_submitted"}
        else:
            sides[side] = {"status": "submitted", "players": [
                {"player_as_printed": name, "status": status} for name, status in players
            ]}
    status = "complete" if all(team["status"] == "submitted" for team in sides.values()) else "incomplete_submission"
    return {"status": status, **sides}


def published_report_slots(html, observed_at):
    times = {datetime.strptime(match, "%Y-%m-%d_%I_%M%p").replace(tzinfo=EASTERN)
             for match in REPORT_LINK.findall(html)}
    return sorted((slot for slot in times if slot <= observed_at), reverse=True)


def _fetch_raw(url, destination):
    receipt = {"url": url, "started_at_utc": _now().isoformat()}
    try:
        response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=(5, 15))
        body = response.content
        received = _now()
    except requests.RequestException as exc:
        return {**receipt, "retrieved_at_utc": _now().isoformat(), "error": str(exc)}, None
    destination.write_bytes(body)
    receipt.update(retrieved_at_utc=received.isoformat(), http_status=response.status_code,
                   filename=destination.name, resolved_url=response.url, sha256=sha256(body).hexdigest(),
                   headers={key: response.headers[key] for key in ("Date", "Last-Modified", "ETag", "Content-Type")
                            if key in response.headers})
    return receipt, body if response.ok else None


def _capture_schedule(directory, year):
    started = _now().isoformat()
    try:
        response = _request("schedule", year)
        receipt = _snapshot(directory, "schedule", response, SCHEDULE_URL)
        inventory = fixture_inventory(response[0], year)
        return {**receipt, "filename": "schedule.json", "started_at_utc": started}, inventory
    except (requests.RequestException, ValueError, KeyError) as exc:
        return {"url": SCHEDULE_URL, "started_at_utc": started, "error": str(exc)}, None


def _capture_injury(index, body, directory):
    if body is None:
        return None, {}, []
    slots = published_report_slots(body.decode("utf-8", errors="replace"), _utc(index["retrieved_at_utc"]))
    failures = []
    for slot in slots[:3]:
        try:
            receipt, reports = fetch_report(slot, directory)
            return {**receipt, "filename": receipt["url"].rsplit("/", 1)[-1]}, reports, failures
        except (requests.RequestException, ValueError, KeyError) as exc:
            failures.append({"slot": slot.isoformat(), "error": str(exc)})
    return None, {}, failures


def _lineup_games(receipt, body):
    if body is None:
        return {}
    try:
        games = json.loads(body)["games"]
        indexed = {str(game["gameId"]): game for game in games}
        if len(indexed) != len(games):
            raise ValueError("Duplicate game IDs in lineup feed")
        return indexed
    except (ValueError, KeyError, TypeError) as exc:
        receipt["parse_error"] = str(exc)
        return {}


def capture_day(nba_date, *, output_dir=OUTPUT):
    """One observation. Raw responses and timing decisions are published together."""
    year = nba_date.year if nba_date.month >= 9 else nba_date.year - 1
    parent = Path(output_dir) / nba_date.isoformat()
    parent.mkdir(parents=True, exist_ok=True)
    began = _now()
    with TemporaryDirectory(prefix=".capture-", dir=parent) as stage:
        directory = Path(stage) / "observation"
        directory.mkdir()
        with ThreadPoolExecutor(max_workers=3) as pool:
            schedule_task = pool.submit(_capture_schedule, directory, year)
            lineups_task = pool.submit(_fetch_raw, LINEUPS_URL.format(date=nba_date.strftime("%Y%m%d")),
                                       directory / "lineups.response")
            injury_task = pool.submit(_fetch_raw, INJURY_INDEX, directory / "injury_index.html")
            schedule, inventory = schedule_task.result()
            lineups, lineups_body = lineups_task.result()
            injury_index, injury_index_body = injury_task.result()
        injury, reports, report_failures = _capture_injury(injury_index, injury_index_body, directory)
        games = _lineup_games(lineups, lineups_body)
        decisions = []
        if inventory is not None:
            for fixture in inventory.loc[inventory.game_date.eq(nba_date.isoformat())].to_dict("records"):
                tipoff = fixture["tipoff_utc"]
                if pd.isna(tipoff):
                    decisions.append({"game_id": fixture["game_id"], "status": "missing_tipoff",
                                      "both_inputs_eligible": False})
                    continue
                cutoff = tipoff - LEAD_TIME
                pregame = not fixture["postponed"] and fixture["status"] == 1
                schedule_on_time = _utc(schedule["retrieved_at_utc"]) < cutoff
                lineup_check = assess_lineup(fixture, games.get(fixture["game_id"]), lineups, cutoff)
                injury_check = assess_injury(fixture, reports, injury, cutoff)
                decisions.append({
                    "game_id": fixture["game_id"], "matchup": f"{fixture['away_code']}@{fixture['home_code']}",
                    "away_team_id": fixture["away_team_id"], "home_team_id": fixture["home_team_id"],
                    "scheduled_tipoff_utc": tipoff.isoformat(), "cutoff_utc": cutoff.isoformat(),
                    "schedule_pregame": pregame, "schedule_observed_before_cutoff": schedule_on_time,
                    "lineups": lineup_check, "injury_report": injury_check,
                    "both_inputs_eligible": bool(pregame and schedule_on_time
                                                 and lineup_check["status"] == "confirmed_both"
                                                 and injury_check["status"] == "complete"),
                })
        manifest = {
            "schema_version": 1, "collector_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "nba_date": nba_date.isoformat(), "began_at_utc": began.isoformat(), "completed_at_utc": _now().isoformat(),
            "deadline_minutes_before_tip": int(LEAD_TIME.total_seconds() / 60),
            "sources": {"schedule": schedule, "lineups": lineups, "injury_index": injury_index,
                        "injury_report": injury, "injury_report_failures": report_failures},
            "games": decisions,
        }
        name = began.strftime("%Y%m%dT%H%M%S%fZ")
        (directory / "capture.json").write_text(json.dumps(manifest, indent=2) + "\n")
        destination = parent / name
        directory.rename(destination)
    return destination, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nba-date", type=date.fromisoformat, default=_now().astimezone(EASTERN).date())
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output_dir, manifest = capture_day(args.nba_date, output_dir=args.output_dir)
    print(f"Saved {output_dir / 'capture.json'}")
    for game in manifest["games"]:
        if "matchup" in game:
            print(f"{game['matchup']} cutoff {game['cutoff_utc']}, lineup {game['lineups']['status']}, "
                  f"injury {game['injury_report']['status']}, eligible {game['both_inputs_eligible']}")


if __name__ == "__main__":
    main()
