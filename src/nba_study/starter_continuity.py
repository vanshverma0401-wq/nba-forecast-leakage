"""Build one starter-continuity feature from official prior starting fives."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .injury_reports import extract_report
from .lineup_capture import LINEUPS_URL, _fetch_raw, _lineup_games, _starter_rows, assess_injury, assess_lineup
from .pregame_live import fixture_inventory


STUDY_DIR = Path("artifacts/followups/lineup-study")
HISTORY_DIR = STUDY_DIR / "starter-history"
HISTORY_GAMES = 10


def _five(players):
    players = list(players)
    if (len(players) != 5 or any(type(player) is not int or player <= 0 for player in players)
            or len(set(players)) != 5):
        raise ValueError("Expected five unique NBA player IDs")
    return players


def usual_starters(games):
    """Return five players, ranked on histories in chronological order."""
    if len(games) != HISTORY_GAMES:
        raise ValueError("Starter continuity needs ten completed prior games")
    starts, last = Counter(), {}
    for sequence, roster in enumerate(games):
        for player in _five(roster):
            starts[player] += 1
            last[player] = sequence
    return sorted(starts, key=lambda player: (-starts[player], -last[player], player))[:5]


def continuity(games, confirmed):
    usual = usual_starters(games)
    confirmed = _five(confirmed)
    retained = [player for player in usual if player in confirmed]
    return {"usual_starter_ids": usual, "confirmed_starter_ids": confirmed,
            "retained_starter_ids": retained, "retained_count": len(retained)}


def _raw(directory, receipt):
    name = receipt["filename"]
    if Path(name).name != name:
        raise ValueError("Unexpected source filename in lineup evidence")
    payload = (directory / name).read_bytes()
    if sha256(payload).hexdigest() != receipt["sha256"]:
        raise ValueError(f"Source hash mismatch for {name}")
    return payload


def _capture_inputs(capture_path):
    raw = capture_path.read_bytes()
    manifest = json.loads(raw)
    sources = manifest["sources"]
    schedule = json.loads(_raw(capture_path.parent, sources["schedule"]))
    lineup_games = _lineup_games(sources["lineups"], _raw(capture_path.parent, sources["lineups"]))
    issue, injury_reports = extract_report(_raw(capture_path.parent, sources["injury_report"]))
    if pd.Timestamp(issue) != pd.Timestamp(sources["injury_report"]["issued_utc"]):
        raise ValueError("Printed injury timestamp differs from captured receipt")
    return manifest, sha256(raw).hexdigest(), schedule, lineup_games, injury_reports


def _prior_team_games(inventory, target):
    previous = inventory.loc[inventory.game_date.lt(target["game_date"]) & ~inventory.postponed]
    windows = {}
    for side in ("home", "away"):
        team_id = target[f"{side}_team_id"]
        team = previous.loc[previous.home_team_id.eq(team_id) | previous.away_team_id.eq(team_id)]
        if not team.status.eq(3).all():
            raise ValueError(f"An earlier {side} team fixture is awaiting official confirmation")
        window = team.sort_values(["game_date", "tipoff_utc", "game_id"]).tail(HISTORY_GAMES)
        if len(window) != HISTORY_GAMES:
            raise ValueError(f"Fewer than ten completed earlier {side} team fixtures")
        windows[side] = (team_id, window.to_dict("records"))
    return windows


def _archive_games(directory):
    receipt_path = directory / "receipt.json"
    receipt = json.loads(receipt_path.read_bytes())
    games = _lineup_games(receipt, _raw(directory, receipt)) if receipt.get("http_status") == 200 else {}
    return directory, receipt, games


def _history_snapshot(day, required_ids, history_dir, deadline=None):
    parent = history_dir / day
    parent.mkdir(parents=True, exist_ok=True)

    def usable(receipt, games):
        return ((deadline is None or pd.Timestamp(receipt["retrieved_at_utc"]) < deadline)
                and all(games.get(key, {}).get("gameStatus") == 3 for key in required_ids))

    for receipt_path in sorted(parent.glob("*/receipt.json"), reverse=True):
        directory, receipt, games = _archive_games(receipt_path.parent)
        if usable(receipt, games):
            return directory, receipt, games
    with TemporaryDirectory(dir=parent, prefix=".history-") as stage:
        source = Path(stage) / "snapshot"
        source.mkdir()
        url = LINEUPS_URL.format(date=day.replace("-", ""))
        receipt, raw = _fetch_raw(url, source / "lineups.response")
        games = _lineup_games(receipt, raw)
        (source / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        stamp = datetime.fromisoformat(receipt["retrieved_at_utc"]).strftime("%Y%m%dT%H%M%S%fZ")
        destination = parent / stamp
        source.rename(destination)
    if not games or (deadline is not None and pd.Timestamp(receipt["retrieved_at_utc"]) >= deadline):
        raise ValueError(f"Complete starters for {day} were unavailable before the required cutoff")
    return destination, receipt, games


def _historical_starters(fixture, team_id, games):
    game = games.get(fixture["game_id"])
    if game is None or game.get("gameStatus") != 3:
        raise ValueError(f"Official historical starter archive lacks a final for {fixture['game_id']}")
    for side in ("home", "away"):
        if str(game[f"{side}Team"]["teamId"]) != fixture[f"{side}_team_id"]:
            raise ValueError(f"Historical lineup fixture does not match the schedule: {fixture['game_id']}")
    side = "home" if fixture["home_team_id"] == team_id else "away"
    team = _starter_rows(game[f"{side}Team"], team_id)
    if team["status"] != "confirmed":
        raise ValueError(f"Starting history incomplete for {team_id} in {fixture['game_id']}")
    return [player["personId"] for player in team["players"]]


def build_continuity(capture_path, game_ids, *, history_dir=HISTORY_DIR, historical_demo=False):
    """Return verified continuity rows and explicit per-game source exclusions."""
    path = Path(capture_path)
    capture, capture_sha, document, lineup_games, injury_reports = _capture_inputs(path)
    season_start = int(document["leagueSchedule"]["seasonYear"].split("-")[0])
    inventory = fixture_inventory(document, season_start)
    targets = inventory.set_index("game_id", drop=False)
    captured = {game["game_id"]: game for game in capture["games"]}
    prepared, missing = {}, {}
    days = {}
    for game_id in game_ids:
        try:
            observed = captured[game_id]
            if not observed["both_inputs_eligible"]:
                raise ValueError("Target lineup or injury observations were not eligible")
            target = targets.loc[game_id].to_dict()
            cutoff = pd.Timestamp(observed["cutoff_utc"])
            if (target["status"] != 1 or target["postponed"]
                    or target["tipoff_utc"] - pd.Timedelta(minutes=15) != cutoff
                    or pd.Timestamp(capture["completed_at_utc"]) >= cutoff
                    or not historical_demo and pd.Timestamp.now(tz="UTC") >= cutoff):
                raise ValueError("Capture or feature observation reached the target deadline")
            for role in ("schedule", "lineups", "injury_index", "injury_report"):
                if pd.Timestamp(capture["sources"][role]["retrieved_at_utc"]) > pd.Timestamp(capture["completed_at_utc"]):
                    raise ValueError(f"Receipt for {role} is later than the recorded capture completion")
            lineup = assess_lineup(target, lineup_games.get(game_id), capture["sources"]["lineups"], cutoff)
            injury = assess_injury(target, injury_reports, capture["sources"]["injury_report"], cutoff)
            if lineup["status"] != "confirmed_both" or injury["status"] != "complete":
                raise ValueError("Saved raw sources do not establish both starting fives and injury reports")
            prior = _prior_team_games(inventory, target)
            prepared[game_id] = (target, cutoff, lineup, injury, prior)
            for _, window in prior.values():
                for fixture in window:
                    day = fixture["game_date"]
                    need = days.setdefault(day, {"ids": set(), "deadline": cutoff})
                    need["ids"].add(fixture["game_id"])
                    need["deadline"] = min(need["deadline"], cutoff)
        except (ValueError, KeyError) as error:
            missing[game_id] = str(error)

    snapshots = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        future = {day: pool.submit(_history_snapshot, day, spec["ids"], Path(history_dir),
                                   None if historical_demo else spec["deadline"])
                  for day, spec in days.items()}
        for day, task in future.items():
            try:
                snapshots[day] = task.result()
            except (ValueError, KeyError, OSError) as error:
                snapshots[day] = str(error)

    features = {}
    for game_id, (target, cutoff, lineup, injury, prior) in prepared.items():
        try:
            row = {"game_id": game_id, "nba_date": target["game_date"], "cutoff_utc": cutoff.isoformat(),
                   "capture_sha256": capture_sha, "historical_demo": historical_demo}
            for side, (team_id, window) in prior.items():
                history, evidence = [], []
                for past in window:
                    snapshot = snapshots[past["game_date"]]
                    if isinstance(snapshot, str):
                        raise ValueError(snapshot)
                    directory, receipt, games = snapshot
                    ids = _historical_starters(past, team_id, games)
                    history.append(ids)
                    evidence.append({"game_id": past["game_id"], "nba_date": past["game_date"],
                                     "starter_ids": ids, "source_sha256": receipt["sha256"],
                                     "source_retrieved_at_utc": receipt["retrieved_at_utc"],
                                     "source_path": str(directory / receipt["filename"])})
                confirmed_ids = [item["personId"] for item in lineup[side]["players"]]
                row[side] = {**continuity(history, confirmed_ids), "prior_games": evidence,
                             "out_count": sum(item["status"] == "Out" for item in injury[side]["players"])}
            row["late_out_difference"] = row["away"]["out_count"] - row["home"]["out_count"]
            row["starter_continuity_difference"] = row["home"]["retained_count"] - row["away"]["retained_count"]
            row["feature_observed_at_utc"] = datetime.now(timezone.utc).isoformat()
            if not historical_demo and pd.Timestamp(row["feature_observed_at_utc"]) >= cutoff:
                raise ValueError("Starter histories were processed after the cutoff")
            features[game_id] = row
        except (ValueError, KeyError) as error:
            missing[game_id] = str(error)
    return features, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--game-id", required=True)
    parser.add_argument("--historical-demo", action="store_true")
    args = parser.parse_args()
    features, missing = build_continuity(args.capture, [args.game_id], historical_demo=args.historical_demo)
    print(json.dumps({"features": features, "excluded": missing}, indent=2))
    return int(not features)


if __name__ == "__main__":
    raise SystemExit(main())
