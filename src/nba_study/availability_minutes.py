"""Build a recent-minutes weight for each player listed Out before a forecast."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd
from nba_api.stats.static.teams import get_teams

from .draft import OUTPUT, _read_output
from .injury_reports import EASTERN, require_report_before_cutoff
from .pregame_live import PILOT_DIR, _verified_pilot


FOLLOWUPS = Path("artifacts/followups")
HEADCOUNT_DIR = FOLLOWUPS / "2026-12-08-player-availability"
WEIGHTED_DIR = FOLLOWUPS / "2026-12-08-weighted-availability"
TEAM_IDS = {str(team["id"]): team["abbreviation"] for team in get_teams()}
ALIASES = {("BOS", "christophercenac"): "1643416", ("POR", "hansenyang"): "1642905"}
SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}
WINDOW = 10


def _player_key(name):
    if "," in name:
        last, given = name.rsplit(",", 1)
        name = f"{given} {last}"
    ascii_name = unicodedata.normalize("NFKD", name.casefold()).encode("ascii", "ignore").decode()
    parts = re.findall(r"[a-z0-9]+", ascii_name)
    if parts and parts[-1] in SUFFIXES:
        parts = parts[:-1]
    return "".join(parts)


def select_history_window(games, forecast_date, target_date):
    """Use the most recent team games with an earlier NBA date than the lock."""
    previous = [item for item in games if item[0] < target_date]
    if any(date >= forecast_date for date, _ in previous):
        raise ValueError("Team played on the forecast date; a date-only log cannot establish availability")
    return previous[-WINDOW:]


def recent_out_minutes(names, team_code, games, prior_identities=None):
    by_name = defaultdict(set)
    for appearances in games:
        for player_id, (name, _) in appearances.items():
            by_name[_player_key(name)].add(player_id)

    results, counted = [], set()
    for name in names:
        key = _player_key(name)
        player_id = ALIASES.get((team_code, key))
        if player_id is None:
            ids = by_name.get(key) or (prior_identities or {}).get(key, set())
            if len(ids) > 1:
                raise ValueError(f"Ambiguous reported player {name!r} on {team_code}")
            player_id = next(iter(ids), None)
        if player_id is not None:
            if player_id in counted:
                raise ValueError(f"Duplicate reported identity {player_id} on {team_code}")
            counted.add(player_id)
        values = [game.get(player_id, ("", 0.0))[1] for game in games]
        if not games:
            status = "no_team_history"
        elif any(player_id in game for game in games):
            status = "linked_in_window"
        elif player_id is not None:
            status = "identified_no_appearance_in_window"
        else:
            status = "no_linked_appearance"
        results.append({"player_as_printed": name, "player_id": player_id, "match_status": status,
                        "minutes_by_game": values,
                        "recent_minutes": sum(values) / len(values) if values else 0.0})
    return results


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _read_player_logs(path, season):
    payload = path.read_bytes()
    manifest = json.loads(path.with_suffix(".manifest.json").read_text())
    if sha256(payload).hexdigest() != manifest["sha256"]:
        raise ValueError(f"Official player-log checksum differs from its manifest: {season}")
    source = json.loads(payload)
    params = source["parameters"]
    if params["Season"] != season or params["SeasonType"] != "Regular Season" or params["PlayerOrTeam"] != "P":
        raise ValueError(f"Wrong season or feed in player logs: {season}")
    result = next(item for item in source["resultSets"] if item["name"] == "LeagueGameLog")
    rows = pd.DataFrame(result["rowSet"], columns=result["headers"]).rename(columns={
        "GAME_ID": "game_id", "GAME_DATE": "game_date", "TEAM_ID": "team_id",
        "PLAYER_ID": "player_id", "PLAYER_NAME": "player_name", "MIN": "minutes", "PTS": "points",
    })
    rows = rows[["game_id", "game_date", "team_id", "player_id", "player_name", "minutes", "points"]].copy()
    rows[["team_id", "player_id"]] = rows[["team_id", "player_id"]].astype(str)
    if rows.duplicated(["game_id", "player_id"]).any():
        raise ValueError(f"Duplicate player/game in official data: {season}")
    return rows, manifest


def _verify_team_games(rows, fixtures):
    """A missing player log must never stand in for zero minutes played."""
    expected = pd.concat([
        fixtures[["game_id", "game_date", f"{side}_team_id", f"{side}_points"]].rename(
            columns={f"{side}_team_id": "team_id", f"{side}_points": "team_points"})
        for side in ("home", "away")
    ])
    group_keys = ["game_id", "game_date", "team_id"]
    relevant = rows.loc[rows.game_id.isin(fixtures.game_id)].copy()
    numeric = relevant[["minutes", "points"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (numeric < 0).any():
        raise ValueError("Invalid minutes or points in an eligible official player log")
    totals = (relevant.groupby(group_keys, as_index=False)[["minutes", "points"]].sum()
              .merge(expected, on=group_keys, how="outer", indicator=True, validate="one_to_one"))
    if not totals._merge.eq("both").all() or not totals.points.eq(totals.team_points).all():
        raise ValueError("Official player logs do not cover both teams and match the frozen scores")
    overtime = ((totals.minutes - 240) / 25).round()
    if ((totals.minutes - 240 - 25 * overtime).abs() > 5).any() or (overtime < 0).any():
        raise ValueError("Incomplete player minutes for a frozen team-game")
    if (totals.assign(overtime=overtime).groupby("game_id").overtime.nunique() != 1).any():
        raise ValueError("Player minutes imply different overtime counts for the two teams")
    return relevant


def _write_csv(path, records):
    pd.DataFrame(records).to_csv(path, index=False)
    return _digest(path)


def build_weights(output_dir, *, headcount_dir=HEADCOUNT_DIR, pilot_dir=PILOT_DIR, input_dir=OUTPUT):
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata, locked, _ = _verified_pilot(pilot_dir, input_dir)
    parent_fit = json.loads((headcount_dir / "fit.json").read_text())
    parent_enrollment = headcount_dir / "enrollment.csv"
    if _digest(parent_enrollment) != parent_fit["enrollment_sha256"]:
        raise ValueError("Original availability enrollment digest changed")
    enrollment = _read_output(parent_enrollment).query("eligibility == 'eligible'").copy()
    expected_counts = {"train": 497, "replay": 225, "pilot": 4}
    if enrollment.cohort.value_counts().to_dict() != expected_counts:
        raise ValueError("Expected the original 497 training, 225 replay and four pilot games")
    report_path = headcount_dir / "reported_players.csv"
    out_rows = _read_output(report_path).query("status == 'Out'").merge(
        enrollment[["game_id", "cohort", "report_sha256"]], on=["game_id", "cohort", "report_sha256"],
        how="left", indicator=True, validate="many_to_one")
    if not out_rows.loc[out_rows.game_id.isin(enrollment.game_id), "_merge"].eq("both").all():
        raise ValueError("An Out record for an eligible game disagrees with the report digest")
    reported = out_rows.loc[out_rows._merge.eq("both")].groupby(["game_id", "team"]).player_as_printed.agg(list).to_dict()

    prior = _read_output(input_dir / "games.csv.gz").query("season_id == '22025'")
    current = _read_output(pilot_dir / "available_current_history.csv")
    old_rows, identity_source = _read_player_logs(
        Path("data/raw/nba_players/2024-25/response.json"), "2024-25")
    train_rows, train_source = _read_player_logs(
        Path("data/raw/nba_players/2025-26/response.json"), "2025-26")
    current_rows, current_source = _read_player_logs(
        output_dir / "sources/raw/nba_players/2026-27/response.json", "2026-27")
    usable = pd.concat([_verify_team_games(train_rows, prior), _verify_team_games(current_rows, current)])
    appearances = defaultdict(dict)
    identities = defaultdict(dict)
    for row in usable.itertuples(index=False):
        appearances[row.game_id, row.team_id][row.player_id] = (row.player_name, row.minutes)
    for key in pd.concat([old_rows, usable]).sort_values("game_date").itertuples(index=False):
        identities[_player_key(key.player_name)].setdefault(key.player_id, key.game_date)

    history = defaultdict(list)
    for game in pd.concat([prior, current]).sort_values("game_date").itertuples(index=False):
        for team in (game.home_team_id, game.away_team_id):
            history[game.season_id, team].append((game.game_date, game.game_id))
    fixture_columns = ["game_id", "game_date", "season_id", "home_team_id", "away_team_id"]
    targets = pd.concat([prior[fixture_columns], current[fixture_columns], locked[fixture_columns]])
    enrolled = enrollment.merge(targets, on=["game_id", "game_date"], validate="one_to_one")
    if len(enrolled) != len(enrollment):
        raise ValueError("Cannot match every enrolled game to the frozen fixtures")

    weights, player_audit = [], []
    for game in enrolled.itertuples(index=False):
        forecast = pd.Timestamp(game.cutoff_utc)
        forecast_date = forecast.tz_convert(EASTERN).date().isoformat()
        require_report_before_cutoff(pd.Timestamp(game.report_issued_utc),
                                     pd.Timestamp(game.report_last_modified_utc), forecast)
        if forecast >= pd.Timestamp(game.tipoff_utc):
            raise ValueError("Availability forecast occurred at or after tipoff")
        record = {"game_id": game.game_id, "game_date": game.game_date, "cohort": game.cohort}
        team_codes = [TEAM_IDS[game.away_team_id], TEAM_IDS[game.home_team_id]]
        if "@".join(team_codes) != game.matchup:
            raise ValueError(f"Frozen matchup and injury report disagree: {game.game_id}")
        for side in ("home", "away"):
            team = getattr(game, f"{side}_team_id")
            code = TEAM_IDS[team]
            names = reported.get((game.game_id, code), [])
            if len(names) != getattr(game, f"{side}_out"):
                raise ValueError(f"Reported Out rows disagree with the prior count: {game.game_id} {code}")
            window = select_history_window(history[game.season_id, team], forecast_date, game.game_date)
            game_ids = [game_id for _, game_id in window]
            past_ids = {
                key: {player_id for player_id, date in identities[key].items() if date < forecast_date}
                for key in (_player_key(name) for name in names)
            }
            per_player = recent_out_minutes(names, code, [appearances[game_id, team] for game_id in game_ids], past_ids)
            for row in per_player:
                player_audit.append({**row, "game_id": game.game_id, "cohort": game.cohort, "team": code,
                                     "history_game_ids": json.dumps(game_ids),
                                     "minutes_by_game": json.dumps(row["minutes_by_game"])})
            record[f"{side}_history_games"] = len(game_ids)
            record[f"{side}_history_game_ids"] = json.dumps(game_ids)
            record[f"{side}_out_minutes"] = sum(row["recent_minutes"] for row in per_player)
        weights.append(record)
    weight_hash = _write_csv(output_dir / "minute_weights.csv", weights)
    audit_hash = _write_csv(output_dir / "player_minute_audit.csv", player_audit)
    audit = {"current_history_sha256": metadata["output_sha256"]["available_current_history.csv"],
             "original_enrollment_sha256": parent_fit["enrollment_sha256"],
             "reported_players_sha256": _digest(report_path), "minute_weights_sha256": weight_hash,
             "player_minute_audit_sha256": audit_hash, "eligible_counts": expected_counts,
             "excluded_current_player_log_ids": sorted(set(current_rows.game_id) - set(current.game_id)),
             "official_player_logs": {"identity_2024_25": identity_source,
                                      "2025_26": train_source, "2026_27": current_source}}
    (output_dir / "minute_source_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Built weights for {expected_counts}; source and cutoff checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=WEIGHTED_DIR)
    args = parser.parse_args()
    build_weights(args.output_dir)


if __name__ == "__main__":
    main()
