"""Canonical pairing of the NBA's two team records per game."""

from collections import defaultdict
from collections.abc import Mapping
from datetime import date
from numbers import Integral
import re


_REQUIRED_COLUMNS = (
    "GAME_ID", "SEASON_ID", "GAME_DATE", "TEAM_ID",
    "TEAM_ABBREVIATION", "MATCHUP", "WL", "PTS",
)


def _identifier(value, column, context):
    """Keep text IDs intact; integer source IDs become text without padding."""
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, Integral) and not isinstance(value, bool):
        return str(value)
    raise ValueError(f"{context}: {column} must be a nonempty string or integer")


def _text(value, column, context):
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise ValueError(f"{context}: {column} must be a nonempty string")


def _team_record(row, row_number):
    """Validate the fields used in pairing, without changing the raw record."""
    context = f"row {row_number}"
    if not isinstance(row, Mapping):
        raise ValueError(f"{context}: expected a mapping of NBA column names")
    for column in _REQUIRED_COLUMNS:
        if column not in row:
            raise ValueError(f"{context}: missing required column {column}")

    game_id = _identifier(row["GAME_ID"], "GAME_ID", context)
    context = f"game {game_id}, row {row_number}"
    season_id = _identifier(row["SEASON_ID"], "SEASON_ID", context)
    team_id = _identifier(row["TEAM_ID"], "TEAM_ID", context)
    team = _text(row["TEAM_ABBREVIATION"], "TEAM_ABBREVIATION", context)
    matchup = _text(row["MATCHUP"], "MATCHUP", context)
    parsed_matchup = re.fullmatch(r"(\S+) (vs\.|@) (\S+)", matchup)
    if parsed_matchup is None or parsed_matchup.group(1) != team:
        raise ValueError(f"{context}: invalid MATCHUP or TEAM_ABBREVIATION")

    game_date = row["GAME_DATE"]
    try:
        game_date = date.fromisoformat(str(game_date)).isoformat()
    except (TypeError, ValueError) as error:
        raise ValueError(f"{context}: GAME_DATE must be a valid ISO date") from error

    points = row["PTS"]
    if isinstance(points, str) and re.fullmatch(r"[0-9]+", points.strip()):
        points = int(points.strip())
    if (not isinstance(points, Integral) or isinstance(points, bool)
            or points < 0):
        raise ValueError(f"{context}: PTS must be a nonnegative integer")
    outcome = _text(row["WL"], "WL", context)
    if outcome not in ("W", "L"):
        raise ValueError(f"{context}: WL must be W or L")

    return {
        "game_id": game_id,
        "season_id": season_id,
        "game_date": game_date,
        "team_id": team_id,
        "team": team,
        "opponent": parsed_matchup.group(3),
        "is_home": parsed_matchup.group(2) == "vs.",
        "points": int(points),
        "outcome": outcome,
    }


def _pair_game(game_id, teams):
    context = f"game {game_id}"
    if len(teams) != 2:
        raise ValueError(f"{context}: expected exactly two team records, got {len(teams)}")
    first, second = teams
    if first["team_id"] == second["team_id"]:
        raise ValueError(f"{context}: expected two distinct teams")
    for column, source_name in (("season_id", "SEASON_ID"), ("game_date", "GAME_DATE")):
        if first[column] != second[column]:
            raise ValueError(f"{context}: team records disagree on {source_name}")
    if first["is_home"] == second["is_home"]:
        raise ValueError(f"{context}: expected one home and one away MATCHUP")
    home, away = (first, second) if first["is_home"] else (second, first)
    if (home["opponent"] != away["team"]
            or away["opponent"] != home["team"]
            or home["team"] == away["team"]):
        raise ValueError(f"{context}: MATCHUP abbreviations must be reciprocal")
    if home["points"] == away["points"]:
        raise ValueError(f"{context}: tied final scores are invalid")
    home_win = int(home["points"] > away["points"])
    expected_home, expected_away = ("W", "L") if home_win else ("L", "W")
    if home["outcome"] != expected_home or away["outcome"] != expected_away:
        raise ValueError(f"{context}: WL labels disagree with PTS")

    return {
        "game_id": game_id,
        "season_id": home["season_id"],
        "game_date": home["game_date"],
        "home_team_id": home["team_id"],
        "away_team_id": away["team_id"],
        "home_team": home["team"],
        "away_team": away["team"],
        "home_points": home["points"],
        "away_points": away["points"],
        "home_win": home_win,
    }


def pair_team_games(rows):
    """Pair NBA/CSV team records into validated designated-home game records.

    IDs remain strings, including any leading zeros supplied by the source.
    Games sort by ISO date and then game ID, independently of input order.
    Invalid or incomplete pairs raise ValueError with the relevant field/game.
    Designated home does not establish a venue or actual home-court advantage.
    """
    grouped = defaultdict(list)
    for row_number, row in enumerate(rows, start=1):
        team = _team_record(row, row_number)
        grouped[team["game_id"]].append(team)
    games = [_pair_game(game_id, teams) for game_id, teams in grouped.items()]
    return sorted(games, key=lambda game: (game["game_date"], game["game_id"]))
