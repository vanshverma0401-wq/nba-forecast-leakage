"""Pregame NBA features and explicitly contaminated season-aggregate recipes."""

from collections import defaultdict
from numbers import Integral

import pandas as pd


SCHEDULE_FEATURES = [
    "home_rest", "away_rest", "home_b2b", "away_b2b",
    "home_four_in_six", "away_four_in_six",
]
STRICT_FEATURES = [
    "elo_diff", "recent_win_rate_diff", "season_win_rate_diff", "season_margin_diff",
    *SCHEDULE_FEATURES, "home_history_missing", "away_history_missing", "neutral_site",
]
RECIPE_COLUMNS = {
    "strict": ("season_win_rate_diff", "season_margin_diff"),
    "current": ("leaky_current_win_rate_diff", "leaky_current_margin_diff"),
    "future": ("leaky_future_win_rate_diff", "leaky_future_margin_diff"),
    "full": ("leaky_full_win_rate_diff", "leaky_full_margin_diff"),
}
_REQUIRED = [
    "game_id", "season_id", "game_date", "home_team_id", "away_team_id",
    "home_points", "away_points", "home_win",
]


def _season_start(season_id):
    text = str(season_id)
    if len(text) == 5 and text.startswith("2") and text.isdigit():
        return int(text[1:])
    if len(text) == 7 and text[:4].isdigit() and text[4] == "-":
        return int(text[:4])
    raise ValueError(f"invalid season_id {season_id!r}; expected 22018 or 2018-19")


def _side_values(history, total, won, margin, game_date, form_window):
    """Compute one team's recipes; only named leaky values use season totals."""
    wins, dates = history["wins"], history["dates"]
    count, prior_wins, prior_margin = len(wins), sum(wins), history["margin"]
    total_count, total_wins, total_margin = total
    recent = wins[-form_window:]
    return {
        "recent_win_rate": sum(recent) / len(recent) if recent else 0.5,
        "season_win_rate": (prior_wins + 1) / (count + 2),
        "season_margin": prior_margin / (count + 2),
        "leaky_current_win_rate": (prior_wins + won + 1) / (count + 3),
        "leaky_current_margin": (prior_margin + margin) / (count + 3),
        "leaky_future_win_rate": (total_wins - won + 1) / (total_count + 1),
        "leaky_future_margin": (total_margin - margin) / (total_count + 1),
        "leaky_full_win_rate": (total_wins + 1) / (total_count + 2),
        "leaky_full_margin": total_margin / (total_count + 2),
        "rest": min((game_date - dates[-1]).days - 1, 7) if dates else float("nan"),
        "b2b": int(bool(dates) and (game_date - dates[-1]).days == 1),
        "four_in_six": int(1 + sum((game_date - day).days <= 5 for day in dates) >= 4),
        "history_missing": int(not dates),
    }


def build_features(games: pd.DataFrame, *, form_window: int = 10) -> pd.DataFrame:
    """Build chronological features without fitting a model or reading test scores.

    All strict histories use strictly earlier dates. Season aggregates have a
    two-game prior (one win, zero total margin). ``current`` includes the target;
    ``future`` is all other games in that season; ``full`` is the entire season.
    These three recipes are intentionally unavailable at prediction time.

    Original columns and values are retained, except supplied neutral flags are
    made numeric. Missing neutral metadata provisionally means designated-home
    advantage; ``neutral_site_known`` makes that assumption visible. To replay
    development data, pass only its retained prefix of canonical games.
    """
    if not isinstance(form_window, Integral) or isinstance(form_window, bool) or form_window < 1:
        raise ValueError("form_window must be a positive integer")
    missing = set(_REQUIRED) - set(games.columns)
    if missing:
        raise ValueError(f"missing canonical columns: {', '.join(sorted(missing))}")
    if games[_REQUIRED].isna().any().any():
        raise ValueError("canonical game columns cannot contain missing values")
    if games["game_id"].astype(str).duplicated().any():
        raise ValueError("game_id must be unique")
    try:
        dates = [pd.Timestamp(value).normalize().tz_localize(None) for value in games["game_date"]]
    except (TypeError, ValueError) as error:
        raise ValueError("game_date must contain valid dates") from error
    if any(pd.isna(day) for day in dates):
        raise ValueError("game_date must contain valid dates")
    order = sorted(range(len(games)), key=lambda index: (dates[index], str(games.iloc[index]["game_id"])))
    output = games.iloc[order].copy().reset_index(drop=True)
    ordered_dates = [dates[index] for index in order]
    records = output.to_dict("records")

    totals = defaultdict(lambda: [0, 0, 0.0])
    appearances = set()
    neutral_flags, neutral_known = [], []
    for row, game_date in zip(records, ordered_dates):
        season = str(row["season_id"])
        _season_start(season)
        home, away = str(row["home_team_id"]), str(row["away_team_id"])
        if home == away:
            raise ValueError(f"game {row['game_id']}: teams must be distinct")
        try:
            home_points, away_points = float(row["home_points"]), float(row["away_points"])
            home_win = float(row["home_win"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"game {row['game_id']}: invalid scores or home_win") from error
        if (not home_points.is_integer() or not away_points.is_integer()
                or min(home_points, away_points) < 0 or home_points == away_points
                or home_win not in (0, 1) or home_win != int(home_points > away_points)):
            raise ValueError(f"game {row['game_id']}: scores and home_win must agree")
        margin = home_points - away_points
        for team, won, team_margin in ((home, home_win, margin), (away, 1 - home_win, -margin)):
            appearance = (team, game_date)
            if appearance in appearances:
                raise ValueError(f"team {team}: multiple games on the same date {game_date.date()}")
            appearances.add(appearance)
            total = totals[season, team]
            total[0] += 1
            total[1] += won
            total[2] += team_margin
        flag = row.get("neutral_site")
        known = flag is not None and not pd.isna(flag)
        if known and flag not in (0, 1, False, True):
            raise ValueError("neutral_site must contain boolean or numeric 0/1 flags")
        neutral_flags.append(int(bool(flag)) if known else 0)
        neutral_known.append(int(known))

    histories = defaultdict(lambda: {"wins": [], "margin": 0.0, "dates": []})
    ratings = defaultdict(lambda: 1500.0)
    previous_season = None
    computed = []
    for index, (row, game_date) in enumerate(zip(records, ordered_dates)):
        season = str(row["season_id"])
        year = _season_start(season)
        if previous_season is not None and year != previous_season:
            if year < previous_season:
                raise ValueError("season_id ordering disagrees with game_date ordering")
            # Regress once per elapsed offseason, including omitted seasons.
            carryover = 0.75 ** (year - previous_season)
            for team in ratings:
                ratings[team] = 1500 + carryover * (ratings[team] - 1500)
        previous_season = year
        home, away = str(row["home_team_id"]), str(row["away_team_id"])
        won = int(row["home_win"])
        margin = float(row["home_points"]) - float(row["away_points"])
        sides = {}
        for side, team, outcome, team_margin in (
            ("home", home, won, margin), ("away", away, 1 - won, -margin),
        ):
            sides[side] = _side_values(histories[season, team], totals[season, team],
                                       outcome, team_margin, game_date, form_window)
        values = {}
        for key in ("recent_win_rate", "season_win_rate", "season_margin",
                    "leaky_current_win_rate", "leaky_current_margin",
                    "leaky_future_win_rate", "leaky_future_margin",
                    "leaky_full_win_rate", "leaky_full_margin"):
            values[f"{key}_diff"] = sides["home"][key] - sides["away"][key]
        for side in ("home", "away"):
            for key in ("rest", "b2b", "four_in_six", "history_missing"):
                values[f"{side}_{key}"] = sides[side][key]
        values["elo_diff"] = ratings[home] - ratings[away]
        advantage = 0 if neutral_flags[index] else 65
        probability = 1 / (1 + 10 ** (-(values["elo_diff"] + advantage) / 400))
        values["elo_probability"] = probability
        computed.append(values)

        change = 20 * (won - probability)
        ratings[home] += change
        ratings[away] -= change
        for team, outcome, team_margin in ((home, won, margin), (away, 1 - won, -margin)):
            history = histories[season, team]
            history["wins"].append(outcome)
            history["margin"] += team_margin
            history["dates"].append(game_date)

    columns = set(STRICT_FEATURES) | {"elo_probability"}
    columns.update(column for pair in RECIPE_COLUMNS.values() for column in pair)
    for column in sorted(columns - {"neutral_site"}):
        output[column] = [row[column] for row in computed]
    output["neutral_site"] = neutral_flags
    output["neutral_site_known"] = neutral_known
    output.attrs["neutral_site_note"] = "Unknown flags provisionally use designated-home advantage."
    output.attrs["elo_missing_seasons"] = "75% carryover is applied once per elapsed offseason."
    return output
