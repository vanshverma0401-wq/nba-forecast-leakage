"""Synthetic checks for the separately configured earlier-era replication."""

import pandas as pd
import pytest

from nba_study import historical


def ledger(year, rounds=82, drop_final=False):
    dates = pd.date_range(f"{year}-12-25" if year == 2011 else f"{year}-11-01", periods=rounds)
    rows = []
    for day, date in enumerate(dates):
        for pair in range(15):
            number = day * 15 + pair + 1
            rows.append({"game_id": f"002{year % 100:02d}{number:05d}",
                         "season_id": f"2{year}", "game_date": date.strftime("%Y-%m-%d"),
                         "home_team_id": str(1610612700 + 2 * pair),
                         "away_team_id": str(1610612701 + 2 * pair),
                         "home_team": f"H{pair}", "away_team": f"A{pair}",
                         "home_points": 101, "away_points": 99, "home_win": 1})
    return pd.DataFrame(rows[:-1] if drop_final else rows)


def all_games():
    return pd.concat([ledger(y, rounds=66 if y == 2011 else 82, drop_final=y == 2012)
                      for y in range(2004, 2014)], ignore_index=True)


def test_historical_counts_and_five_origins_are_independent_of_modern_defaults():
    games = all_games()
    coverage = historical.validate_ledger(games)
    assert len(games) == 12059
    assert coverage.loc[coverage.season_id == "22011", "games"].item() == 990
    assert coverage.loc[coverage.season_id == "22012", "games"].item() == 1229
    splits = historical.make_historical_splits(games)
    assert [s.season_id for s in splits] == ["22009", "22010", "22011", "22012", "22013"]
    assert [len(s.train_indices) for s in splits] == [6150, 7380, 8610, 9600, 10829]
    assert sum(len(s.test_indices) for s in splits) == 5909
    for split in splits:
        assert games.iloc[split.train_indices].game_date.max() < games.iloc[split.test_indices].game_date.min()


def test_missing_or_duplicate_game_is_rejected_before_features():
    games = ledger(2004)
    with pytest.raises(ValueError, match="1230"):
        historical.validate_ledger(games.iloc[:-1], years=(2004,))
    with pytest.raises(ValueError, match="unique"):
        historical.validate_ledger(pd.concat([games, games.iloc[:1]]), years=(2004,))


def test_london_neutral_flag_preserves_statistical_home_and_records_override():
    game = {"game_id": "0021000914", "season_id": "22010", "game_date": "2011-03-04",
            "home_team_id": "1610612751", "away_team_id": "1610612761", "home_team": "NJN", "away_team": "TOR",
            "home_points": 116, "away_points": 103, "home_win": 1}
    schedules = {"22010": {"leagueSchedule": {"gameDates": [{"games": [{
        "gameId": game["game_id"], "gameDateEst": "2011-03-04T00:00:00Z",
        "homeTeam": {"teamId": 1610612751}, "awayTeam": {"teamId": 1610612761},
        "arenaName": "The O2", "arenaCity": "London", "arenaState": "", "isNeutral": False,
    }]}]}}}
    result = historical.attach_venue_metadata(pd.DataFrame([game]), schedules)
    assert result.home_team.item() == "NJN"
    assert result.neutral_site.item() == 1
    assert result.neutral_classification_source.item() == "curated_official_London_game"
    assert not result.api_is_neutral.item()


def test_mismatched_or_missing_venue_ledger_is_rejected():
    game = ledger(2004).iloc[:1]
    with pytest.raises(ValueError, match="venue"):
        historical.attach_venue_metadata(game, {"22004": {"leagueSchedule": {"gameDates": []}}})
    row = game.iloc[0]
    schedule = {"leagueSchedule": {"gameDates": [{"games": [{
        "gameId": row.game_id, "gameDateEst": row.game_date,
        "homeTeam": {"teamId": int(row.away_team_id)}, "awayTeam": {"teamId": int(row.home_team_id)},
        "arenaName": "Arena", "arenaCity": "City", "isNeutral": False,
    }]}]}}
    with pytest.raises(ValueError, match="home/away"):
        historical.attach_venue_metadata(game, {"22004": schedule})


def test_official_alternate_domestic_home_is_not_automatically_neutral():
    game = ledger(2005).iloc[:1]
    row = game.iloc[0]
    schedule = {"leagueSchedule": {"gameDates": [{"games": [{
        "gameId": row.game_id, "gameDateEst": row.game_date,
        "homeTeam": {"teamId": int(row.home_team_id)}, "awayTeam": {"teamId": int(row.away_team_id)},
        "arenaName": "Ford Center", "arenaCity": "Oklahoma City", "isNeutral": False,
    }]}]}}
    result = historical.attach_venue_metadata(game, {"22005": schedule})
    assert result.neutral_site.item() == 0


def test_scoring_rejects_absent_lock_without_fitting(tmp_path):
    with pytest.raises(ValueError, match="freeze"):
        historical.score(tmp_path)


def test_unreviewed_venue_city_cannot_silently_enter_the_replication():
    games = ledger(2004).iloc[:1].copy()
    games["venue_city"] = "Unknown Overseas City"
    games["venue_state"] = ""
    games["neutral_site"] = 0
    with pytest.raises(ValueError, match="city"):
        historical.audit_venue_inventory(games)


def test_only_source_backed_unplayed_cancellation_is_excluded():
    rows = [{"GAME_ID": "0021201214", "GAME_DATE": "2013-04-16", "TEAM_ID": team,
             "WL": None, "MIN": 0, "PTS": 0} for team in (1610612738, 1610612754)]
    kept, exclusions = historical.exclude_documented_cancellations(rows)
    assert kept == [] and len(exclusions) == 2
    unknown = [{**row, "GAME_ID": "0021200001"} for row in rows]
    kept, exclusions = historical.exclude_documented_cancellations(unknown)
    assert len(kept) == 2 and exclusions == []
    with pytest.raises(ValueError, match="cancellation"):
        historical.exclude_documented_cancellations([{**row, "WL": "W"} for row in rows])


def test_source_reported_new_jersey_region_is_preserved_without_imputation():
    games = ledger(2004).iloc[:1].copy()
    games["venue_city"], games["venue_state"], games["neutral_site"] = "New Jersey", "NJ", 0
    inventory = historical.audit_venue_inventory(games)
    assert inventory.venue_city.item() == "New Jersey"
    assert inventory.geographic_review.item() == "United_States_source_reported_region_not_municipality"
