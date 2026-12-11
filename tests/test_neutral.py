import pytest

from nba_study.games import pair_team_games
from nba_study.neutral import normalize_neutral_matchups


def test_verified_box_score_resolves_both_away_markers():
    base = {"GAME_ID": "0022500147", "SEASON_ID": "22025", "GAME_DATE": "2025-11-01"}
    rows = [
        {**base, "TEAM_ID": 1610612765, "TEAM_ABBREVIATION": "DET",
         "MATCHUP": "DET @ DAL", "WL": "W", "PTS": 122},
        {**base, "TEAM_ID": 1610612742, "TEAM_ABBREVIATION": "DAL",
         "MATCHUP": "DAL @ DET", "WL": "L", "PTS": 110},
    ]
    with pytest.raises(ValueError, match="one home"):
        pair_team_games(rows)
    game = pair_team_games(normalize_neutral_matchups(rows))[0]
    assert game["home_team"] == "DET"
    assert game["home_win"] == 1
