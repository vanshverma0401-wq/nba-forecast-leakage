"""Designated home teams from official NBA BoxScoreSummaryV3 records.

LeagueGameLog codes both teams as away for these games. Confirm each new
override from https://www.nba.com/game/{game_id}/box-score or the NBA API.
"""

NEUTRAL_HOME_IDS = {
    "0022400147": "1610612764",  # Washington, Mexico City
    "0022401229": "1610612749",  # Milwaukee, Las Vegas
    "0022401230": "1610612760",  # Oklahoma City, Las Vegas
    "0022400621": "1610612754",  # Indiana, Paris
    "0022400633": "1610612759",  # San Antonio, Paris
    "0022500147": "1610612765",  # Detroit, Mexico City
    "0022501229": "1610612753",  # Orlando, Las Vegas
    "0022501230": "1610612760",  # Oklahoma City, Las Vegas
    "0022500578": "1610612753",  # Orlando, Berlin
    "0022500602": "1610612763",  # Memphis, London
}


def normalize_neutral_matchups(rows):
    """Use verified designations exclusively for duplicated away markers."""
    groups = {}
    for row in rows:
        if row["GAME_ID"] in NEUTRAL_HOME_IDS:
            groups.setdefault(row["GAME_ID"], []).append(row)
    for game_id, pair in groups.items():
        if len(pair) != 2 or any(" @ " not in row["MATCHUP"] for row in pair):
            continue
        home = [row for row in pair if str(row["TEAM_ID"]) == NEUTRAL_HOME_IDS[game_id]]
        if len(home) != 1:
            raise ValueError(f"game {game_id} is missing its verified home team")
        home[0]["MATCHUP"] = home[0]["MATCHUP"].replace(" @ ", " vs. ")
    return rows
