import pandas as pd
import pytest

from nba_study.pregame_live import fixture_inventory, pending_forecasts, reconcile_games, verified_outcomes


def fixture(day="2026-12-07", kickoff="2026-12-08T00:00:00Z", status=1, game_id="0022601212",
            postponed="N", home="1", away="2"):
    return {"gameId": game_id, "gameDateEst": day, "gameDateTimeUTC": kickoff,
            "gameStatus": status, "postponedStatus": postponed, "isNeutral": False,
            "homeTeam": {"teamId": home, "teamTricode": "HME", "score": 103},
            "awayTeam": {"teamId": away, "teamTricode": "AWY", "score": 99}}


def schedule(*games):
    return {"leagueSchedule": {"seasonYear": "2026-27", "gameDates": [{"games": games}]}}


def test_pending_forecasts_require_regular_season_future_and_non_postponed():
    source = schedule(fixture(), fixture(game_id="0062600001"),
                      fixture(game_id="0022601213", postponed="P"), fixture(game_id="0022601214", status=2))
    inventory = fixture_inventory(source, 2026)
    target = pending_forecasts(inventory, pd.Timestamp("2026-12-07T23:00:00Z"))
    assert target.game_id.tolist() == ["0022601212"]
    assert target.game_date.tolist() == ["2026-12-07"]
    assert "home_points" not in target
    with pytest.raises(ValueError, match="future regular-season"):
        pending_forecasts(inventory, pd.Timestamp("2026-12-08T00:00:00Z"))


def test_outcomes_are_separate_and_a_changed_fixture_is_flagged():
    scheduled = fixture_inventory(schedule(fixture()), 2026)
    forecasts = scheduled.assign(forecast_utc="2026-12-07T23:00:00Z", probability=.6)
    pending = reconcile_games(forecasts, scheduled)
    assert pending.resolution.tolist() == ["pending"]
    final = fixture_inventory(schedule(fixture(status=3)), 2026)
    outcomes = pd.DataFrame([{"game_id":"0022601212", "home_points":103, "away_points":99, "home_win":1}])
    complete = reconcile_games(forecasts, final, outcomes)
    assert complete.resolution.tolist() == ["scored"]
    assert complete.home_win.tolist() == [1]
    swapped = fixture_inventory(schedule(fixture(status=3, home="2", away="1")), 2026)
    assert reconcile_games(forecasts, swapped).resolution.tolist() == ["fixture_changed"]
    preempted = fixture_inventory(schedule(fixture(status=3, kickoff="2026-12-07T22:59:00Z")), 2026)
    assert reconcile_games(forecasts, preempted).resolution.tolist() == ["fixture_changed"]


def test_official_neutral_designation_resolves_two_away_markers():
    document = {"resultSets": [{"name": "LeagueGameLog", "headers": [
        "GAME_ID", "SEASON_ID", "TEAM_ID", "TEAM_ABBREVIATION", "GAME_DATE", "MATCHUP", "PTS", "WL"
    ], "rowSet": [
        ["0022601212", "22026", "2", "AWY", "2026-12-07", "AWY @ HME", 99, "L"],
        ["0022601212", "22026", "1", "HME", "2026-12-07", "HME @ AWY", 103, "W"],
    ]}]}
    neutral_game = dict(fixture(status=3), isNeutral=True)
    neutral = fixture_inventory(schedule(neutral_game), 2026)
    verified = verified_outcomes(neutral, document, require_all=True)
    assert verified.home_team_id.tolist() == ["1"]
    assert verified.home_win.tolist() == [1]
    assert verified.neutral_site.tolist() == [True]
    assert document["resultSets"][0]["rowSet"][1][5] == "HME @ AWY"
    ordinary = fixture_inventory(schedule(fixture(status=3)), 2026)
    with pytest.raises(ValueError, match="expected one home and one away"):
        verified_outcomes(ordinary, document, require_all=True)
