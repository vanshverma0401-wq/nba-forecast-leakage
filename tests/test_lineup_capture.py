from datetime import datetime

from nba_study.lineup_capture import assess_injury, assess_lineup, published_report_slots


DEADLINE = "2026-12-08T23:45:00+00:00"
ON_TIME = {"retrieved_at_utc": "2026-12-08T23:44:59+00:00"}
FIXTURE = {"home_team_id": "1", "away_team_id": "2", "away_code": "BOS", "home_code": "ATL",
           "game_date": "2026-12-08"}


def _team(team_id, state):
    return {"teamId": team_id, "players": [
        {"personId": team_id * 100 + i, "teamId": team_id, "position": position,
         "lineupStatus": state, "rosterStatus": "Active", "timestamp": "unverified"}
        for i, position in enumerate(["PG", "SG", "SF", "PF", "C"])
    ] + [{"personId": team_id * 100 + 99, "teamId": team_id, "position": "",
          "lineupStatus": state, "rosterStatus": "Active"}]}


def test_confirmed_bench_players_do_not_count_as_starters():
    game = {"gameStatus": 1, "homeTeam": _team(1, "Confirmed"), "awayTeam": _team(2, "Confirmed")}
    result = assess_lineup(FIXTURE, game, ON_TIME, DEADLINE)
    assert result["status"] == "confirmed_both"
    assert len(result["home"]["players"]) == len(result["away"]["players"]) == 5


def test_expected_five_does_not_count_as_confirmed():
    game = {"gameStatus": 1, "homeTeam": _team(1, "Confirmed"), "awayTeam": _team(2, "Expected")}
    result = assess_lineup(FIXTURE, game, ON_TIME, DEADLINE)
    assert result["status"] == "unconfirmed"
    assert result["away"]["status"] == "expected"


def test_source_received_at_deadline_or_from_final_is_rejected():
    game = {"gameStatus": 1, "homeTeam": _team(1, "Confirmed"), "awayTeam": _team(2, "Confirmed")}
    assert assess_lineup(FIXTURE, game, {"retrieved_at_utc": DEADLINE}, DEADLINE)["status"] == "received_at_or_after_cutoff"
    game["gameStatus"] = 3
    assert assess_lineup(FIXTURE, game, ON_TIME, DEADLINE)["status"] == "game_not_pregame"


def test_provider_timestamp_cannot_replace_capture_time():
    game = {"gameStatus": 1, "homeTeam": _team(1, "Confirmed"), "awayTeam": _team(2, "Confirmed")}
    assert assess_lineup(FIXTURE, game, {"http_status": 200}, DEADLINE)["status"] == "missing_retrieval_time"


def test_injury_requires_pre_cutoff_receipt_and_both_team_submissions():
    issue = {"issued_utc": "2026-12-08T23:30:00+00:00", "last_modified_utc": "2026-12-08T23:30:04+00:00"}
    matchup = ("2026-12-08", "BOS@ATL")
    reports = {matchup: {"BOS": None, "ATL": []}}
    assert assess_injury(FIXTURE, reports, {**issue, **ON_TIME}, DEADLINE)["status"] == "incomplete_submission"
    reports[matchup]["BOS"] = [("Player, Example", "Out")]
    assert assess_injury(FIXTURE, reports, {**issue, **ON_TIME}, DEADLINE)["status"] == "complete"
    assert assess_injury(FIXTURE, reports, {**issue, "retrieved_at_utc": DEADLINE}, DEADLINE)["status"] == "received_at_or_after_cutoff"


def test_report_index_only_selects_public_slots_issued_by_now():
    root = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_"
    html = f'{root}2026-12-08_06_30PM.pdf {root}2026-12-08_06_45PM.pdf {root}2026-12-08_07_00PM.pdf'
    slots = published_report_slots(html, datetime.fromisoformat("2026-12-08T23:55:00+00:00"))
    assert [slot.strftime("%H:%M") for slot in slots] == ["18:45", "18:30"]
