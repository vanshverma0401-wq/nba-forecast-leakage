import pytest

from nba_study.availability_minutes import recent_out_minutes, select_history_window


def test_player_minutes_include_absences_in_team_game_denominator():
    games = [
        {"1": ("Darius Brown II", 12.0)},
        {"2": ("Another Player", 19.0)},
        {"1": ("Darius Brown II", 18.0)},
    ]
    known, unknown = recent_out_minutes(["Brown, Darius", "Unknown, Alex"], "CLE", games)
    assert known["player_id"] == "1"
    assert known["minutes_by_game"] == [12.0, 0.0, 18.0]
    assert known["recent_minutes"] == 10.0
    assert unknown["match_status"] == "no_linked_appearance"
    assert unknown["recent_minutes"] == 0.0


def test_empty_team_history_is_flagged():
    result = recent_out_minutes(["Brown, Darius"], "CLE", [])
    assert result[0]["match_status"] == "no_team_history"
    assert result[0]["recent_minutes"] == 0.0


def test_history_uses_last_ten_and_rejects_a_team_game_on_forecast_date():
    games = [(f"2026-11-{day:02d}", str(day)) for day in range(1, 15)]
    assert select_history_window(games, "2026-11-15", "2026-11-16") == games[-10:]
    assert select_history_window(games, "2026-11-13", "2026-11-13") == games[2:12]
    with pytest.raises(ValueError, match="forecast date"):
        select_history_window(games, "2026-11-13", "2026-11-14")


def test_official_cenac_alias_has_the_same_player_id():
    result = recent_out_minutes(["Cenac Jr., Christopher"], "BOS",
                                [{"1643416": ("Chris Cenac Jr.", 17.0)}])
    assert result[0]["player_id"] == "1643416"
    assert result[0]["recent_minutes"] == 17.0


def test_reported_suffix_with_extra_comma_resolves():
    result = recent_out_minutes(["Udeh, Jr., Ernest"], "MIA",
                                [{"1643640": ("Ernest Udeh Jr.", 19.0)}])
    assert result[0]["player_id"] == "1643640"
    assert result[0]["recent_minutes"] == 19.0
