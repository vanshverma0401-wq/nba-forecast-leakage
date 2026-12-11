from datetime import datetime

import pytest

from nba_study.injury_reports import parse_report_rows, require_report_before_cutoff


def test_report_metadata_after_cutoff_is_rejected():
    issued = datetime.fromisoformat("2026-12-07T02:00:00+00:00")
    cutoff = datetime.fromisoformat("2026-12-07T02:09:17+00:00")
    on_time = datetime.fromisoformat("2026-12-07T02:00:04+00:00")
    late = datetime.fromisoformat("2026-12-07T02:15:04+00:00")
    require_report_before_cutoff(issued, on_time, cutoff)
    with pytest.raises(ValueError, match="before the cutoff"):
        require_report_before_cutoff(issued, late, cutoff)
    with pytest.raises(ValueError, match="before the cutoff"):
        require_report_before_cutoff(cutoff, cutoff, cutoff)


def test_unsubmitted_team_does_not_become_a_submitted_zero():
    rows = [
        ("12/07/2026", "MIA@IND", "Miami Heat", "Example, Alex", "Questionable", ""),
        ("", "", "", "Example, Sam", "Out", ""),
        ("", "", "Indiana Pacers", "", "", "NOT YET SUBMITTED"),
        ("", "CHA@TOR", "Charlotte Hornets", "", "", "ALL AVAILABLE"),
        ("", "", "Toronto Raptors", "Example, Chris", "Probable", ""),
    ]
    result = parse_report_rows(rows)
    assert result[("2026-12-07", "MIA@IND")]["MIA"] == [
        ("Example, Alex", "Questionable"), ("Example, Sam", "Out")
    ]
    assert result[("2026-12-07", "MIA@IND")]["IND"] is None
    assert result[("2026-12-07", "CHA@TOR")]["CHA"] == []


def test_team_from_another_matchup_fails_instead_of_getting_joined():
    with pytest.raises(ValueError, match="does not match"):
        parse_report_rows([
            ("12/07/2026", "MIA@IND", "Brooklyn Nets", "Example, Alex", "Out", ""),
        ])
