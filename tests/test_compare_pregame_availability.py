from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit


@pytest.fixture
def scorer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import compare_pregame_availability

    return compare_pregame_availability


def test_offset_fit_has_no_intercept_and_uses_all_rows(scorer):
    # With p=.5 and x=1, the unpenalized score equation yields sigmoid(beta)=3/4.
    probability = np.array([.5, .5, .5, .5, .6])
    out_difference = np.array([1, 1, 1, 1, 0])
    outcome = np.array([1, 1, 1, 0, 0])
    beta = scorer.fit_offset(probability, out_difference, outcome)
    assert beta == pytest.approx(logit(.75))
    assert scorer.adjust_probability(probability, out_difference, beta).tolist() == pytest.approx([.75] * 4 + [.6])


def test_offset_fit_rejects_separation(scorer):
    with pytest.raises(ValueError, match="finite"):
        scorer.fit_offset([.5, .5], [1, -1], [1, 0])


def eligible_row():
    return pd.DataFrame([{"game_id": "0022500001", "game_date": "2026-04-10", "cohort": "train",
                          "eligibility": "eligible", "home_out": "1", "away_out": "3",
                          "cutoff_utc": "2026-04-10T01:09:17Z", "report_issued_utc": "2026-04-10T01:00:00Z",
                          "report_last_modified_utc": "2026-04-10T01:01:00Z"}])


def test_report_cutoff_handles_eastern_dst(scorer):
    frame = scorer.validate_enrollment(eligible_row(), "2026-12-07T02:09:17.611099Z")
    assert frame.loc[0, "out_difference"] == 2


@pytest.mark.parametrize(("column", "value", "error"), [
    ("cutoff_utc", "2026-04-10T02:09:17Z", "cutoff"),
    ("report_issued_utc", "2026-04-10T01:00:00", "timezone"),
    ("report_issued_utc", "2026-04-10T01:05:00Z", "9:00"),
    ("report_last_modified_utc", "2026-04-10T01:09:17Z", "before"),
    ("away_out", "2.5", "integer"),
])
def test_invalid_eligible_reports_rejected(scorer, column, value, error):
    ledger = eligible_row()
    ledger.loc[0, column] = value
    with pytest.raises(ValueError, match=error):
        scorer.validate_enrollment(ledger, "2026-12-07T02:09:17.611099Z")
