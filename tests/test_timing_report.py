from itertools import product

import numpy as np
import pandas as pd
import pytest

from nba_study.timing_report import plot_timing, summarize_timing


def forecasts():
    rows = []
    for season, prior, model, recipe, idx in product(
        ("22021", "22022"), (2, 5, 10), ("logistic", "boosted"),
        ("strict", "stale", "target", "later_1", "later_3", "later_5", "full"), range(3),
    ):
        probability = {
            "strict": 0.6, "stale": 0.49, "target": {2: 0.8, 5: 0.75, 10: 0.7}[prior],
            "later_1": 0.65, "later_3": 0.67, "later_5": 0.69, "full": 0.85,
        }[recipe]
        rows.append({
            "season_id": season, "game_id": f"{season}-{idx}", "game_date": f"{season[1:]}-11-{1 + idx:02d}",
            "phase": ("early", "middle", "late")[idx], "model": model, "recipe": recipe, "prior": prior,
            "home_win": 1, "probability": probability, "target_weight": 1 / (prior + 2 + idx),
        })
    return pd.DataFrame(rows)


def test_timing_contrasts_and_recipe_gains_use_paired_log_loss():
    tables = summarize_timing(forecasts(), primary_reps=40, summary_reps=25)
    main = tables["timing_contrasts"].query("model == 'logistic' and season_id == 'all' and phase == 'all'")
    main = main.set_index("contrast")
    assert main.loc["same_count", "estimate"] == pytest.approx(np.log(0.8 / 0.65))
    assert main.loc["attenuation", "estimate"] == pytest.approx(np.log(0.8 / 0.7))
    np.testing.assert_allclose(main["lower_95"], main["upper_95"])

    stale = tables["timing_gains"].query(
        "model == 'logistic' and season_id == 'all' and phase == 'all' and prior == 2 and recipe == 'stale'"
    ).set_index("metric")
    assert stale.loc["log_loss", "estimate"] == pytest.approx(np.log(0.49 / 0.6))
    assert stale.loc["accuracy", "estimate"] == -1.0


def test_original_phases_preserved_and_eligibility_compared_to_reference(tmp_path):
    data = forecasts()
    reference = data[["season_id", "game_id", "game_date", "phase"]].drop_duplicates()
    reference = pd.concat([reference, pd.DataFrame([{
        "season_id": "22021", "game_id": "excluded", "game_date": "2021-10-30", "phase": "early",
    }])], ignore_index=True)
    tables = summarize_timing(data, reference_games=reference, primary_reps=20, summary_reps=20)
    early = tables["timing_weights"].query("model == 'logistic' and season_id == 'all' and phase == 'early'")
    assert early["n_games"].tolist() == [2, 2, 2]
    np.testing.assert_allclose(early["mean_target_weight"], [0.25, 1 / 7, 1 / 12])
    season = tables["timing_eligibility"].set_index("season_id").loc["22021"]
    assert season.eligible_games == 3 and season.reference_games == 4 and season.excluded_games == 1
    assert season.first_reference_date == "2021-10-30" and season.first_eligible_date == "2021-11-01"

    figure = tmp_path / "timing.png"
    plot_timing(tables, figure)
    assert figure.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_incomplete_arms_and_inconsistent_timing_weights_are_rejected():
    data = forecasts()
    with pytest.raises(ValueError, match="complete"):
        summarize_timing(data.iloc[1:], primary_reps=20, summary_reps=20)
    data.loc[0, "target_weight"] = 0.123
    with pytest.raises(ValueError, match="target weight"):
        summarize_timing(data, primary_reps=20, summary_reps=20)
