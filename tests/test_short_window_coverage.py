from itertools import product

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from scipy.special import expit, logit

from nba_study.short_window_coverage import (
    ARMS,
    MODELS,
    SCENARIOS,
    build_simulation_scenarios,
    latent_draw,
    observed_sensitivity,
    prepare_audit,
    simulate_coverage,
)


def fixture():
    games = pd.DataFrame([
        ("g1", "22021", "2021-12-19", "1", "2", 1),
        ("g2", "22021", "2021-12-20", "2", "3", 0),
        ("g3", "22021", "2021-12-29", "1", "2", 1),
        ("g4", "22022", "2022-12-15", "1", "2", 0),
    ], columns=["game_id", "season_id", "game_date", "home_team_id", "away_team_id", "home_win"])
    targets, forecasts = [], []
    for row, arm in product(games.to_dict("records"), ARMS):
        info = {k: v for k, v in row.items() if not k.endswith("team_id")}
        targets.append({**info, "role": "test", "protocol": arm, "target_season": row["season_id"]})
        for model in MODELS:
            p = {ARMS[0]: 0.75, ARMS[1]: 0.25, ARMS[2]: 0.5}[arm]
            forecasts.append({**info, "protocol": arm, "model": model, "probability": p})
    return games, pd.DataFrame(targets), pd.DataFrame(forecasts)


def test_exact_conditional_target_and_marginal_trend():
    audit = prepare_audit(*fixture())
    scenarios, truth = build_simulation_scenarios(audit)
    gain = truth.query("model == 'logistic' and contrast == 'retrospective_total_gain'")
    assert gain.expected_gain.iloc[0] == pytest.approx(-0.5 * np.log(3))
    assert gain.expected_gain.iloc[1] == gain.expected_gain.iloc[0]
    assert np.array_equal(scenarios[0].probability, scenarios[1].probability)
    assert scenarios[2].probability[0, 0] == pytest.approx(expit(logit(0.75) - 0.30))
    assert scenarios[2].probability[2, 0] == pytest.approx(expit(logit(0.75) + 0.30))
    assert scenarios[2].probability[3, 0] == pytest.approx(0.75)
    assert scenarios[2].expected[0, 0] == pytest.approx(
        (1 - 2 * scenarios[2].probability[:, 0].mean()) * np.log(3)
    )


def test_seeded_latent_shocks_use_calendar_week_and_opposite_team_signs():
    audit = prepare_audit(*fixture())
    assert audit.week_codes.tolist() == [0, 0, 1, 2]
    assert audit.away_codes[0] == audit.home_codes[1]
    assert audit.home_codes[0] == audit.home_codes[2] != audit.home_codes[3]
    scenario = SCENARIOS[1]
    draw = latent_draw(audit, scenario, 1, 0)
    rng = np.random.default_rng(np.random.SeedSequence([20261207, 1, 0]))
    individual = rng.standard_normal(4)
    weeks = rng.standard_normal(audit.n_weeks)
    teams = rng.standard_normal(audit.n_teams)
    expected = np.sqrt(0.8) * individual + np.sqrt(0.1) * weeks[audit.week_codes]
    expected += np.sqrt(0.05) * (teams[audit.home_codes] - teams[audit.away_codes])
    np.testing.assert_array_equal(draw, expected)


def test_all_tables_reproduce_at_fixed_configuration_and_preserve_the_real_calendar():
    audit = prepare_audit(*fixture())
    scenarios, _ = build_simulation_scenarios(audit)
    coverage = simulate_coverage(audit, scenarios, datasets=7, resamples=21)
    assert_frame_equal(coverage, simulate_coverage(audit, scenarios, datasets=7, resamples=21))
    assert len(coverage) == 54
    np.testing.assert_allclose(coverage.empirical_coverage, coverage.covered / 7)
    observed = observed_sensitivity(audit, reps=30)
    assert len(observed) == 3 * 3 * 3 * 2
    assert (observed.groupby(["season_id", "model", "contrast"]).estimate.nunique() == 1).all()
    assert observed.query("season_id == 'all'").n_games.unique().tolist() == [4]


def test_enrollment_rejects_wrong_game_date_missing_arm_and_impossible_self_game():
    games, enrollment, predictions = fixture()
    changed = predictions.copy()
    changed.loc[0, "game_date"] = "2021-12-18"
    with pytest.raises(ValueError, match="enrollment"):
        prepare_audit(games, enrollment, changed)
    with pytest.raises(ValueError, match="complete"):
        prepare_audit(games, enrollment, predictions.iloc[1:])
    games.loc[0, "home_team_id"] = games.loc[0, "away_team_id"]
    with pytest.raises(ValueError, match="distinct"):
        prepare_audit(games, enrollment, predictions)
