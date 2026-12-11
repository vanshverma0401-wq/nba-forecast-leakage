#!/usr/bin/env python3
"""Compare the frozen logistic forecast with a minutes-weighted Out adjustment."""

import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from compare_pregame_availability import (FINAL_RECONCILIATION, IDENTITY, _digest, _json, _pilot_outcomes,
                                          _score, _write_csv, adjust_probability, fit_offset,
                                          validate_enrollment)
from nba_study.draft import OUTPUT, _read_output
from nba_study.pregame_live import PILOT_DIR, verify_pilot_artifacts
from nba_study.pregame_replay import reference_inputs


BASELINE = Path("artifacts/followups/2026-12-08-player-availability")
KEY = [*IDENTITY, "cohort"]
MINUTES = ["home_out_minutes", "away_out_minutes"]
HISTORY = ["home_history_games", "away_history_games"]
ELIGIBLE_COUNTS = {"train": 497, "replay": 225, "pilot": 4}
CANDIDATE_COUNTS = {"train": 734, "replay": 333, "pilot": 4}


def join_weights(enrollment, weights):
    """Attach one weight per eligible game and retain all candidate fixtures."""
    required = [*KEY, *MINUTES, *HISTORY]
    if not set(required).issubset(weights.columns):
        raise ValueError("The weights ledger lacks its game identity, minutes, or history fields")
    weights = weights[required].copy()
    paired = enrollment.merge(weights, on=KEY, how="outer", validate="one_to_one", indicator=True)
    if (paired._merge.eq("right_only").any()
            or not paired._merge.eq("both").equals(paired.eligibility.eq("eligible"))):
        raise ValueError("The weights must cover exactly the original eligible game IDs, dates, and cohorts")
    found = paired._merge.eq("both")
    history = paired.loc[found, HISTORY].to_numpy(dtype=float)
    minutes = paired.loc[found, MINUTES].to_numpy(dtype=float)
    if (not np.isfinite(history).all() or (history < 0).any() or (history > 10).any()
            or not np.equal(history, np.floor(history)).all()):
        raise ValueError("History game counts must be integers from zero through ten")
    if not np.isfinite(minutes).all() or (minutes < 0).any():
        raise ValueError("Out minutes must be finite and nonnegative")
    if np.any((history == 0) & (minutes != 0)):
        raise ValueError("A team with zero prior games must have zero Out minutes")
    for side in ("home", "away"):
        paired[f"{side}_empty_history"] = paired[f"{side}_history_games"].eq(0).where(found)
    paired["out_minutes_difference"] = paired.away_out_minutes - paired.home_out_minutes
    # Pandas outer merges can sort keys even with sort=False. Restore the
    # previously committed candidate order so the baseline stays comparable.
    return enrollment[KEY].merge(paired.drop(columns="_merge"), on=KEY, validate="one_to_one")


def _read_csv(payload):
    return pd.read_csv(BytesIO(payload), dtype={"game_id": str}, float_precision="round_trip")


def _read_bound_csv(path, expected_hash):
    payload = path.read_bytes()
    if _digest(payload) != expected_hash:
        raise ValueError(f"Hash mismatch for {path.name}")
    return _read_csv(payload)


def _check_cohort_identity(paired, baseline):
    identity = [*KEY, "eligibility"]
    expected = paired.loc[paired.cohort.ne("train"), identity]
    verified = expected.merge(baseline[identity], on=identity, validate="one_to_one", how="outer", indicator=True)
    if not verified._merge.eq("both").all():
        raise ValueError("Baseline predictions disagree with the frozen replay and pilot enrollment")


def compare(output_dir, *, baseline_dir=BASELINE, pilot_dir=PILOT_DIR, input_dir=OUTPUT,
            reconciliation_dir=None):
    reconciliation_dir = reconciliation_dir or pilot_dir / FINAL_RECONCILIATION
    destination = output_dir.resolve()
    for anchor in (baseline_dir, pilot_dir, input_dir, reconciliation_dir):
        protected = anchor.resolve()
        if destination == protected or protected in destination.parents or destination in protected.parents:
            raise ValueError("The weighted comparison needs a separate output directory")

    baseline_fit_bytes = (baseline_dir / "fit.json").read_bytes()
    baseline_fit = json.loads(baseline_fit_bytes)
    baseline = _read_bound_csv(baseline_dir / "paired_predictions.csv", baseline_fit["paired_predictions_sha256"])
    enrollment = _read_bound_csv(baseline_dir / "enrollment.csv", baseline_fit["enrollment_sha256"])
    verified_pilot = verify_pilot_artifacts(pilot_dir, input_dir=input_dir)
    pilot = json.loads((pilot_dir / "pilot.json").read_text())
    if (baseline_fit["pilot_manifest_sha256"] != verified_pilot["pilot_manifest_sha256"]
            or baseline_fit["pilot_model_sha256"] != pilot["model_sha256"]):
        raise ValueError("Baseline and weighted comparison have different original pilot locks")
    enrollment = validate_enrollment(enrollment, pilot["forecast_utc"])
    if (enrollment.cohort.value_counts().to_dict() != CANDIDATE_COUNTS
            or enrollment.loc[enrollment.eligibility.eq("eligible")].cohort.value_counts().to_dict() != ELIGIBLE_COUNTS):
        raise ValueError("The original candidate or eligible game counts changed")
    weights_audit_bytes = (output_dir / "minute_source_audit.json").read_bytes()
    weights_audit = json.loads(weights_audit_bytes)
    if (weights_audit["original_enrollment_sha256"] != baseline_fit["enrollment_sha256"]
            or weights_audit["current_history_sha256"] != pilot["output_sha256"]["available_current_history.csv"]
            or weights_audit["eligible_counts"] != ELIGIBLE_COUNTS):
        raise ValueError("The minute-weight audit does not bind to the original enrollment and pilot history")
    for path, field in ((baseline_dir / "reported_players.csv", "reported_players_sha256"),
                        (output_dir / "player_minute_audit.csv", "player_minute_audit_sha256")):
        if _digest(path.read_bytes()) != weights_audit[field]:
            raise ValueError(f"Hash mismatch for {path.name}")
    weights = _read_bound_csv(output_dir / "minute_weights.csv", weights_audit["minute_weights_sha256"])
    paired = join_weights(enrollment, weights)
    _check_cohort_identity(paired, baseline)
    selected = paired.loc[paired.cohort.eq("train") & paired.eligibility.eq("eligible")]
    prior_ids = baseline_fit["eligible_training_game_ids"]
    if set(selected.game_id) != set(prior_ids) or len(selected) != len(prior_ids):
        raise ValueError("The training games differ from the verified headcount fit")
    _, _, reference = reference_inputs(input_dir)
    reference = reference.loc[reference.model.eq("logistic") & reference.season_id.eq("22025")]
    train = selected.merge(reference[[*IDENTITY, "probability", "home_win", "fit_cutoff"]],
                           on=IDENTITY, validate="one_to_one")
    if len(train) != len(selected) or sorted(train.fit_cutoff.unique().tolist()) != (
            baseline_fit["offset_fit_out_of_sample_logistic_model_cutoff"]):
        raise ValueError("The original out-of-sample training probabilities or fit origins changed")
    beta = fit_offset(train.probability, train.out_minutes_difference, train.home_win)

    forecasts = _read_output(pilot_dir / "forecasts.csv")
    if not forecasts.set_index("game_id").probability.sort_index().equals(
            baseline.loc[baseline.cohort.eq("pilot")].set_index("game_id").baseline_probability.sort_index()):
        raise ValueError("The four baseline probabilities differ from the original pilot forecast ledger")
    new_fields = [*MINUTES, *HISTORY, "home_empty_history", "away_empty_history", "out_minutes_difference"]
    predictions = baseline.drop(columns="adjusted_probability").merge(
        paired[[*KEY, *new_fields]], on=KEY, validate="one_to_one")
    if (not predictions[KEY].equals(baseline[KEY])
            or not np.array_equal(predictions.baseline_probability, baseline.baseline_probability)):
        raise ValueError("Baseline forecast row order or probabilities changed")
    eligible = predictions.eligibility.eq("eligible")
    predictions.loc[eligible, "adjusted_probability"] = adjust_probability(
        predictions.loc[eligible, "baseline_probability"], predictions.loc[eligible, "out_minutes_difference"], beta)
    prediction_hash = _write_csv(output_dir / "paired_predictions.csv", predictions)
    _json(output_dir / "fit.json", {
        "coefficient": beta, "coefficient_term": "away Out minutes minus home Out minutes",
        "intercept_fitted": False, "label": "exploratory_retrospective_weighted_availability_comparison",
        "counts_by_cohort": baseline_fit["counts_by_cohort"],
        "baseline_probabilities_exact": True, "eligible_training_game_ids": train.game_id.tolist(),
        "offset_fit_out_of_sample_logistic_model_cutoff": sorted(train.fit_cutoff.unique().tolist()),
        "offset_fit_last_game_date": train.game_date.max(), "replay_fit_cutoff": baseline_fit["replay_fit_cutoff"],
        "baseline_fit_sha256": _digest(baseline_fit_bytes), "baseline_enrollment_sha256": baseline_fit["enrollment_sha256"],
        "baseline_paired_predictions_sha256": baseline_fit["paired_predictions_sha256"],
        "pilot_manifest_sha256": verified_pilot["pilot_manifest_sha256"], "pilot_model_sha256": pilot["model_sha256"],
        "minute_weights_sha256": weights_audit["minute_weights_sha256"],
        "reported_players_sha256": weights_audit["reported_players_sha256"],
        "player_minute_audit_sha256": weights_audit["player_minute_audit_sha256"],
        "minute_source_audit_sha256": _digest(weights_audit_bytes), "paired_predictions_sha256": prediction_hash,
        "source_code_sha256": _digest(Path(__file__).read_bytes()),
    })

    history = _read_output(pilot_dir / "available_current_history.csv")
    pilot_outcomes = _pilot_outcomes(reconciliation_dir, forecasts, pilot["season_start_year"])
    outcomes = pd.concat([history[["game_id", "home_win"]].assign(cohort="replay"),
                          pilot_outcomes.assign(cohort="pilot")], ignore_index=True)
    per_game, summary = _score(predictions, outcomes)
    full_history = eligible & predictions.cohort.eq("replay") & predictions[HISTORY].eq(10).all(axis=1)
    if not full_history.any():
        raise ValueError("Expected replay games with ten prior games for both teams")
    _, sensitivity = _score(predictions.loc[full_history], outcomes)
    sensitivity["label"] = "eligible_replay_games_with_ten_prior_games_for_both_teams"
    sensitivity["all_eligible_replay_games"] = ELIGIBLE_COUNTS["replay"]
    sensitivity["offset_coefficient_reused"] = beta
    _write_csv(output_dir / "paired_game_scores.csv", per_game)
    _write_csv(output_dir / "summary.csv", summary)
    _write_csv(output_dir / "full_history_sensitivity.csv", sensitivity)
    return summary, sensitivity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--baseline-dir", type=Path, default=BASELINE)
    parser.add_argument("--input-dir", type=Path, default=OUTPUT)
    parser.add_argument("--pilot-dir", type=Path, default=PILOT_DIR)
    parser.add_argument("--reconciliation-dir", type=Path)
    args = parser.parse_args()
    summary, sensitivity = compare(args.output_dir, baseline_dir=args.baseline_dir, pilot_dir=args.pilot_dir,
                                   input_dir=args.input_dir, reconciliation_dir=args.reconciliation_dir)
    print(summary.to_string(index=False))
    print(sensitivity.to_string(index=False))


if __name__ == "__main__":
    main()
