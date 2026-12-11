#!/usr/bin/env python3
"""Score the frozen logistic forecast with one pregame availability adjustment."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit

from nba_study.draft import OUTPUT, _read_output
from nba_study.inference import METRICS, probability_losses
from nba_study.pregame_live import (PILOT_DIR, fixture_inventory, reconcile_games,
                                    verified_outcomes, verify_pilot_artifacts)
from nba_study.pregame_replay import GAME_COLUMNS, OUTCOME_COLUMNS, load_model, reference_inputs, replay_features


FINAL_RECONCILIATION = Path("reconciliations/20261208T040304079648Z")
IDENTITY = ["game_id", "game_date"]
CAPTURE = ["cutoff_utc", "report_issued_utc", "report_last_modified_utc"]
ENROLLMENT = [*IDENTITY, "cohort", "eligibility", "home_out", "away_out", *CAPTURE]
COHORTS = ("train", "replay", "pilot")
EASTERN = "America/New_York"
CLIP_LOGIT = 40


def _timestamp(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError("Eligible report timestamps require an explicit timezone")
    return stamp.tz_convert("UTC")


def validate_enrollment(ledger, pilot_cutoff):
    if not set(ENROLLMENT).issubset(ledger.columns):
        raise ValueError("Enrollment is missing required timestamp, count, or fixture fields")
    ledger = ledger[ENROLLMENT].copy()
    if (ledger.game_id.isna().any() or not ledger.game_id.str.fullmatch(r"\d{10}").all()
            or ledger.game_id.duplicated().any() or not ledger.cohort.isin(COHORTS).all()
            or ledger.eligibility.isna().any() or ledger.eligibility.str.strip().eq("").any()):
        raise ValueError("Enrollment needs distinct game IDs and valid cohorts and eligibility")
    dates = pd.to_datetime(ledger.game_date, format="%Y-%m-%d", errors="raise")
    if dates.isna().any() or not dates.dt.strftime("%Y-%m-%d").eq(ledger.game_date).all():
        raise ValueError("Enrollment dates must be NBA calendar dates")
    eligible = ledger.eligibility.eq("eligible")
    observed = ledger.loc[eligible, CAPTURE].apply(lambda series: series.map(_timestamp))
    previous = dates[eligible] - pd.Timedelta(days=1)
    issue = (previous + pd.Timedelta(hours=21)).dt.tz_localize(EASTERN).dt.tz_convert("UTC")
    cutoff = issue + pd.Timedelta(minutes=9, seconds=17)
    cutoff.loc[ledger.loc[eligible, "cohort"].eq("pilot")] = _timestamp(pilot_cutoff)
    if not observed.cutoff_utc.eq(cutoff).all():
        raise ValueError("Eligible report cutoff differs from the locked cutoff")
    if not observed.report_issued_utc.eq(issue).all():
        raise ValueError("Eligible report must be the previous NBA date's 9:00 p.m. Eastern report")
    for field in ("report_issued_utc", "report_last_modified_utc"):
        if not observed[field].lt(cutoff).all():
            raise ValueError(f"Eligible {field} must be strictly before the cutoff")
    counts = ledger.loc[eligible, ["home_out", "away_out"]].apply(pd.to_numeric, errors="coerce")
    values = counts.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or not np.equal(values, np.floor(values)).all():
        raise ValueError("Eligible Out counts must be nonnegative integers")
    ledger["out_difference"] = (counts.away_out - counts.home_out).astype("Int64")
    return ledger


def _offsets(probability, out_difference):
    probability = np.asarray(probability, dtype=float)
    x = np.asarray(out_difference, dtype=float)
    if (probability.ndim != 1 or x.shape != probability.shape or not np.isfinite(x).all()
            or not ((probability > 0) & (probability < 1)).all()):
        raise ValueError("Expected aligned finite Out differences and baseline probabilities strictly between 0 and 1")
    return probability, logit(probability), x


def fit_offset(probability, out_difference, outcome):
    """Solve the unpenalized logistic score equation with the original log odds fixed."""
    _, offset, x = _offsets(probability, out_difference)
    y = np.asarray(outcome, dtype=float)
    if y.shape != x.shape or not np.isin(y, [0, 1]).all():
        raise ValueError("Offset fit requires aligned binary outcomes")
    informative = x != 0
    if not informative.any():
        raise ValueError("The offset coefficient is unidentified because all Out differences are zero")
    if np.dot(x, y - (x < 0)) <= 0 or np.dot(x, y - (x > 0)) >= 0:
        raise ValueError("The offset score equation has no finite optimum")
    bound = (np.max(np.abs(offset[informative])) + CLIP_LOGIT) / np.min(np.abs(x[informative]))
    return float(brentq(lambda beta: np.dot(x, y - expit(offset + beta * x)), -bound, bound))


def adjust_probability(probability, out_difference, coefficient):
    probability, offset, x = _offsets(probability, out_difference)
    change = coefficient * x
    return np.where(change == 0, probability, expit(offset + change))


def _check_scope(ledger, frame, name):
    matched = ledger.loc[ledger.cohort.eq(name)].merge(frame[IDENTITY], on=IDENTITY, how="outer",
                                                      validate="one_to_one", indicator=True)
    if matched.empty or not matched._merge.eq("both").all():
        raise ValueError(f"{name} enrollment does not account for exactly the frozen game IDs and dates")
    return matched.drop(columns="_merge")


def _check_previous_dates(ledger, fixtures, completed):
    candidates = ledger.loc[ledger.eligibility.eq("eligible"), IDENTITY].merge(
        fixtures[[*IDENTITY, "home_team_id", "away_team_id"]], on=IDENTITY, validate="one_to_one")
    prior_dates = (pd.to_datetime(candidates.game_date) - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    appearances = pd.concat([completed[["game_date", f"{side}_team_id"]].rename(
        columns={f"{side}_team_id": "team_id"}) for side in ("home", "away")], ignore_index=True)
    indexed = pd.MultiIndex.from_frame(appearances)
    for side in ("home", "away"):
        previous = pd.MultiIndex.from_arrays([prior_dates, candidates[f"{side}_team_id"]])
        if previous.isin(indexed).any():
            raise ValueError(f"Eligible {side} team played on the preceding NBA date")


def _digest(blob):
    return sha256(blob).hexdigest()


def _write_verified(path, data):
    """Continue an interrupted run if its already-published files are identical."""
    try:
        with path.open("xb") as stream:
            stream.write(data)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ValueError(f"Refusing to replace a different existing artifact at {path}")


def _write_csv(path, frame):
    data = frame.to_csv(index=False).encode()
    _write_verified(path, data)
    return _digest(data)


def _json(path, obj):
    _write_verified(path, (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode())


def _pilot_outcomes(reconciliation_dir, forecasts, year):
    report = json.loads((reconciliation_dir / "reconciliation.json").read_text())
    feeds = {}
    for name in ("schedule", "logs"):
        payload = (reconciliation_dir / f"{name}.json").read_bytes()
        if _digest(payload) != report["sources"][name]["sha256"]:
            raise ValueError(f"Reconciliation {name} payload changed")
        feeds[name] = json.loads(payload)
    inventory = fixture_inventory(feeds["schedule"], year)
    finals = inventory.loc[inventory.game_id.isin(forecasts.game_id) & inventory.status.eq(3) & ~inventory.postponed]
    official = verified_outcomes(finals, feeds["logs"], require_all=True)
    rebuilt = reconcile_games(forecasts, inventory, official)
    saved = _read_output(reconciliation_dir / "outcomes.csv")
    pd.testing.assert_frame_equal(rebuilt.reset_index(drop=True), saved.reset_index(drop=True), check_dtype=False)
    if len(saved) != len(forecasts) or not saved.resolution.eq("scored").all():
        raise ValueError("Pilot reconciliation must contain a final outcome for every locked game")
    return saved[["game_id", "home_win"]]


def _score(predictions, outcomes):
    scored = predictions.merge(outcomes, on=["cohort", "game_id"], how="left", validate="one_to_one", indicator=True)
    if not scored._merge.eq("both").all() or not scored.home_win.isin([0, 1]).all():
        raise ValueError("Expected one verified binary outcome per comparison game")
    scored = scored.drop(columns="_merge")
    eligible = scored.eligibility.eq("eligible")
    for arm in ("baseline", "adjusted"):
        scored.loc[eligible, [f"{arm}_{metric}" for metric in METRICS]] = probability_losses(
            scored.loc[eligible, "home_win"], scored.loc[eligible, f"{arm}_probability"])
    scored["baseline_minus_adjusted_log_loss"] = scored.baseline_log_loss - scored.adjusted_log_loss
    summary = scored.groupby("cohort", sort=False).agg(
        candidate_games=("game_id", "size"),
        paired_games=("baseline_minus_adjusted_log_loss", "count"),
        **{name: (name, "mean") for name in [*(f"{arm}_{metric}" for arm in ("baseline", "adjusted")
                                               for metric in METRICS), "baseline_minus_adjusted_log_loss"]},
    ).reset_index()
    summary["coverage"] = summary.paired_games / summary.candidate_games
    return scored, summary


def compare(output_dir, *, pilot_dir=PILOT_DIR, input_dir=OUTPUT, reconciliation_dir=None):
    reconciliation_dir = reconciliation_dir or pilot_dir / FINAL_RECONCILIATION
    out = output_dir.resolve()
    for anchor in (pilot_dir, input_dir, reconciliation_dir):
        protected = anchor.resolve()
        if out == protected or protected in out.parents or out in protected.parents:
            raise ValueError("The availability comparison needs a separate output directory")
    verification = verify_pilot_artifacts(pilot_dir, input_dir=input_dir)
    pilot = json.loads((pilot_dir / "pilot.json").read_text())
    forecasts = _read_output(pilot_dir / "forecasts.csv")
    if len(forecasts) != 4 or not forecasts.model.eq("logistic").all():
        raise ValueError("Expected the four original locked logistic forecasts")
    payload = (output_dir / "enrollment.csv").read_bytes()
    ledger = validate_enrollment(pd.read_csv(BytesIO(payload), dtype={"game_id": str}), pilot["forecast_utc"])

    historical, _, reference = reference_inputs(input_dir)
    reference = reference.loc[
        reference.model.eq("logistic") & reference.season_id.eq("22025")
        & reference.game_date.between("2026-01-01", "2026-04-12")]
    history = _read_output(pilot_dir / "available_current_history.csv")
    if len(history) != 333 or history.game_date.gt("2026-12-06").any() or not history.season_id.eq("22026").all():
        raise ValueError("The frozen replay history must contain the 333 completed 2026–27 games through December 6")
    train_ledger = _check_scope(ledger, reference, "train")
    replay_ledger = _check_scope(ledger, history, "replay")
    pilot_ledger = _check_scope(ledger, forecasts, "pilot")
    completed_columns = [*GAME_COLUMNS, *OUTCOME_COLUMNS, "neutral_site"]
    completed = pd.concat([historical[completed_columns], history[completed_columns]], ignore_index=True)
    _check_previous_dates(train_ledger, historical, completed)
    _check_previous_dates(replay_ledger, history, completed)
    if not replay_ledger.eligibility.eq("eligible").any():
        raise ValueError("The replay cohort must contain an eligible fixture")

    train = train_ledger.loc[train_ledger.eligibility.eq("eligible")].merge(
        reference[[*IDENTITY, "probability", "home_win", "fit_cutoff"]], on=IDENTITY, validate="one_to_one")
    if train.empty or not train.fit_cutoff.lt("2025-10-21").all():
        raise ValueError("Training needs eligible 2025–26 probabilities from the earlier-season-only fit")
    beta = fit_offset(train.probability, train.out_difference, train.home_win)
    model = load_model(pilot_dir / "logistic.joblib")
    if (model.fit_cutoff != pilot["fit_cutoff"] or model.train_count != pilot["training_games"]
            or model.configuration != pilot["configuration"]):
        raise ValueError("Saved replay model metadata differs from the locked pilot")
    strict_replay = replay_features(history[[*GAME_COLUMNS, "neutral_site"]], completed)
    strict_replay["baseline_probability"] = model.predict(strict_replay)
    predictions = pd.concat([
        replay_ledger.merge(strict_replay[[*IDENTITY, "baseline_probability"]], on=IDENTITY, validate="one_to_one"),
        pilot_ledger.merge(forecasts[[*IDENTITY, "probability"]].rename(columns={"probability": "baseline_probability"}),
                           on=IDENTITY, validate="one_to_one"),
    ], ignore_index=True)
    eligible = predictions.eligibility.eq("eligible")
    predictions.loc[eligible, "adjusted_probability"] = adjust_probability(
        predictions.loc[eligible, "baseline_probability"], predictions.loc[eligible, "out_difference"], beta)
    prediction_sha256 = _write_csv(output_dir / "paired_predictions.csv", predictions)
    _json(output_dir / "fit.json", {
        "coefficient": beta, "coefficient_term": "away Out count minus home Out count",
        "intercept_fitted": False, "label": "exploratory_retrospective_availability_comparison",
        "counts_by_cohort": {cohort: {"candidates": int(group.size), "eligible": int(group.eq("eligible").sum())}
                             for cohort, group in ledger.groupby("cohort").eligibility},
        "offset_fit_out_of_sample_logistic_model_cutoff": sorted(train.fit_cutoff.unique().tolist()),
        "offset_fit_last_game_date": train.game_date.max(), "replay_fit_cutoff": model.fit_cutoff,
        "eligible_training_game_ids": train.game_id.tolist(),
        "enrollment_sha256": _digest(payload), "paired_predictions_sha256": prediction_sha256,
        "pilot_manifest_sha256": verification["pilot_manifest_sha256"], "pilot_model_sha256": pilot["model_sha256"],
        "source_code_sha256": _digest(Path(__file__).read_bytes()),
    })

    pilot_results = _pilot_outcomes(reconciliation_dir, forecasts, pilot["season_start_year"])
    outcomes = pd.concat([history[["game_id", "home_win"]].assign(cohort="replay"),
                          pilot_results.assign(cohort="pilot")], ignore_index=True)
    per_game, summary = _score(predictions, outcomes)
    _write_csv(output_dir / "paired_game_scores.csv", per_game)
    _write_csv(output_dir / "summary.csv", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--pilot-dir", default=PILOT_DIR, type=Path)
    parser.add_argument("--input-dir", default=OUTPUT, type=Path)
    parser.add_argument("--reconciliation-dir", type=Path)
    args = parser.parse_args()
    print(compare(args.output_dir, pilot_dir=args.pilot_dir, input_dir=args.input_dir,
                  reconciliation_dir=args.reconciliation_dir).to_string(index=False))


if __name__ == "__main__":
    main()
