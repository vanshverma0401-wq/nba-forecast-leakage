#!/usr/bin/env python3
"""Review/export saved timing losses on common games; no fitting or resampling.

The original H1 reference has different target enrollment AND training fits.
It is shown only beside logistic/prior-two/full, with its own sample and interval.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from nba_study.inference import CLIP, probability_losses
from nba_study.timing_report import MODELS, PRIORS, RECIPES


ROOT = Path(__file__).resolve().parents[1]
KEY = ["season_id", "game_id", "game_date"]
LABELS = {
    "strict": ("Pregame reference", "Earlier team results only", "Pregame"),
    "stale": ("Latest earlier result omitted", "Earlier team results except the most recent", "Stale aggregate"),
    "target": ("Target result included", "Earlier team results plus target result", "Target leakage"),
    "later_1": ("One selected later result", "Earlier results plus one fixed seeded selection from each team's next five games; target excluded", "Look-ahead"),
    "later_3": ("Next three later results", "Earlier results plus each team's next three games; target excluded", "Look-ahead"),
    "later_5": ("Next five later results", "Earlier results plus each team's next five games; target excluded", "Look-ahead"),
    "full": ("Full-season results", "All earlier, target and later team results in the season", "Full-season leakage"),
}


def read(path, **kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The 'float_precision' argument is deprecated.*", category=Warning)
        return pd.read_csv(path, dtype={"game_id": str, "season_id": str}, float_precision="round_trip", **kwargs)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def same_number(actual, expected, label, *, tolerance=1e-12):
    difference = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
    if not np.isfinite(difference) or difference > tolerance:
        raise ValueError(f"{label} does not reconcile; maximum difference {difference}")
    return difference


def build(root, destination):
    timing = root / "artifacts/followups/2026-12-07-timing"
    draft = root / "artifacts/draft-v1"
    inputs = {name: timing / name for name in ("timing_predictions.csv.gz", "timing_scores.csv", "timing_gains.csv",
                                              "timing_eligibility.csv", "timing_run.json")}
    inputs.update({f"original_{name}": draft / name for name in
                   ("hypotheses.csv", "predictions_main.csv.gz", "predictions_final.csv.gz")})
    inputs.update({f"code_{name}": root / "src/nba_study" / name for name in
                   ("inference.py", "timing.py", "timing_report.py")})
    before = {name: digest(path) for name, path in inputs.items()}
    run = json.loads(inputs["timing_run.json"].read_text())
    if (before["code_timing.py"] != run["runner_sha256"]
            or before["code_timing_report.py"] != run["report_sha256"]):
        raise ValueError("Timing runner/report source does not match the saved run record")
    predictions = read(inputs["timing_predictions.csv.gz"])
    scores, gains = read(inputs["timing_scores.csv"]), read(inputs["timing_gains.csv"])
    scores = scores.loc[scores.season_id.eq("all") & scores.phase.eq("all")]
    gains = gains.loc[gains.season_id.eq("all") & gains.phase.eq("all") & gains.metric.eq("log_loss")]
    if len(predictions) != 238644 or len(scores) != 42 or len(gains) != 36:
        raise ValueError("Unexpected timing prediction or pooled summary count")
    if predictions.duplicated([*KEY, "model", "prior", "recipe"]).any():
        raise ValueError("Duplicate timing forecast keys")
    if set(predictions.model) != set(MODELS) or set(predictions.prior) != set(PRIORS) or set(predictions.recipe) != set(RECIPES):
        raise ValueError("Unexpected timing model, prior or recipe")
    reference = predictions.loc[(predictions.model == "logistic") & (predictions.prior == 2)
                                & (predictions.recipe == "strict")].sort_values(KEY).reset_index(drop=True)
    if len(reference) != 5682 or reference.game_id.nunique() != 5682:
        raise ValueError("Timing reference must contain exactly 5,682 unique games")
    identity = reference[[*KEY, "home_win", "phase"]]
    paired = {}
    max_saved_score_difference, max_saved_gain_difference, max_independent_loss_difference = 0., 0., 0.
    for (model, prior, recipe), group in predictions.groupby(["model", "prior", "recipe"]):
        group = group.sort_values(KEY).reset_index(drop=True)
        if not group[[*KEY, "home_win", "phase"]].equals(identity):
            raise ValueError(f"Timing IDs, dates, outcomes or phases disagree for {(model, prior, recipe)}")
        loss = probability_losses(group.home_win, group.probability)
        q = np.clip(group.probability.to_numpy(), CLIP, 1 - CLIP)
        independent = np.where(group.home_win.to_numpy() == 1, -np.log(q), -np.log(1 - q))
        max_independent_loss_difference = max(max_independent_loss_difference,
            same_number(loss[:, 0], independent, "Independent natural-log loss formula"))
        paired[model, int(prior), recipe] = loss
    if len(paired) != 42:
        raise ValueError("The full 42-arm timing Cartesian product is required")
    fits = predictions.groupby(["season_id", "model"])[["train_count", "fit_cutoff", "configuration"]].nunique()
    if not fits.eq(1).all().all():
        raise ValueError("Timing recipes/priors do not share each fold's training count, cutoff and selected configuration")

    # Independently recover the original, larger H1 target set and paired gain.
    original = []
    columns = [*KEY, "home_win", "experiment", "protocol", "recipe", "model", "probability"]
    for stage in ("main", "final"):
        frame = read(inputs[f"original_predictions_{stage}.csv.gz"], usecols=columns)
        original.append(frame.loc[(frame.experiment == "factorial") & (frame.protocol == "P4")
                                  & (frame.model == "logistic") & frame.recipe.isin(["strict", "full"])])
    original = pd.concat(original, ignore_index=True)
    original_arms = [original.loc[original.recipe.eq(recipe)].sort_values(KEY).reset_index(drop=True)
                     for recipe in ("strict", "full")]
    if len(original_arms[0]) != 6150 or not original_arms[0][[*KEY, "home_win"]].equals(original_arms[1][[*KEY, "home_win"]]):
        raise ValueError("Original H1 must have 6,150 matched strict/full games")
    original_identity = original_arms[0].set_index("game_id")[["season_id", "game_date", "home_win"]]
    if not original_identity.loc[reference.game_id].reset_index().equals(reference[["game_id", "season_id", "game_date", "home_win"]]):
        raise ValueError("Timing common cohort is not an outcome/date-consistent subset of original H1")
    original_loss = [probability_losses(arm.home_win, arm.probability)[:, 0] for arm in original_arms]
    original_gain = float((original_loss[0] - original_loss[1]).mean())
    headline = read(inputs["original_hypotheses.csv"]).set_index("hypothesis").loc["H1"]
    same_number(original_gain, headline.estimate, "Original H1 paired gain")
    if int(headline.n_games) != 6150:
        raise ValueError("Original H1 headline has the wrong sample size")

    records = []
    for prior in PRIORS:
        for model in MODELS:
            baseline = paired[model, prior, "strict"][:, 0]
            for recipe in RECIPES:
                values = paired[model, prior, recipe]
                means = values.mean(axis=0)
                gain = float((baseline - values[:, 0]).mean())
                saved = scores.loc[(scores.model == model) & (scores.prior == prior) & (scores.recipe == recipe)]
                if len(saved) != 1 or int(saved.n_games.iloc[0]) != 5682:
                    raise ValueError("Timing score row is missing, duplicated or has an unmatched denominator")
                max_saved_score_difference = max(max_saved_score_difference,
                    same_number(means, saved[["log_loss", "brier", "accuracy"]].iloc[0].to_numpy(), "Saved timing scores"))
                interval = gains.loc[(gains.model == model) & (gains.prior == prior) & (gains.recipe == recipe)]
                if recipe != "strict":
                    if len(interval) != 1 or int(interval.n_games.iloc[0]) != 5682:
                        raise ValueError("Saved gain interval is missing, duplicated or has an unmatched denominator")
                    interval = interval.iloc[0]
                    max_saved_gain_difference = max(max_saved_gain_difference,
                        same_number(gain, interval.estimate, "Saved paired timing gain"))
                label, aggregation, status = LABELS[recipe]
                row = {"cohort": "Timing common eligible games", "test_seasons": "2021-22 through 2025-26",
                       "unique_games": 5682, "model": model,
                       "model_label": "Logistic regression" if model == "logistic" else "Histogram gradient boosting",
                       "neutral_prior_games": prior,
                       "prior_role": "Main timing specification" if prior == 2 else "Prior sensitivity",
                       "recipe": recipe, "recipe_label": label, "aggregate_results_used": aggregation,
                       "information_status": status, "log_loss_nats_per_game": float(means[0]),
                       "gain_vs_same_prior_pregame_nats_per_game": gain,
                       "gain_95pct_lower_nats_per_game": None if recipe == "strict" else float(interval.lower_95),
                       "gain_95pct_upper_nats_per_game": None if recipe == "strict" else float(interval.upper_95),
                       "gain_interval_status": "Not estimated; algebraic self-reference" if recipe == "strict" else "Saved ordinary 95% paired fixed-prediction interval",
                       "gain_bootstrap_replicates": None if recipe == "strict" else 1000,
                       "gain_bootstrap_block_days": None if recipe == "strict" else 14,
                       "gain_positive_means": "Lower loss than the same-model same-prior pregame fit",
                       "original_H1_reference_cohort": None, "original_H1_reference_games": None,
                       "original_H1_gain_nats_per_game": None, "original_H1_adjusted_98_333pct_lower": None,
                       "original_H1_adjusted_98_333pct_upper": None, "original_H1_reference_note": None}
                if model == "logistic" and prior == 2 and recipe == "full":
                    row.update({"original_H1_reference_cohort": "Original forward factorial; different enrollment and training fits",
                                "original_H1_reference_games": 6150, "original_H1_gain_nats_per_game": float(headline.estimate),
                                "original_H1_adjusted_98_333pct_lower": float(headline.lower_adjusted),
                                "original_H1_adjusted_98_333pct_upper": float(headline.upper_adjusted),
                                "original_H1_reference_note": "Separate original H1 headline, not the estimate or interval for these 5682 games; do not subtract as a paired cohort effect"})
                records.append(row)
    table = pd.DataFrame(records)
    for column in ("gain_bootstrap_replicates", "gain_bootstrap_block_days", "original_H1_reference_games"):
        table[column] = table[column].astype("Int64")
    eligibility = read(inputs["timing_eligibility.csv"])
    pooled = eligibility.loc[eligibility.season_id.eq("all")].iloc[0]
    if int(pooled.eligible_games) != 5682 or int(pooled.reference_games) != 6150 or int(pooled.excluded_games) != 468:
        raise ValueError("Timing eligibility reference does not reconcile")
    after = {name: digest(path) for name, path in inputs.items()}
    if before != after:
        raise ValueError("A controlling source changed during verification")
    csv = table.to_csv(index=False, lineterminator="\n").encode()
    notes = {
        "status": "All 42 arms paired and reconciled to saved scores and intervals",
        "analysis_type": "Descriptive export of existing frozen fits; no models, resampling or hypothesis tests added",
        "unit": "Natural-log loss in nats per game; clipping probabilities to [1e-6, 1-1e-6] matches the locked loss function",
        "gain_definition": "Per-game loss of same-model same-prior strict arm minus per-game loss of recipe, averaged over exactly the same 5,682 games; positive means lower recipe loss",
        "timing_prediction_rows": len(predictions), "table_rows": len(table), "unique_common_games": 5682,
        "models": list(MODELS), "neutral_prior_games": list(PRIORS), "recipes": list(RECIPES),
        "neutral_prior_definition": "prior/2 pseudo-wins and zero total pseudo-margin over prior pseudo-games",
        "common_game_identity_sha256": sha256(identity.to_csv(index=False, lineterminator="\n").encode()).hexdigest(),
        "games_by_test_season": reference.groupby("season_id").size().to_dict(),
        "id_date_outcome_phase_checks": "All 42 arms match exactly; each group has 5,682 unique game IDs",
        "same_fold_training_and_configuration_check": "One count/cutoff/configuration per model and season across every recipe and prior",
        "maximum_score_difference_from_saved": max_saved_score_difference,
        "maximum_paired_gain_difference_from_saved": max_saved_gain_difference,
        "maximum_loss_difference_from_independent_formula": max_independent_loss_difference,
        "timing_intervals": {"source": "timing_gains.csv pooled all/all log_loss rows", "confidence": .95,
                             "method": "Within-season circular 14-day blocks, game-weighted fixed-prediction contrasts",
                             "saved_replicates": 1000, "new_resamples": 0,
                             "strict_reference": "Gain is exactly zero; no interval was saved, so interval cells remain blank"},
        "original_H1_reference": {"cohort_games": 6150, "gain_nats_per_game": float(headline.estimate),
                                  "recomputed_gain_nats_per_game": original_gain,
                                  "adjusted_confidence": 1 - .05 / 3,
                                  "adjusted_lower": float(headline.lower_adjusted), "adjusted_upper": float(headline.upper_adjusted),
                                  "ordinary_95_lower": float(headline.lower_95), "ordinary_95_upper": float(headline.upper_95),
                                  "common_subset_games": 5682, "original_games_not_in_timing_cohort": 468,
                                  "important_difference": "The timing analysis also restricts training rows to common eligibility; it is not just original H1 filtered to fewer test games"},
        "caveats": ["Every recipe/model/prior arm is refitted; this is not a test-feature-only intervention.",
                    "Only season win-rate/margin aggregates change; Elo, recent form and schedule features retain their original strict histories.",
                    "stale omits the most recent earlier result from those two aggregates only.",
                    "later_1 is a fixed seeded choice among each team's next five games; it need not be the immediate next game.",
                    "later_3 and later_5 refer to later team games, not calendar days, and exclude the target.",
                    "Priors are neutral pseudo-game strengths, not rolling-history windows.",
                    "Saved intervals condition on the fitted forecasts and observed seasons; they do not include refitting or new-season uncertainty.",
                    "These recipes are distinct information interventions, not a monotonic severity scale."],
        "source_sha256": before, "output_csv_sha256": sha256(csv).hexdigest(),
        "generator_sha256": digest(Path(__file__)),
    }
    destination.mkdir(parents=True, exist_ok=True)
    outputs = {"mistake-size-common-games.csv": csv,
               "mistake_size_verification.json": (json.dumps(notes, indent=2, sort_keys=True) + "\n").encode()}
    for name, payload in outputs.items():
        path = destination / name
        if path.exists() and path.read_bytes() != payload:
            raise ValueError(f"Refusing to replace a different verified export: {path}")
    for name, payload in outputs.items():
        (destination / name).write_bytes(payload)
    return table, notes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/revision-checks/final-release-diagnostics")
    args = parser.parse_args()
    table, notes = build(args.root.resolve(), args.output.resolve())
    print(table.loc[table.neutral_prior_games.eq(2), ["model", "recipe", "log_loss_nats_per_game",
                     "gain_vs_same_prior_pregame_nats_per_game", "gain_95pct_lower_nats_per_game",
                     "gain_95pct_upper_nats_per_game"]].to_string(index=False))
    print(f"Verified {len(table)} rows on 5,682 common games; CSV SHA256 {notes['output_csv_sha256']}")


if __name__ == "__main__":
    main()
