"""Post-hoc response to Claude review M1/M2/M4/S1; no models are refitted.

The paired P1/P4 contrast compares complete, differently trained procedures on
common games. It is not an isolated estimate of temporal contamination and does
not replace the predeclared H2 training-exchange estimand or decision.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from nba_study.inference import bootstrap_means, probability_losses


STATUS = "post_hoc_review_response"
SIGN = "P4 strict log loss minus P1 strict log loss; positive favors random P1"
MIXED = (
    "Conditional on fitted models; P1/P4 differ in training composition, size, "
    "permitted eras, and tuning. Common targets remove target-composition "
    "differences only; this is not the predeclared H2 estimand."
)


def read_table(path: Path, **kwargs) -> pd.DataFrame:
    return pd.read_csv(
        path, dtype={"game_id": str, "season_id": str},
        float_precision="round_trip", low_memory=False, **kwargs,
    )


def paired_games(p1: pd.DataFrame, p4: pd.DataFrame) -> pd.DataFrame:
    """Pair unique common IDs and reject disagreements about the target."""
    if p1.game_id.duplicated().any() or p4.game_id.duplicated().any():
        raise ValueError("Protocol inputs must have one prediction per game")
    paired = p1.merge(p4, on="game_id", how="inner", validate="one_to_one", suffixes=("_p1", "_p4"))
    for column in ("season_id", "game_date", "home_win"):
        if not paired[f"{column}_p1"].equals(paired[f"{column}_p4"]):
            raise ValueError(f"Paired protocols disagree on {column}")
        paired[column] = paired[f"{column}_p1"]
    if paired.empty:
        raise ValueError("Protocols have no common evaluation games")
    paired["loss_p1"] = probability_losses(paired.home_win, paired.probability_p1)[:, 0]
    paired["loss_p4"] = probability_losses(paired.home_win, paired.probability_p4)[:, 0]
    paired["difference"] = paired.loss_p4 - paired.loss_p1
    return paired.sort_values(["season_id", "game_date", "game_id"]).reset_index(drop=True)


def paired_row(frame: pd.DataFrame, scope: str, reps: int) -> dict:
    draws = bootstrap_means(
        frame[["season_id", "game_date"]], frame.difference.to_numpy(),
        reps=reps, method="blocks", block_days=14, seed=42,
    )[:, 0]
    if not np.isfinite(draws).all():
        raise ValueError("Paired block bootstrap produced non-finite estimates")
    low, high = np.quantile(draws, [.025, .975])
    return {
        "analysis_status": STATUS, "comparison": "exact_paired_P1_P4_strict_logistic",
        "scope": scope, "n_p1": len(frame), "n_p4": len(frame), "n_paired": len(frame),
        "p1_log_loss": frame.loss_p1.mean(), "p4_log_loss": frame.loss_p4.mean(),
        "estimate": frame.difference.mean(), "lower_95": low, "upper_95": high,
        "method": "frozen_within_season_circular_14_day_paired_bootstrap",
        "bootstrap_reps": reps, "seed": 42, "sign": SIGN,
        "estimand_notes": MIXED,
        "p1_training_count_min": frame.train_count_p1.min(),
        "p1_training_count_max": frame.train_count_p1.max(),
        "p4_training_count_min": frame.train_count_p4.min(),
        "p4_training_count_max": frame.train_count_p4.max(),
    }


def descriptive_row(p1: pd.DataFrame, p4: pd.DataFrame, scope: str) -> dict:
    loss1 = probability_losses(p1.home_win, p1.probability)[:, 0].mean()
    loss4 = probability_losses(p4.home_win, p4.probability)[:, 0].mean()
    return {
        "analysis_status": STATUS, "comparison": "unmatched_protocol_diagnostic",
        "scope": scope, "n_p1": len(p1), "n_p4": len(p4),
        "n_paired": len(set(p1.game_id) & set(p4.game_id)),
        "p1_log_loss": loss1, "p4_log_loss": loss4, "estimate": loss4 - loss1,
        "lower_95": np.nan, "upper_95": np.nan,
        "method": "descriptive_difference_of_means_no_paired_interval",
        "bootstrap_reps": 0, "seed": 42, "sign": SIGN,
        "estimand_notes": "Different test games, possibly different eras; " + MIXED,
    }


def season_t_intervals(source: Path) -> pd.DataFrame:
    """Treat the five observed season effects as units, a post-hoc sensitivity."""
    table = read_table(source / "hypothesis_sensitivity.csv")
    keep = table.query("block_days == 14 and weighting == 'per_game'")
    keep = keep.loc[keep.season_id.notna() & keep.hypothesis.isin(["H1", "H3"])]
    rows = []
    for hypothesis, group in keep.groupby("hypothesis"):
        if group.season_id.duplicated().any() or len(group) != 5:
            raise ValueError("H1/H3 need exactly one effect for each of five seasons")
        values = group.estimate.to_numpy()
        estimate = values.mean()
        se = values.std(ddof=1) / np.sqrt(len(values))
        for confidence in (.95, 1 - .05 / 3):
            critical = t.ppf((1 + confidence) / 2, df=len(values) - 1)
            rows.append({
                "analysis_status": STATUS, "hypothesis": hypothesis,
                "method": "equal_season_Student_t_sensitivity",
                "n_seasons": len(values), "df": len(values) - 1,
                "confidence": confidence, "estimate": estimate, "standard_error": se,
                "lower": estimate - critical * se, "upper": estimate + critical * se,
                "positive_seasons": int((values > 0).sum()),
                "season_ids": "|".join(group.season_id),
                "season_estimates": "|".join(format(value, ".17g") for value in values),
                "estimand_notes": "Mean of these five season effects; seasons are few and "
                "not guaranteed independent. This post-hoc sensitivity does not "
                "replace conditional game/date-block intervals or the original pre-result decision rule.",
            })
    return pd.DataFrame(rows)


def retrospective_draw_audit(source: Path) -> pd.DataFrame:
    """Count distinct selected training-ID sets, not just requested seed labels."""
    draws = read_table(source / "retrospective_draws.csv")
    splits = read_table(source / "splits_main.csv.gz")
    selected = splits.query("experiment == 'retrospective' and protocol == 'RETROSPECTIVE' and role == 'train'")
    signatures = {}
    for (season, seed), frame in selected.groupby(["season_id", "seed"]):
        ids = frame.game_id.sort_values()
        if ids.duplicated().any():
            raise ValueError("Retrospective training selection contains duplicate games")
        signatures[season, seed] = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    rows = []
    for season, group in draws.groupby("season_id"):
        hashes = [signatures[season, seed] for seed in group.seed]
        if group.seed.duplicated().any() or set(group.seed) != set(range(42, 52)):
            raise ValueError("Retrospective audit must retain seeds 42–51 once each")
        unique_estimates = group.estimate.nunique()
        rows.append({
            "analysis_status": STATUS, "season_id": season,
            "requested_seeds": len(group), "distinct_training_sets": len(set(hashes)),
            "distinct_loss_estimates": unique_estimates,
            "mean_estimate": group.estimate.mean(),
            "draw_estimate_sd": 0. if unique_estimates == 1 else group.estimate.std(ddof=1),
            "estimate_min": group.estimate.min(), "estimate_max": group.estimate.max(),
            "swap_count": group.swap_count.iloc[0], "train_count": group.train_count.iloc[0],
            "swapped_fraction": group.swapped_fraction.iloc[0],
            "selection_is_deterministic": len(set(hashes)) == 1,
            "estimand_notes": "Whole target season excluded; exchange uses adjacent seasons. "
            "Identical selected ID sets are one realized training design, not ten independent draws.",
        })
    return pd.DataFrame(rows)


def dm_estimand_audit(source: Path) -> pd.DataFrame:
    """Expose the two weighting targets already present in the frozen DM table."""
    table = read_table(source / "dm.csv")
    table = table.rename(columns={
        "lower_95": "game_weighted_lower_95",
        "upper_95": "game_weighted_upper_95",
        "p_value": "date_weighted_dm_p_value",
    })
    table["analysis_status"] = STATUS
    table["date_minus_game_weighted_effect"] = table.date_weighted_effect - table.game_weighted_effect
    table["sign"] = "First named model loss minus second named model loss; negative favors first"
    table["estimand_notes"] = (
        "Existing bootstrap interval is game-weighted. Existing DM-style statistic "
        "and p-value test the mean of daily mean losses, with calendar-time variance. "
        "Both are supplementary; they are different weighting targets. No test rerun."
    )
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("artifacts/draft-v1"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/revision-checks"))
    parser.add_argument("--bootstrap-reps", type=int, default=6000)
    args = parser.parse_args()
    if args.bootstrap_reps < 1:
        raise ValueError("bootstrap-reps must be positive")
    columns = ["game_id", "season_id", "game_date", "home_win", "experiment", "protocol", "recipe", "model", "seed", "probability", "train_count"]
    data = pd.concat([read_table(args.source / f"predictions_{phase}.csv.gz", usecols=columns) for phase in ("main", "final")], ignore_index=True)
    strict = data.query("experiment == 'protocol' and recipe == 'strict' and model == 'logistic'")
    p1 = strict.query("protocol == 'P1'").copy()
    p4 = strict.query("protocol == 'P4'").copy()
    recent = p1.loc[p1.season_id.isin(p4.season_id)]
    pair = paired_games(recent, p4)
    if set(pair.game_id) != set(recent.game_id):
        raise ValueError("Some recent P1 target games lack P4 predictions")
    rows = [
        descriptive_row(p1, p4, "P1_all_12_seasons_vs_P4_five_recent_seasons"),
        descriptive_row(recent, p4, "both_2021_22_to_2025_26_different_test_games"),
        paired_row(pair, "all_five_recent_seasons_identical_games", args.bootstrap_reps),
    ]
    for season, frame in pair.groupby("season_id"):
        rows.append(paired_row(frame, season, args.bootstrap_reps))
        rows.append(descriptive_row(recent.loc[recent.season_id == season], p4.loc[p4.season_id == season], season))
    paired = pd.DataFrame(rows)
    intervals = season_t_intervals(args.source)
    draw_audit = retrospective_draw_audit(args.source)
    dm_audit = dm_estimand_audit(args.source)
    args.output.mkdir(parents=True, exist_ok=True)
    paired.to_csv(args.output / "paired_protocol_checks.csv", index=False)
    intervals.to_csv(args.output / "season_t_intervals.csv", index=False)
    draw_audit.to_csv(args.output / "retrospective_draw_checks.csv", index=False)
    dm_audit.to_csv(args.output / "paired_protocol_dm_estimands.csv", index=False)
    print(paired.loc[paired.scope.str.startswith(("P1_all", "both_", "all_five")), ["comparison", "scope", "n_p1", "n_p4", "n_paired", "p1_log_loss", "p4_log_loss", "estimate", "lower_95", "upper_95"]].to_string(index=False))
    print(intervals[["hypothesis", "confidence", "estimate", "lower", "upper"]].to_string(index=False))
    print(draw_audit[["season_id", "requested_seeds", "distinct_training_sets", "distinct_loss_estimates", "swapped_fraction"]].to_string(index=False))


if __name__ == "__main__":
    main()
