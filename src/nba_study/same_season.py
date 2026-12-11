"""Exploratory within-season training audit, separate from frozen V1 modules.

Only C's training features omit held-out target outcomes. All fitting arms see
the original, identical, pregame target matrix. The mask retains fixture dates
but removes outcome updates, so form uses the last ten unmasked outcomes and
season denominators count observed, unmasked outcomes. Elo is replayed globally.
"""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from .experiments import FORWARD_SEASONS, SEED, _records, fit_predict
from .features import SCHEDULE_FEATURES, STRICT_FEATURES, _season_start, build_features
from .inference import bootstrap_means, probability_losses


DESIGN_COMMIT = "0b12c24"
MASKED_COLUMNS = ["elo_diff", "elo_probability", "recent_win_rate_diff",
                  "season_win_rate_diff", "season_margin_diff"]


@dataclass(frozen=True)
class SameSeasonSplit:
    season_id: str
    past: np.ndarray
    retrospective: np.ndarray
    target: np.ndarray
    removed: np.ndarray
    added: np.ndarray
    swap_count: int
    seed: int


def build_masked_features(games: pd.DataFrame, masked_game_ids, *, form_window=10) -> pd.DataFrame:
    """Rebuild strict training histories while skipping named outcome updates.

    Canonical scores and labels are retained, so training labels are unchanged.
    This frame is for training rows only; use the original pregame target frame
    for all evaluation arms. Intentionally leaky aggregate columns are removed.
    Calling the original builder first preserves its validation and schedules.
    """
    frame = build_features(games, form_window=form_window)
    masked = {str(value) for value in masked_game_ids}
    missing = masked - set(frame.game_id.astype(str))
    if missing:
        raise ValueError(f"Unknown masked game IDs: {sorted(missing)}")
    histories = defaultdict(lambda: {"wins": [], "margin": 0.})
    ratings = defaultdict(lambda: 1500.)
    previous_year = None
    values = []
    for row in frame.to_dict("records"):
        season = str(row["season_id"])
        year = _season_start(season)
        if previous_year is not None and year != previous_year:
            carryover = .75 ** (year - previous_year)
            for team in ratings:
                ratings[team] = 1500 + carryover * (ratings[team] - 1500)
        previous_year = year
        home, away = str(row["home_team_id"]), str(row["away_team_id"])
        home_history, away_history = histories[season, home], histories[season, away]
        aggregates = {}
        for side, history in (("home", home_history), ("away", away_history)):
            wins = history["wins"]
            recent = wins[-form_window:]
            aggregates[side] = {
                "recent_win_rate": sum(recent) / len(recent) if recent else .5,
                "season_win_rate": (sum(wins) + 1) / (len(wins) + 2),
                "season_margin": history["margin"] / (len(wins) + 2),
            }
        result = {f"{name}_diff": aggregates["home"][name] - aggregates["away"][name]
                  for name in ("recent_win_rate", "season_win_rate", "season_margin")}
        result["elo_diff"] = ratings[home] - ratings[away]
        advantage = 0 if row["neutral_site"] else 65
        probability = 1 / (1 + 10 ** (-(result["elo_diff"] + advantage) / 400))
        result["elo_probability"] = probability
        values.append(result)
        if str(row["game_id"]) in masked:
            continue
        won = int(row["home_win"])
        margin = float(row["home_points"]) - float(row["away_points"])
        change = 20 * (won - probability)
        ratings[home] += change
        ratings[away] -= change
        for history, outcome, score_margin in ((home_history, won, margin), (away_history, 1 - won, -margin)):
            history["wins"].append(outcome)
            history["margin"] += score_margin
    for column in MASKED_COLUMNS:
        frame[column] = [record[column] for record in values]
    return frame.drop(columns=[column for column in frame if column.startswith("leaky_")])


def select_same_season_split(features, season_id) -> SameSeasonSplit:
    """Hold out the middle fifth of distinct dates and exchange up to 246 rows."""
    season_id = str(season_id)
    season = features.season_id.astype(str)
    dates = pd.to_datetime(features.game_date).dt.normalize()
    distinct = np.sort(dates[season == season_id].unique())
    if len(distinct) < 5:
        raise ValueError(f"Need at least five distinct dates in {season_id}")
    middle = np.array_split(distinct, 5)[2]
    first, last = pd.Timestamp(middle[0]), pd.Timestamp(middle[-1])
    target = np.flatnonzero((season == season_id) & dates.between(first, last))
    past = np.flatnonzero(dates < first)
    later = np.flatnonzero((season == season_id) & (dates > last))
    count = min(246, len(past), len(later))
    if not count:
        raise ValueError(f"No eligible training exchange for {season_id}")
    seed = SEED + _season_start(season_id)
    rng = np.random.default_rng(seed)
    removed = np.sort(rng.choice(past, count, replace=False))
    added = np.sort(rng.choice(later, count, replace=False))
    retrospective = np.sort(np.concatenate([np.setdiff1d(past, removed), added]))
    return SameSeasonSplit(season_id, past, retrospective, target, removed, added, count, seed)


def write_enrollment(features, enrollment, output_dir, *, design_commit=DESIGN_COMMIT):
    """Persist actual row assignments before any model is fitted."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records, origins = [], []
    for season, split in enrollment.items():
        for protocol, train in (("A_PAST", split.past), ("B_RETROSPECTIVE", split.retrospective),
                                ("C_MASKED", split.retrospective)):
            for role, indices in (("train", train), ("test", split.target)):
                part = features.iloc[indices][["game_id", "season_id", "game_date", "home_win"]].copy()
                part["protocol"], part["role"], part["target_season"] = protocol, role, season
                part["seed"], part["design_commit"] = split.seed, design_commit
                records.append(part)
        for role, indices in (("removed", split.removed), ("added", split.added)):
            part = features.iloc[indices][["game_id", "season_id", "game_date", "home_win"]].copy()
            part["protocol"], part["role"], part["target_season"] = "B_RETROSPECTIVE", role, season
            part["seed"], part["design_commit"] = split.seed, design_commit
            records.append(part)
        origins.append({"season_id": season, "seed": split.seed, "swap_count": split.swap_count,
                        "target_games": len(split.target), "train_games": len(split.past)})
    path = output_dir / "enrollment.csv.gz"
    pd.concat(records, ignore_index=True).to_csv(path, index=False)
    metadata = {"design_commit": design_commit, "enrolled_at_utc": datetime.now(timezone.utc).isoformat(),
                "status": "row_assignments_recorded_before_fitting", "origins": origins,
                "enrollment_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (output_dir / "enrollment.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")


def _same(left, right):
    return bool(np.allclose(left.to_numpy(dtype=float), right.to_numpy(dtype=float),
                            equal_nan=True, atol=1e-10, rtol=1e-10))


def _aligned_features(games, features):
    source = games.copy()
    source["game_id"] = source.game_id.astype(str)
    frame = features.copy().reset_index(drop=True)
    frame["game_id"] = frame.game_id.astype(str)
    frame["season_id"] = frame.season_id.astype(str)
    if source.game_id.duplicated().any() or frame.game_id.duplicated().any():
        raise ValueError("Same-season audit requires unique game IDs")
    if set(source.game_id) != set(frame.game_id):
        raise ValueError("Canonical and frozen feature game IDs differ")
    rebuilt = build_features(source).set_index("game_id").loc[frame.game_id].reset_index()
    if not _same(rebuilt[STRICT_FEATURES], frame[STRICT_FEATURES]):
        raise ValueError("Canonical ledger does not reproduce frozen strict features")
    return source, frame


def run_same_season(games, features, configurations, *, seasons=FORWARD_SEASONS,
                    models=("logistic", "boosted"), design_commit=DESIGN_COMMIT, enrollment=None):
    """Fit A/B/C only after ledger parity and per-origin intervention checks pass.

    ``configurations[(season_id, model)]`` must be the already selected original
    earlier-season strict configuration. This function performs no new tuning.
    """
    games, frame = _aligned_features(games, features)
    predictions, manifests, checks = [], [], []
    for season in seasons:
        split = enrollment[str(season)] if enrollment is not None else select_same_season_split(frame, season)
        target = frame.iloc[split.target].copy()
        target_ids = set(target.game_id)
        masked = build_masked_features(games, target_ids).set_index("game_id").loc[frame.game_id].reset_index()
        training = {
            "A_PAST": frame.iloc[split.past].copy(),
            "B_RETROSPECTIVE": frame.iloc[split.retrospective].copy(),
            "C_MASKED": masked.iloc[split.retrospective].copy(),
        }
        b, c = training["B_RETROSPECTIVE"], training["C_MASKED"]
        if b.game_id.tolist() != c.game_id.tolist() or not np.array_equal(b.home_win, c.home_win):
            raise ValueError("Masked/unmasked training IDs or labels disagree")
        if len(training["A_PAST"]) != len(b) or target_ids & set(b.game_id):
            raise ValueError("Training counts differ or target IDs entered training")
        schedules = [*SCHEDULE_FEATURES, "home_history_missing", "away_history_missing", "neutral_site"]
        if not _same(b[schedules], c[schedules]):
            raise ValueError("Outcome masking changed fixture/schedule features")

        changed = games.copy()
        keep = changed.game_id.isin(target_ids)
        changed.loc[keep, ["home_points", "away_points"]] = changed.loc[keep, ["away_points", "home_points"]].to_numpy()
        changed.loc[keep, "home_win"] = 1 - changed.loc[keep, "home_win"]
        mutated_masked = build_masked_features(changed, target_ids).set_index("game_id").loc[frame.game_id].reset_index()
        invariant = _same(masked[STRICT_FEATURES], mutated_masked[STRICT_FEATURES])
        if not invariant:
            raise ValueError("Target outcome mutation reaches masked strict features")
        mutated_ordinary = build_features(changed).set_index("game_id").loc[frame.game_id].reset_index()
        different = ~np.isclose(b[STRICT_FEATURES].to_numpy(dtype=float),
                                mutated_ordinary.iloc[split.retrospective][STRICT_FEATURES].to_numpy(dtype=float),
                                equal_nan=True, atol=1e-10, rtol=1e-10)
        feedback_rows = int(different.any(axis=1).sum())
        fixed_target = target[STRICT_FEATURES].copy(deep=True)
        for protocol, train in training.items():
            for model in models:
                key = (str(season), model)
                if key not in configurations:
                    raise ValueError(f"Original strict configuration missing for {key}")
                probability, metadata = fit_predict(train, target, model, STRICT_FEATURES, configurations[key])
                metadata.update({"design_commit": design_commit, "target_block_first": target.game_date.min(),
                                 "target_block_last": target.game_date.max(), "planned_swap_count": split.swap_count,
                                 "masked_outcome_count": len(target_ids) if protocol == "C_MASKED" else 0,
                                 "configuration_source": "original_earlier_season_strict"})
                predictions.append(_records(target, probability, metadata, experiment="same_season", protocol=protocol,
                                            recipe="masked_training" if protocol == "C_MASKED" else "strict",
                                            model=model, seed=split.seed,
                                            swap_count=0 if protocol == "A_PAST" else split.swap_count))
            if not fixed_target.equals(target[STRICT_FEATURES]):
                raise ValueError("Target features changed across fitting arms")
            for role, selected in (("train", train), ("test", target)):
                manifest = selected[["game_id", "season_id", "game_date", "home_win"]].copy()
                manifest["protocol"], manifest["role"], manifest["target_season"] = protocol, role, season
                manifest["seed"], manifest["design_commit"] = split.seed, design_commit
                manifests.append(manifest)
        checks.append({"season_id": season, "target_games": len(target), "train_games": len(b),
                       "swap_count": split.swap_count, "seed": split.seed,
                       "masked_mutation_invariant": invariant, "ordinary_feedback_rows": feedback_rows,
                       "ordinary_feedback_columns": json.dumps([column for column, has_change in
                                                                 zip(STRICT_FEATURES, different.any(axis=0)) if has_change]),
                       "matched_training_ids": True, "matched_training_labels": True,
                       "schedule_features_unchanged": True, "target_features_identical": True,
                       "canonical_frozen_feature_parity": True, "design_commit": design_commit})
    return pd.concat(predictions, ignore_index=True), pd.concat(manifests, ignore_index=True), pd.DataFrame(checks)


def summarize_same_season(predictions, *, reps=6000):
    """Ordinary paired 14-day intervals; exploratory contrasts, no H2 relabeling."""
    frame = predictions.copy()
    frame["log_loss"] = probability_losses(frame.home_win, frame.probability)[:, 0]
    keys = ["season_id", "game_id", "game_date"]
    summaries, scores = [], []
    for model, group in frame.groupby("model"):
        wide = group.pivot(index=keys, columns="protocol", values="log_loss").sort_index()
        if wide.isna().any().any() or set(wide.columns) != {"A_PAST", "B_RETROSPECTIVE", "C_MASKED"}:
            raise ValueError("All three audit arms must score the identical games")
        context = wide.index.to_frame(index=False)
        contrasts = {
            "retrospective_total_gain": wide.A_PAST.to_numpy() - wide.B_RETROSPECTIVE.to_numpy(),
            "unmasked_feedback_gain": wide.C_MASKED.to_numpy() - wide.B_RETROSPECTIVE.to_numpy(),
            "masked_retrospective_gain": wide.A_PAST.to_numpy() - wide.C_MASKED.to_numpy(),
        }
        for season in ["all", *sorted(context.season_id.unique())]:
            keep = np.ones(len(context), dtype=bool) if season == "all" else context.season_id.to_numpy() == season
            values = np.column_stack([value[keep] for value in contrasts.values()])
            samples = bootstrap_means(context.loc[keep], values, reps=reps, method="blocks", block_days=14)
            intervals = np.quantile(samples, [.025, .975], axis=0)
            for index, name in enumerate(contrasts):
                summaries.append({"model": model, "season_id": season, "contrast": name,
                                  "n_games": int(keep.sum()), "estimate": values[:, index].mean(),
                                  "lower_95": intervals[0, index], "upper_95": intervals[1, index],
                                  "bootstrap_reps": reps, "block_days": 14,
                                  "design_commit": str(group.design_commit.iloc[0])})
        for (protocol, season), subset in group.groupby(["protocol", "season_id"]):
            losses = probability_losses(subset.home_win, subset.probability).mean(axis=0)
            scores.append({"model": model, "protocol": protocol, "season_id": season,
                           "n_games": len(subset), "log_loss": losses[0], "brier": losses[1], "accuracy": losses[2]})
    return pd.DataFrame(summaries), pd.DataFrame(scores)


def _configurations(paths):
    result = {}
    columns = ["experiment", "protocol", "recipe", "model", "season_id", "configuration"]
    for path in paths:
        frame = pd.read_csv(path, usecols=columns, dtype={"season_id": str})
        selected = frame.loc[(frame.experiment == "protocol") & (frame.protocol == "P4")
                             & (frame.recipe == "strict") & frame.model.isin(["logistic", "boosted"])]
        for (season, model), group in selected.groupby(["season_id", "model"]):
            unique = group.configuration.dropna().unique()
            if len(unique) != 1:
                raise ValueError(f"Expected one original strict configuration for {(season, model)}")
            configuration = json.loads(unique[0])
            if (season, model) in result and result[season, model] != configuration:
                raise ValueError("Original configuration files disagree")
            result[season, model] = configuration
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("artifacts/draft-v1"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/followups/2026-12-07-same-season"))
    parser.add_argument("--design-commit", default=DESIGN_COMMIT)
    parser.add_argument("--reps", type=int, default=6000)
    args = parser.parse_args(argv)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Output directory must be absent or empty; preserve previous runs")
    from .draft import _read_output, _verify_freeze

    _verify_freeze(args.input_dir)
    games_path, features_path = args.input_dir / "games.csv.gz", args.input_dir / "features.csv.gz"
    games, features = _read_output(games_path), _read_output(features_path)
    paths = [args.input_dir / "predictions_main.csv.gz", args.input_dir / "predictions_final.csv.gz"]
    configurations = _configurations(paths)
    enrollment = {season: select_same_season_split(features, season) for season in FORWARD_SEASONS}
    write_enrollment(features, enrollment, args.output_dir, design_commit=args.design_commit)
    predictions, manifests, checks = run_same_season(games, features, configurations,
                                                   design_commit=args.design_commit, enrollment=enrollment)
    summary, scores = summarize_same_season(predictions, reps=args.reps)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in (("predictions.csv.gz", predictions), ("split_manifest.csv.gz", manifests),
                        ("verification.csv", checks), ("summary.csv", summary), ("forecast_scores.csv", scores)):
        frame.to_csv(args.output_dir / name, index=False)
    inputs = [games_path, features_path, *paths]
    modules = [Path(__file__), Path(__file__).with_name("features.py"),
               Path(__file__).with_name("experiments.py"), Path(__file__).with_name("inference.py")]
    metadata = {"design_commit": args.design_commit, "python": platform.python_version(),
                "original_freeze_verified": True, "input_float_reader": "draft._read_output_round_trip",
                "original_freeze_sha256": hashlib.sha256((args.input_dir / "freeze.json").read_bytes()).hexdigest(),
                "enrollment_sha256": hashlib.sha256((args.output_dir / "enrollment.csv.gz").read_bytes()).hexdigest(),
                "bootstrap_reps": args.reps, "bootstrap_block_days": 14,
                "label": "exploratory_same_season_masking_intervention",
                "masking": "Skip target outcomes; retain appearance dates; form uses last ten unmasked outcomes",
                "inputs_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},
                "modules_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in modules},
                "original_configurations": {f"{season}:{model}": settings for (season, model), settings in configurations.items()}}
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    (args.output_dir / "README.md").write_text(
        "# Exploratory same-season audit\n\n"
        "A uses past training rows. B exchanges up to 246 rows for later same-season rows. "
        "C has B's exact IDs and labels but masks held-out target outcome updates in training histories. "
        "All arms use identical original strict target features and original earlier-season configurations.\n\n"
        "Positive retrospective_total_gain means B beats A. Positive unmasked_feedback_gain means B beats C. "
        "Positive masked_retrospective_gain means C beats A. The estimates apply to these specific "
        "training interventions. Intervals condition on fitted models and observed "
        "seasons. Masking changes available history and its denominator. All comparisons are exploratory.\n")
    print(summary.loc[(summary.model == "logistic") & (summary.season_id == "all")].to_string(index=False))
    print(f"Saved {len(predictions):,} forecasts and {len(manifests):,} split rows to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
