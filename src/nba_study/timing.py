"""Run the post-review timing-error experiment on the frozen modern ledger."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess

import numpy as np
import pandas as pd

from .draft import OUTPUT, _digest, _read_output, _verify_freeze
from .experiments import FORWARD_SEASONS, SEED, fit_predict, make_protocol_splits, select_configuration
from .features import RECIPE_COLUMNS, STRICT_FEATURES


RECIPES = ("strict", "stale", "target", "later_1", "later_3", "later_5", "full")
PRIORS = (2, 5, 10)
MODELS = ("logistic", "boosted")
DESIGN = Path("docs/follow-up-methods.md")
DESIGN_COMMIT = "0b12c24"


def aggregate_columns(recipe, prior):
    return f"{recipe}_{prior}_win_rate_diff", f"{recipe}_{prior}_margin_diff"


def _later_index(game_id, team_id):
    digest = hashlib.sha256(f"{SEED}|{game_id}|{team_id}".encode()).hexdigest()
    return random.Random(int(digest, 16)).randrange(5)


def _game_phases(features):
    dates = pd.to_datetime(features.game_date).dt.normalize()
    ranks = dates.groupby(features.season_id).rank(method="dense").astype(int) - 1
    count = dates.groupby(features.season_id).transform("nunique")
    phase = np.asarray(["early", "middle", "late"])[ranks * 3 // count]
    return features.assign(game_date=dates, phase=phase)


def _appearances(features):
    margin = features.home_points - features.away_points
    shared = features[["game_id", "season_id", "game_date"]]
    home = shared.assign(side="home", team_id=features.home_team_id,
                         win=features.home_win, margin=margin)
    away = shared.assign(side="away", team_id=features.away_team_id,
                         win=1 - features.home_win, margin=-margin)
    return pd.concat([home, away], ignore_index=True).sort_values(["game_date", "game_id"])


def _team_recipes(history):
    # Prefix totals let us take any contiguous slice of the same season history.
    game_ids = history.game_id.to_numpy()
    positions = np.arange(1, len(history) - 5)
    chosen = positions + 1 + np.asarray([
        _later_index(game_ids[position], history.team_id.iloc[0]) for position in positions
    ], dtype=int)
    values = history[["win", "margin"]].to_numpy(dtype=float)
    prefix = np.vstack([np.zeros(2), values.cumsum(axis=0)])
    past = prefix[positions]
    recipes = {
        "strict": (past, positions),
        "stale": (prefix[positions - 1], positions - 1),
        "target": (prefix[positions + 1], positions + 1),
        "later_1": (past + values[chosen], positions + 1),
        "later_3": (past + prefix[positions + 4] - prefix[positions + 1], positions + 3),
        "later_5": (past + prefix[positions + 6] - prefix[positions + 1], positions + 5),
        "full": (np.broadcast_to(prefix[-1], past.shape), np.full(len(positions), len(history))),
    }
    columns = {}
    for prior in PRIORS:
        columns[f"target_weight_{prior}"] = 1 / (positions + 1 + prior)
        for recipe, (totals, count) in recipes.items():
            columns.update(zip(aggregate_columns(recipe, prior), ((totals + [prior / 2, 0]) / (count + prior)[:, None]).T))
    base = history.iloc[positions][["game_id", "season_id", "game_date", "side", "team_id"]]
    sources = base.assign(earlier_count=positions, season_team_games=len(history),
                          previous_game_id=game_ids[positions - 1], later_1_game_id=game_ids[chosen],
                          **{f"next_game_{n}_id": game_ids[positions + n] for n in range(1, 6)})
    return base[["game_id", "side"]].assign(**columns), sources


def prepare_timing_features(features):
    """Return common eligible games with new aggregates and a per-team source ledger."""
    features = _game_phases(features)
    histories = _appearances(features).groupby(["season_id", "team_id"], sort=True)
    eligible_teams = [_team_recipes(history) for _, history in histories if len(history) >= 7]
    if not eligible_teams:
        raise ValueError("No team has both an earlier game and five later games in a season")
    values, sources = map(pd.concat, zip(*eligible_teams))
    home, away = (values[values.side == side].drop(columns="side").set_index("game_id")
                  for side in ("home", "away"))
    common = home.index.intersection(away.index)
    home, away = home.loc[common], away.loc[common]
    aggregates = home - away
    for prior in PRIORS:
        weight = f"target_weight_{prior}"
        aggregates[weight] = (home[weight] + away[weight]) / 2
    games = features.merge(aggregates, left_on="game_id", right_index=True,
                           how="inner", validate="one_to_one")
    sources = sources[sources.game_id.isin(common)].sort_values(["game_date", "game_id", "side"])
    return games, sources.reset_index(drop=True)


def _model_columns(recipe, prior):
    changed = dict(zip(RECIPE_COLUMNS["strict"], aggregate_columns(recipe, prior)))
    return [changed.get(column, column) for column in STRICT_FEATURES]


def _timing_splits(games):
    splits = [split for split in make_protocol_splits(games) if split.protocol == "P4"]
    if tuple(split.season_id for split in splits) != FORWARD_SEASONS:
        raise ValueError("Expected all five modern chronological test folds")
    return splits


def fit_timing(games, splits):
    """Fit each recipe on the same fold, with hyperparameters chosen under strict prior two."""
    predictions = []
    for split in splits:
        training, target = games.iloc[split.train_indices], games.iloc[split.test_indices]
        labels = target[["game_id", "game_date", "season_id", "phase", "home_win"]]
        for model in MODELS:
            configuration = select_configuration(training, model, _model_columns("strict", 2))
            for prior in PRIORS:
                for recipe in RECIPES:
                    probability, metadata = fit_predict(training, target, model,
                                                        _model_columns(recipe, prior), configuration)
                    predictions.append(labels.assign(model=model, recipe=recipe, prior=prior,
                                                     probability=probability, **metadata,
                                                     target_weight=target[f"target_weight_{prior}"]))
        print(f"Scored {split.season_id} on {len(target):,} common games.", flush=True)
    return pd.concat(predictions, ignore_index=True)


def _write_enrollment(output, eligible, sources, splits):
    sources.to_csv(output / "timing_feature_sources.csv.gz", index=False)
    rows = []
    for split in splits:
        train = eligible.iloc[split.train_indices][["game_id", "season_id", "game_date"]]
        test = eligible.iloc[split.test_indices][["game_id", "season_id", "game_date"]]
        validation = train.season_id == train.season_id.max()
        rows += [train.assign(fold=split.season_id, role=np.where(validation, "validation", "train")),
                 test.assign(fold=split.season_id, role="test")]
    pd.concat(rows, ignore_index=True).to_csv(output / "timing_enrollment.csv.gz", index=False)


def main(argv=None):
    from .timing_report import plot_timing, summarize_timing

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OUTPUT, help="Frozen modern draft artifact directory")
    parser.add_argument("--output", type=Path, default=Path("artifacts/followups/2026-12-07-timing"))
    args = parser.parse_args(argv)
    if args.input.resolve() == args.output.resolve():
        parser.error("use a separate directory for the timing experiment")
    _verify_freeze(args.input)
    features_path = args.input / "features.csv.gz"
    features = _read_output(features_path)
    eligible, sources = prepare_timing_features(features)
    for recipe, original in (("strict", "strict"), ("target", "current"), ("full", "full")):
        np.testing.assert_allclose(eligible[list(aggregate_columns(recipe, 2))],
                                   eligible[list(RECIPE_COLUMNS[original])], atol=1e-12, rtol=0)
    splits = _timing_splits(eligible)
    reference = _game_phases(features[features.season_id.isin(FORWARD_SEASONS)])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "timing_run.json").unlink(missing_ok=True)
    _write_enrollment(args.output, eligible, sources, splits)
    metadata = {
        "design_commit": DESIGN_COMMIT,
        "design_sha256": _digest(DESIGN),
        "runner_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "runner_sha256": _digest(Path(__file__)),
        "report_sha256": _digest(Path(__file__).with_name("timing_report.py")),
        "frozen_features_sha256": _digest(features_path),
        "enrollment_sha256": _digest(args.output / "timing_enrollment.csv.gz"),
        "feature_sources_sha256": _digest(args.output / "timing_feature_sources.csv.gz"),
    }
    print(f"Recorded eligible IDs and source games before fitting ({len(eligible):,} eligible across all seasons).",
          flush=True)
    predictions = fit_timing(eligible, splits)
    predictions.to_csv(args.output / "timing_predictions.csv.gz", index=False)
    tables = summarize_timing(predictions, reference_games=reference)
    for name, table in tables.items():
        table.to_csv(args.output / f"{name}.csv", index=False)
    plot_timing(tables, args.output / "timing_weight.png")
    (args.output / "timing_run.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
