"""Run the reproducible draft pipeline from source data to manuscript."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import pandas as pd
from threadpoolctl import threadpool_limits

from nba_study.datasets import acquire, enrich_players, enrich_venues, load_games
from nba_study.experiments import (
    RETROSPECTIVE_SEASONS, RETROSPECTIVE_SEEDS, make_protocol_splits, run_experiments,
)
from nba_study.features import build_features

ID_TYPES = {"game_id": str, "season_id": str, "home_team_id": str, "away_team_id": str}
OUTPUT = Path("artifacts/draft-v1")
REPORT = Path("reports/draft-v1")


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _prepare(data_dir, output):
    output.mkdir(parents=True, exist_ok=True)
    games, provenance = load_games(data_dir)
    games = enrich_players(enrich_venues(games, data_dir), data_dir)
    features = build_features(games)
    columns = ["game_id", "season_id", "game_date"]
    test_ids = []
    for split in make_protocol_splits(features):
        test_ids.append(features.iloc[split.test_indices][columns].assign(
            experiment="protocol", protocol=split.protocol, target=split.season_id, seed=split.seed,
        ))
    for season in RETROSPECTIVE_SEASONS:
        target = features[features.season_id == season]
        for seed in RETROSPECTIVE_SEEDS:
            for arm in ("PAST", "RETROSPECTIVE"):
                test_ids.append(target[columns].assign(
                    experiment="retrospective", protocol=arm, target=season, seed=seed,
                ))
    pd.concat(test_ids, ignore_index=True).to_csv(output / "declared_test_ids.csv", index=False)
    provenance.to_csv(output / "data_provenance.csv", index=False)
    games.to_csv(output / "games.csv.gz", index=False)
    features.to_csv(output / "features.csv.gz", index=False)
    coverage = games.groupby("season_id", as_index=False).agg(
        games=("game_id", "size"), venue_matches=("venue_name", "count"),
        known_neutral=("neutral_site", "sum"), neutral_status_known=("neutral_site", "count"),
    )
    pairs = games.assign(
        travel_complete=games[["home_travel_km", "away_travel_km"]].notna().all(axis=1),
        player_complete=games[[
            "home_previous_players", "away_previous_players", "home_current_players", "away_current_players",
        ]].notna().all(axis=1),
    ).groupby("season_id")[["travel_complete", "player_complete"]].sum()
    coverage.merge(pairs, on="season_id", validate="one_to_one").to_csv(output / "source_coverage.csv", index=False)
    print(f"Prepared {len(games):,} games from {len(provenance)} seasons and declared test IDs.", flush=True)


def _freeze(output):
    names = ("declared_test_ids.csv", "data_provenance.csv", "features.csv.gz")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    artifact = {
        "code_commit_before_scoring": revision,
        "analysis_plan_sha256": _digest(Path("ANALYSIS_PLAN.md")),
        "dependencies_sha256": _digest(Path("uv.lock")),
        "input_sha256": {name: _digest(output / name) for name in names},
        "core_sha256": {name: _digest(Path("src/nba_study") / name) for name in (
            "datasets.py", "neutral.py", "features.py", "experiments.py", "inference.py",
        )},
    }
    (output / "freeze.json").write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    print(f"Recorded pre-score freeze at {revision[:10]}.", flush=True)


def _verify_freeze(output):
    freezer = json.loads((output / "freeze.json").read_text())
    for name, expected in freezer["input_sha256"].items():
        if _digest(output / name) != expected:
            raise ValueError(f"Frozen input changed: {name}")
    if _digest(Path("ANALYSIS_PLAN.md")) != freezer["analysis_plan_sha256"]:
        raise ValueError("The analysis plan changed after the recorded freeze")
    if _digest(Path("uv.lock")) != freezer["dependencies_sha256"]:
        raise ValueError("The runtime lockfile changed after the recorded freeze")
    for name, expected in freezer["core_sha256"].items():
        if _digest(Path("src/nba_study") / name) != expected:
            raise ValueError(f"Frozen implementation changed: {name}")


def _read_output(path):
    return pd.read_csv(path, dtype=ID_TYPES, keep_default_na=True, float_precision="round_trip", low_memory=False)


def _compute(output, stage):
    _verify_freeze(output)
    features = _read_output(output / "features.csv.gz")
    if stage in ("main", "final"):
        predictions, split_manifest = run_experiments(
            features, include_final=stage == "final", final_only=stage == "final",
        )
        predictions.to_csv(output / f"predictions_{stage}.csv.gz", index=False)
        split_manifest.to_csv(output / f"splits_{stage}.csv.gz", index=False)
        print(f"Saved {len(predictions):,} {stage} prediction rows.", flush=True)
        return
    if stage == "neural":
        from nba_study.neural import run_neural

        predictions = run_neural(features)
        predictions.to_csv(output / "predictions_neural.csv.gz", index=False)
        print(f"Saved {len(predictions):,} Keras prediction rows.", flush=True)
        return
    from nba_study.extensions import run_extensions

    games = _read_output(output / "games.csv.gz")
    predictions, tables = run_extensions(games, features, include_neural=False)
    predictions.to_csv(output / "predictions_extensions.csv.gz", index=False)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    print(f"Saved {len(predictions):,} supplementary prediction rows.", flush=True)


def _status(output, predictions):
    def counts(label):
        return int(predictions.experiment.eq(label).sum())

    coverage = pd.read_csv(output / "source_coverage.csv")
    entries = [
        ("Main experiments", "Run", "Four protocols, paired feature recipes, matched-size retrospective training."),
        ("Calibration and inference", "Run", "Probability loss, paired intervals, DM-style comparisons, synthetic coverage."),
        ("Model-family appendix", "Run" if counts("appendix") else "Pending", "Fitted using frozen protocol IDs."),
        ("Schedule inputs", "Run" if counts("schedule_ablation") else "Pending", "Same-game chronological comparison."),
        ("Travel", "Draft proxy" if counts("travel_ablation") else "Pending",
         f"{int(coverage.travel_complete.sum()):,} records with both distances. Draft distances use venue-city coordinates."),
        ("Schedule-win scenario", "Draft proxy" if (output / "schedule_wins.csv").is_file() else "Pending",
         "Explore model-based shifts on eligible games under the training reference profile."),
        ("Player history", "Run" if counts("player_history") else "Pending",
         f"{int(coverage.player_complete.sum()):,} games with complete previous and current participation for both teams."),
        ("Neural network", "Run" if counts("neural") else "Pending", "Small Keras model with dropout."),
        ("Historical moneyline benchmark", "Source gate open",
         "No dataset verified across five seasons with timestamps, access terms, both sides, and reproducible matching."),
        ("Publication and applications", "Review draft", "Verify limitations, contribution wording and final formatting together."),
    ]
    pd.DataFrame(entries, columns=["component", "status", "detail"]).to_csv(output / "phase_status.csv", index=False)


def _results(output):
    from nba_study.inference import analyze_predictions

    predictions = [_read_output(output / f"predictions_{stage}.csv.gz") for stage in ("main", "final")]
    for stage in ("extensions", "neural"):
        path = output / f"predictions_{stage}.csv.gz"
        if path.is_file():
            supplementary = _read_output(path)
            if len(supplementary):
                predictions.append(supplementary)
    table = pd.concat(predictions, ignore_index=True)
    _status(output, table)
    for name, results in analyze_predictions(table).items():
        results.to_csv(output / f"{name}.csv", index=False)
    print(f"Evaluated {len(table):,} predictions. Tables in {output}.", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("acquire", "prepare", "freeze", "main", "final", "extensions", "neural", "results", "report"))
    parser.add_argument("--data-dir", default=Path("data"), type=Path)
    parser.add_argument("--output", default=OUTPUT, type=Path)
    parser.add_argument("--report-dir", default=REPORT, type=Path)
    parser.add_argument("--supplementary", action="store_true", help="include archive venues and player logs")
    args = parser.parse_args(argv)
    with threadpool_limits(limits=1):
        if args.stage == "acquire":
            acquire(args.data_dir, supplementary=args.supplementary)
        elif args.stage == "prepare":
            _prepare(args.data_dir, args.output)
        elif args.stage == "freeze":
            _freeze(args.output)
        elif args.stage in ("main", "final", "extensions", "neural"):
            _compute(args.output, args.stage)
        elif args.stage == "results":
            _results(args.output)
        else:
            from nba_study.report import build_report
            build_report(args.output, args.report_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
