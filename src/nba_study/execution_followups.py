"""Resumable adapters for the unchanged timing and same-season experiments.

Run ``python -m nba_study.execution_followups timing run --input
artifacts/draft-v1 --output artifacts/execution/timing-v1`` (or ``same-season``).
Timing's generic checkpoint recipe includes its prior; native_predictions()
restores the original recipe/prior schema for reports and exact comparisons.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from . import execution, same_season, timing, timing_report
from .draft import _verify_freeze
from .experiments import FORWARD_SEASONS


IDENTITY = ["game_id", "season_id", "game_date", "home_win"]
DESIGN = Path("docs/follow-up-methods.md")


def normalize_predictions(predictions, kind):
    frame = predictions.copy()
    if kind == "timing":
        frame["timing_recipe"] = frame.recipe
        frame["recipe"] = frame.recipe + "_prior_" + frame.prior.astype(int).astype(str)
        frame["experiment"], frame["protocol"], frame["seed"] = "timing", "P4", 42
    elif kind != "same-season":
        raise ValueError(f"Unknown follow-up: {kind}")
    return frame


def native_predictions(predictions, kind):
    frame = predictions.copy()
    if kind == "timing":
        frame["recipe"] = frame.timing_recipe
        frame = frame.drop(columns=["timing_recipe", "experiment", "protocol", "seed"])
    elif kind != "same-season":
        raise ValueError(f"Unknown follow-up: {kind}")
    return frame


def validate_followup_predictions(kind, predictions, expected):
    execution.validate_predictions(predictions, expected)
    metadata = [column for column in expected if column not in {*execution.PREDICTION_KEY, "game_date", "home_win"}]
    actual = predictions.set_index(list(execution.PREDICTION_KEY)).sort_index()
    declared = expected.set_index(list(execution.PREDICTION_KEY)).sort_index()
    for column in metadata:
        if column not in actual:
            raise ValueError(f"Follow-up metadata column missing: {column}")
        first, second = actual[column], declared[column]
        if pd.api.types.is_numeric_dtype(second):
            equal = np.array_equal(first.to_numpy(), second.to_numpy(), equal_nan=True)
        else:
            equal = first.astype(str).equals(second.astype(str))
        if not equal:
            raise ValueError(f"Follow-up metadata disagrees with declared enrollment: {column}")
    if kind == "timing" and not (predictions.recipe == predictions.timing_recipe + "_prior_"
                                 + predictions.prior.astype(int).astype(str)).all():
        raise ValueError("Timing recipe/prior metadata is inconsistent")


def timing_enrollment(features):
    eligible, sources = timing.prepare_timing_features(features)
    for recipe, original in (("strict", "strict"), ("target", "current"), ("full", "full")):
        np.testing.assert_allclose(eligible[list(timing.aggregate_columns(recipe, 2))],
                                   eligible[list(timing.RECIPE_COLUMNS[original])], atol=1e-12, rtol=0)
    splits = timing._timing_splits(eligible)
    folds = []
    for split in splits:
        train, target = eligible.iloc[split.train_indices], eligible.iloc[split.test_indices]
        expected = []
        for model in timing.MODELS:
            for prior in timing.PRIORS:
                for recipe in timing.RECIPES:
                    expected.append(target[[*IDENTITY, "phase"]].assign(model=model, recipe=recipe, prior=prior,
                                      target_weight=target[f"target_weight_{prior}"]))
        declared = normalize_predictions(pd.concat(expected, ignore_index=True), "timing")
        training = train[IDENTITY].assign(role=np.where(train.season_id == train.season_id.max(),
                                                       "validation", "train"))
        settings = {"tuning": "Original select_configuration under strict prior two, shared across all recipes/priors",
                    "models": list(timing.MODELS), "recipes": list(timing.RECIPES), "priors": list(timing.PRIORS),
                    "metadata_sha256": execution._hash(execution._csv(declared)),
                    "fit_cutoff": str(train.game_date.max()), "design_commit": timing.DESIGN_COMMIT}
        folds.append(execution.FoldPlan(split.season_id, training.reset_index(drop=True), declared, settings))
    return eligible, sources, splits, tuple(folds)


def same_season_enrollment(features, configurations):
    enrollment, folds = {}, []
    for season in FORWARD_SEASONS:
        split = same_season.select_same_season_split(features, season)
        enrollment[season] = split
        target = features.iloc[split.target]
        expected, training = [], []
        settings = {"configurations": {}, "design_commit": same_season.DESIGN_COMMIT,
                    "masking": "Original run_same_season target-outcome update mask; fixed original target features",
                    "swap_count": split.swap_count, "seed": split.seed}
        for protocol, indices in (("A_PAST", split.past), ("B_RETROSPECTIVE", split.retrospective),
                                   ("C_MASKED", split.retrospective)):
            train = features.iloc[indices]
            training.append(train[IDENTITY].assign(protocol=protocol))
            for model in ("logistic", "boosted"):
                configuration = configurations[season, model]
                settings["configurations"][model] = configuration
                expected.append(target[IDENTITY].assign(
                    experiment="same_season", protocol=protocol,
                    recipe="masked_training" if protocol == "C_MASKED" else "strict", model=model, seed=split.seed,
                    train_count=len(train), fit_cutoff=str(train.game_date.max()),
                    configuration=json.dumps(configuration, sort_keys=True),
                    feature_columns=json.dumps(same_season.STRICT_FEATURES),
                    design_commit=same_season.DESIGN_COMMIT,
                    target_block_first=str(target.game_date.min()), target_block_last=str(target.game_date.max()),
                    planned_swap_count=split.swap_count,
                    masked_outcome_count=len(target) if protocol == "C_MASKED" else 0,
                    configuration_source="original_earlier_season_strict"))
        folds.append(execution.FoldPlan(season, pd.concat(training, ignore_index=True),
                                        pd.concat(expected, ignore_index=True), settings))
    return enrollment, tuple(folds)


@dataclass
class FollowupAdapter:
    kind: str
    plan: execution.RunPlan
    features: pd.DataFrame
    games: pd.DataFrame
    eligible: pd.DataFrame | None = None
    sources: pd.DataFrame | None = None
    splits: object = None
    configurations: object = None

    def score_fold(self, fold, output):
        if self.kind == "timing":
            split = next(split for split in self.splits if split.season_id == fold.fold_id)
            predictions = normalize_predictions(timing.fit_timing(self.eligible, [split]), self.kind)
        else:
            predictions, manifest, checks = same_season.run_same_season(
                self.games, self.features, self.configurations, seasons=(fold.fold_id,), enrollment=self.splits)
            directory = Path(output) / "evidence" / fold.fold_id
            files = {}
            for name, frame in (("split_manifest.csv.gz", manifest), ("verification.csv", checks)):
                path = directory / name
                execution._write_frame(path, frame)
                files[name] = execution._digest(path)
            execution._atomic(directory / "completion.json", execution._json({
                "plan_hash": json.loads((Path(output) / "run_manifest.json").read_text())["plan_hash"],
                "fold_id": fold.fold_id, "outputs": files}))
        validate_followup_predictions(self.kind, predictions, fold.expected)
        return predictions


def make_adapter(kind, source):
    if kind not in {"timing", "same-season"}:
        raise ValueError(f"Unknown follow-up: {kind}")
    source = Path(source).resolve()
    _verify_freeze(source)
    frozen = json.loads((source / "freeze.json").read_text())
    inputs = {name: source / name for name in frozen["input_sha256"]}
    inputs.update({"games.csv.gz": source / "games.csv.gz", "original_freeze": source / "freeze.json"})
    if kind == "same-season":
        inputs.update({name: source / name for name in ("predictions_main.csv.gz", "predictions_final.csv.gz")})
    before = execution._files(inputs)
    features, games = execution._read(source / "features.csv.gz"), execution._read(source / "games.csv.gz")
    if not games[IDENTITY].equals(features[IDENTITY]):
        raise ValueError("Canonical games and frozen feature identities/labels disagree")
    if kind == "timing":
        eligible, sources, splits, folds = timing_enrollment(features)
        configurations = None
    else:
        configurations = same_season._configurations([source / name for name in
                                                     ("predictions_main.csv.gz", "predictions_final.csv.gz")])
        splits, folds = same_season_enrollment(features, configurations)
        eligible, sources = None, None
    # Verify the already-recorded design; these adapters do not alter its methods.
    committed = subprocess.check_output(["git", "show", f"{timing.DESIGN_COMMIT}:{DESIGN}"])
    if execution._hash(committed) != execution._digest(DESIGN):
        raise ValueError("Follow-up addendum differs from its recorded design commit")
    module = Path(__file__).parent
    names = {*frozen["core_sha256"], "draft.py", "timing.py", "timing_report.py", "same_season.py",
             "execution.py", "execution_followups.py"}
    code = {name: module / name for name in names}
    environment = {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "scipy", "threadpoolctl")}
    environment["python"] = sys.version.split()[0]
    plan = execution.RunPlan(f"{kind}-v1", inputs, folds, code,
                              {"analysis_plan": Path("ANALYSIS_PLAN.md"), "addendum": DESIGN,
                               "dependency_lock": Path("uv.lock")},
                              {"design_commit": timing.DESIGN_COMMIT, "environment": environment,
                               "methods": "Unchanged original follow-up functions, one complete season per checkpoint"})
    if before != plan._bound_files["inputs"]:
        raise ValueError("Follow-up inputs changed while their enrollment was constructed")
    _verify_freeze(source)
    return FollowupAdapter(kind, plan, features, games, eligible, sources, splits, configurations)


def _evidence(adapter, output, *, checkpointed_only=False):
    if adapter.kind != "same-season":
        return
    manifest = json.loads((output / "run_manifest.json").read_text())
    for fold in adapter.plan.folds:
        checkpoint = output / "checkpoints" / f"{fold.fold_id}.csv.json"
        if checkpointed_only and not checkpoint.exists():
            continue
        directory = output / "evidence" / fold.fold_id
        marker = directory / "completion.json"
        if not marker.is_file():
            raise ValueError(f"Same-season checkpoint evidence is incomplete: {fold.fold_id}")
        record = json.loads(marker.read_text())
        if record.get("plan_hash") != manifest["plan_hash"] or record.get("fold_id") != fold.fold_id:
            raise ValueError("Same-season checkpoint evidence belongs to another run")
        if set(record.get("outputs", {})) != {"split_manifest.csv.gz", "verification.csv"}:
            raise ValueError("Same-season checkpoint evidence file set is incomplete")
        for name, digest in record["outputs"].items():
            if not (directory / name).is_file() or execution._digest(directory / name) != digest:
                raise ValueError(f"Same-season checkpoint evidence checksum mismatch: {fold.fold_id}/{name}")
        checks = execution._read(directory / "verification.csv")
        required = ["masked_mutation_invariant", "matched_training_ids", "matched_training_labels",
                    "schedule_features_unchanged", "target_features_identical", "canonical_frozen_feature_parity"]
        if len(checks) != 1 or not checks.season_id.eq(fold.fold_id).all() or not checks[required].eq(True).all().all():
            raise ValueError(f"Same-season invariant evidence is invalid: {fold.fold_id}")
        target = fold.expected[IDENTITY].drop_duplicates()
        declared = [fold.training_keys.assign(role="train")]
        for protocol in ("A_PAST", "B_RETROSPECTIVE", "C_MASKED"):
            declared.append(target.assign(protocol=protocol, role="test"))
        expected = pd.concat(declared, ignore_index=True)[[*IDENTITY, "protocol", "role"]]
        observed = execution._read(directory / "split_manifest.csv.gz")[expected.columns]
        order = ["protocol", "role", "season_id", "game_id"]
        if not expected.sort_values(order).reset_index(drop=True).equals(observed.sort_values(order).reset_index(drop=True)):
            raise ValueError(f"Same-season split evidence disagrees with declared enrollment: {fold.fold_id}")


def _preparation_frames(adapter):
    if adapter.kind == "timing":
        enrollment = []
        for split in adapter.splits:
            train = adapter.eligible.iloc[split.train_indices][["game_id", "season_id", "game_date"]]
            test = adapter.eligible.iloc[split.test_indices][["game_id", "season_id", "game_date"]]
            enrollment += [train.assign(fold=split.season_id, role=np.where(train.season_id == train.season_id.max(),
                                                                           "validation", "train")),
                           test.assign(fold=split.season_id, role="test")]
        return {"timing_feature_sources.csv.gz": adapter.sources,
                "timing_enrollment.csv.gz": pd.concat(enrollment, ignore_index=True)}
    rows = []
    for season, split in adapter.splits.items():
        for protocol, indices in (("A_PAST", split.past), ("B_RETROSPECTIVE", split.retrospective),
                                   ("C_MASKED", split.retrospective)):
            for role, selected in (("train", indices), ("test", split.target)):
                rows.append(adapter.features.iloc[selected][IDENTITY].assign(
                    protocol=protocol, role=role, target_season=season, seed=split.seed,
                    design_commit=same_season.DESIGN_COMMIT))
        for role, selected in (("removed", split.removed), ("added", split.added)):
            rows.append(adapter.features.iloc[selected][IDENTITY].assign(
                protocol="B_RETROSPECTIVE", role=role, target_season=season, seed=split.seed,
                design_commit=same_season.DESIGN_COMMIT))
    return {"enrollment.csv.gz": pd.concat(rows, ignore_index=True)}


def _check_preparation(adapter, output, manifest):
    marker = output / "preparation_completion.json"
    if not marker.is_file():
        raise ValueError("Follow-up preparation is incomplete; run prepare before fitting")
    record = json.loads(marker.read_text())
    frames = _preparation_frames(adapter)
    if record.get("plan_hash") != manifest["plan_hash"] or set(record.get("outputs", {})) != set(frames):
        raise ValueError("Follow-up preparation belongs to another plan or has missing files")
    for name, frame in frames.items():
        path = output / "preparation" / name
        expected = record["outputs"][name]
        if (not path.is_file() or execution._digest(path) != expected["sha256"]
                or execution._hash(execution._csv(frame)) != expected["content_sha256"]):
            raise ValueError(f"Follow-up preparation checksum mismatch: {name}")


def prepare_followup(adapter, output):
    execution.prepare_run(adapter.plan, output)
    output = Path(output).resolve()
    with execution.RunLock(output):
        manifest = execution._check_manifest(adapter.plan, output)
        if (output / "preparation_completion.json").exists():
            _check_preparation(adapter, output, manifest)
            return manifest
        frames, files = _preparation_frames(adapter), {}
        for name, frame in frames.items():
            path = output / "preparation" / name
            execution._write_frame(path, frame)
            files[name] = {"sha256": execution._digest(path), "content_sha256": execution._hash(execution._csv(frame))}
        execution._check_manifest(adapter.plan, output)
        execution._atomic(output / "preparation_completion.json", execution._json({
            "plan_hash": manifest["plan_hash"], "outputs": files}))
        _check_preparation(adapter, output, manifest)
        return manifest


def score_followup(adapter, output):
    output = Path(output).resolve()
    with execution.RunLock(output):
        manifest = execution._check_manifest(adapter.plan, output)
        _check_preparation(adapter, output, manifest)
        _evidence(adapter, output, checkpointed_only=True)
    return execution.execute_run(adapter.plan, output, lambda fold: adapter.score_fold(fold, output))


def verify_followup(adapter, output):
    output = Path(output).resolve()
    with execution.RunLock(output):
        manifest = execution._check_manifest(adapter.plan, output)
        _check_preparation(adapter, output, manifest)
        predictions = execution._verify_locked(adapter.plan, output, manifest)
        validate_followup_predictions(adapter.kind, predictions,
                                      pd.concat([fold.expected for fold in adapter.plan.folds], ignore_index=True))
        _evidence(adapter, output)
        execution._verify_analysis(output, manifest)
        return predictions


def analyze_followup(adapter, output):
    output = Path(output).resolve()
    with execution.RunLock(output):
        manifest = execution._check_manifest(adapter.plan, output)
        _check_preparation(adapter, output, manifest)
        predictions = execution._verify_locked(adapter.plan, output, manifest)
        validate_followup_predictions(adapter.kind, predictions,
                                      pd.concat([fold.expected for fold in adapter.plan.folds], ignore_index=True))
        _evidence(adapter, output)
        execution._state(output, manifest, "running", stage="analyze")
        try:
            native = native_predictions(predictions, adapter.kind)
            if adapter.kind == "timing":
                reference = timing._game_phases(adapter.features[adapter.features.season_id.isin(FORWARD_SEASONS)])
                tables = timing_report.summarize_timing(native, reference_games=reference)
                extra_names = {"timing_weight.png"}
            else:
                summary, scores = same_season.summarize_same_season(native)
                tables = {"summary": summary, "forecast_scores": scores}
                for name, file in (("split_manifest", "split_manifest.csv.gz"), ("verification", "verification.csv")):
                    tables[name] = pd.concat([execution._read(output / "evidence" / fold.fold_id / file)
                                             for fold in adapter.plan.folds], ignore_index=True)
                extra_names = set()
            directory = output / "analysis"
            names = {f"{name}.csv" for name in tables} | extra_names
            if directory.exists():
                for path in directory.iterdir():
                    if path.name in names:
                        continue
                    if path.is_file() and any(path.name.startswith(f".{name}.") for name in names):
                        path.unlink()
                    else:
                        raise ValueError(f"Undeclared/stale follow-up analysis output: {path.name}")
            (output / "analysis_completion.json").unlink(missing_ok=True)
            files = {}
            for name, frame in tables.items():
                path = directory / f"{name}.csv"
                execution._write_frame(path, frame)
                files[name] = {"file": str(path.relative_to(output)), "sha256": execution._digest(path)}
            if adapter.kind == "timing":
                with NamedTemporaryFile(dir=directory, prefix=".timing_weight.png.", suffix=".png") as staging:
                    timing_report.plot_timing(tables, staging.name)
                    path = directory / "timing_weight.png"
                    execution._atomic(path, Path(staging.name).read_bytes())
                files["timing_weight"] = {"file": str(path.relative_to(output)), "sha256": execution._digest(path)}
            execution._check_manifest(adapter.plan, output)
            execution._atomic(output / "analysis_completion.json", execution._json({
                "plan_hash": manifest["plan_hash"], "outputs": files}))
            execution._verify_analysis(output, manifest)
            execution._state(output, manifest, "completed", stage="analyze")
            return tables
        except BaseException as error:
            execution._state(output, manifest, "failed", stage="analyze", error=f"{type(error).__name__}: {error}")
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("timing", "same-season"))
    parser.add_argument("stage", choices=("prepare", "score", "verify", "analyze", "run"))
    parser.add_argument("--input", type=Path, default=Path("artifacts/draft-v1"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    source, output = args.input.resolve(), args.output.resolve()
    if source == output or source in output.parents or output in source.parents:
        parser.error("use an isolated output directory outside the original draft directory")
    adapter = make_adapter(args.experiment, source)
    if args.stage in {"prepare", "run"}:
        prepare_followup(adapter, output)
    if args.stage in {"score", "run"}:
        score_followup(adapter, output)
    if args.stage in {"analyze", "run"}:
        analyze_followup(adapter, output)
    if args.stage in {"verify", "run"}:
        predictions = verify_followup(adapter, output)
        print(f"Verified {len(predictions):,} complete {args.experiment} forecasts.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
