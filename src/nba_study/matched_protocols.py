"""Recorded, size-matched shuffled/earlier fitting with a target-feedback mask.

Prepare persists enrollment before fitting. Run resumes validated job checkpoints;
summarize refuses partial output. Original study modules and fits are unchanged.
"""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .draft import _read_output, _verify_freeze
from .experiments import FORWARD_SEASONS, _records, fit_predict, make_protocol_splits
from .features import SCHEDULE_FEATURES, STRICT_FEATURES, _season_start
from .inference import bootstrap_means, probability_losses
from .same_season import _aligned_features, _configurations, _same, build_masked_features


PROTOCOLS = ("EARLIER", "RETROSPECTIVE", "MASKED")
MODELS = ("logistic", "boosted")
SEEDS = tuple(range(42, 52))
ID_DTYPES = {"game_id": str, "season_id": str, "target_season": str}
ENROLLMENT_COLUMNS = ["target_season", "seed", "protocol", "role", "game_id", "season_id",
                      "game_date", "home_win", "selection_rank", "fit_position"]
INPUT_NAMES = ("games.csv.gz", "features.csv.gz", "freeze.json", "splits_main.csv.gz",
               "splits_final.csv.gz", "predictions_main.csv.gz", "predictions_final.csv.gz")


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _read(path):
    return pd.read_csv(path, dtype=ID_DTYPES, float_precision="round_trip", low_memory=False)


def _atomic_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    compression = {"method": "gzip", "mtime": 0} if path.suffix == ".gz" else None
    frame.to_csv(temporary, index=False, compression=compression)
    temporary.replace(path)


def _atomic_json(value, path):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


@contextmanager
def _writer(output):
    lock = Path(output) / "writer.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as error:
        raise ValueError(f"Conflicting writer or unreviewed lock: {lock}") from error
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def _canonical(features):
    frame = features.copy()
    frame["game_id"], frame["season_id"] = frame.game_id.astype(str), frame.season_id.astype(str)
    frame["game_date"] = pd.to_datetime(frame.game_date).dt.strftime("%Y-%m-%d")
    return frame.sort_values(["game_date", "game_id"], kind="stable").reset_index(drop=True)


def select_draw(features, eligible_training_ids, target_ids, season_id, seed, *, training_rows=5000):
    """One game-ID-sorted pool permutation supplies both training samples."""
    frame = features.set_index(features.game_id.astype(str), drop=False)
    pool = sorted({str(value) for value in eligible_training_ids})
    target = {str(value) for value in target_ids}
    if not set(pool).issubset(frame.index) or target & set(pool):
        raise ValueError("Eligible training pool is unknown or contains target IDs")
    rng = np.random.default_rng(np.random.SeedSequence([_season_start(season_id), int(seed)]))
    ordered = [pool[index] for index in rng.permutation(len(pool))]
    earlier = [value for value in ordered if str(frame.loc[value, "season_id"]) < str(season_id)]
    if len(earlier) < training_rows or len(ordered) < training_rows:
        raise ValueError("Insufficient eligible rows for the fixed training count")
    return {"earlier": earlier[:training_rows], "retrospective": ordered[:training_rows],
            "ranks": {value: index for index, value in enumerate(ordered)}}


def make_enrollment(features, eligible_training_ids, targets_by_season, settings):
    frame = _canonical(features).set_index("game_id", drop=False)
    pieces = []
    for season in settings["seasons"]:
        for seed in settings["seeds"]:
            target_ids = {str(value) for value in targets_by_season[season]}
            draw = select_draw(frame, eligible_training_ids, target_ids, season, seed,
                               training_rows=settings["training_rows"])
            for protocol in PROTOCOLS:
                selected = draw["earlier"] if protocol == "EARLIER" else draw["retrospective"]
                for role, identifiers in (("train", selected), ("test", target_ids)):
                    part = frame.loc[list(identifiers), ["game_id", "season_id", "game_date", "home_win"]].copy().reset_index(drop=True)
                    part = part.sort_values(["game_date", "game_id"], kind="stable").reset_index(drop=True)
                    part["target_season"], part["seed"], part["protocol"], part["role"] = season, seed, protocol, role
                    part["selection_rank"] = part.game_id.map(draw["ranks"]).astype(int) if role == "train" else -1
                    part["fit_position"] = np.arange(len(part))
                    pieces.append(part[ENROLLMENT_COLUMNS])
    return pd.concat(pieces, ignore_index=True)


def validate_enrollment(enrollment, features, eligible_training_ids, targets_by_season, settings):
    if list(enrollment.columns) != ENROLLMENT_COLUMNS:
        raise ValueError("Enrollment columns differ from the recorded contract")
    keys = ["target_season", "seed", "protocol", "role", "game_id"]
    if enrollment.duplicated(keys).any():
        raise ValueError("Duplicate enrollment key")
    expected = make_enrollment(features, eligible_training_ids, targets_by_season, settings)
    try:
        pd.testing.assert_frame_equal(enrollment.reset_index(drop=True), expected, check_dtype=False)
    except AssertionError as error:
        raise ValueError("Actual enrollment differs from the single-permutation design or source rows") from error
    return {"enrollment_rows": len(enrollment), "expected_fits": len(settings["seasons"]) * len(settings["seeds"]) * 3 * len(settings["models"]),
            "unique_targets": int(enrollment.loc[enrollment.role == "test", "game_id"].nunique())}


def _exposure(training, target, *, protocol, model, season, seed, feedback_rows):
    seasons = training.season_id.astype(str)
    dates = np.sort(np.asarray(pd.to_datetime(training.loc[seasons == season, "game_date"]), dtype="datetime64[D]"))
    target_dates = np.asarray(pd.to_datetime(target.game_date), dtype="datetime64[D]")
    earlier = np.searchsorted(dates, target_dates, side="left")
    result = target[["game_id", "season_id", "game_date"]].copy().reset_index(drop=True)
    result["past_season_count"] = int((seasons < season).sum())
    result["earlier_same_season_count"] = earlier
    result["same_or_later_date_count"] = len(dates) - earlier
    result["later_season_count"] = int((seasons > season).sum())
    for name in ("past_season", "earlier_same_season", "same_or_later_date", "later_season"):
        result[f"{name}_fraction"] = result[f"{name}_count"] / len(training)
    result["unavailable_date_fraction"] = result.same_or_later_date_fraction + result.later_season_fraction
    result["protocol"], result["model"], result["seed"] = protocol, model, seed
    result["feedback_changed_training_rows"] = feedback_rows
    result["feedback_exposure_unit"] = "any_outcome_in_the_origin_held_out_set"
    return result


def _jobs(games, features, enrollment, settings):
    games, frame = _aligned_features(games, _canonical(features))
    indexed = frame.set_index("game_id", drop=False)
    for season in settings["seasons"]:
        origins = enrollment.loc[enrollment.target_season == season]
        target_ids = origins.loc[origins.role == "test", "game_id"].drop_duplicates().tolist()
        masked = build_masked_features(games, target_ids).set_index("game_id", drop=False).loc[indexed.index]
        changed = games.copy()
        selected = changed.game_id.isin(target_ids)
        changed.loc[selected, ["home_points", "away_points"]] = changed.loc[selected, ["away_points", "home_points"]].to_numpy()
        changed.loc[selected, "home_win"] = 1 - changed.loc[selected, "home_win"]
        mutated = build_masked_features(changed, target_ids).set_index("game_id", drop=False).loc[indexed.index]
        if not _same(masked[STRICT_FEATURES], mutated[STRICT_FEATURES]):
            raise ValueError("Masked training features depend on mutated held-out outcomes")
        different = ~np.isclose(indexed[STRICT_FEATURES].to_numpy(dtype=float), masked[STRICT_FEATURES].to_numpy(dtype=float), equal_nan=True)
        affected = set(indexed.index[different.any(axis=1)])
        schedule = [*SCHEDULE_FEATURES, "home_history_missing", "away_history_missing", "neutral_site"]
        if not _same(indexed[schedule], masked[schedule]):
            raise ValueError("Mask changed schedule or appearance state")
        for seed in settings["seeds"]:
            draw = origins.loc[origins.seed == seed]
            target = indexed.loc[draw.loc[(draw.protocol == "EARLIER") & (draw.role == "test"), "game_id"]].copy().reset_index(drop=True)
            matrices = {}
            for protocol in PROTOCOLS:
                identifiers = draw.loc[(draw.protocol == protocol) & (draw.role == "train"), "game_id"].tolist()
                matrices[protocol] = (masked if protocol == "MASKED" else indexed).loc[identifiers].copy().reset_index(drop=True)
            b, c = matrices["RETROSPECTIVE"], matrices["MASKED"]
            if b.game_id.tolist() != c.game_id.tolist() or not np.array_equal(b.home_win, c.home_win):
                raise ValueError("Retrospective training IDs or labels differ under mask")
            for model in settings["models"]:
                yield {"season": season, "seed": seed, "model": model, "training": matrices,
                       "target": target, "feedback_rows": len(set(b.game_id) & affected)}


def _fit_job(job, configurations, design_commit):
    rows, exposure = [], []
    target = job["target"]
    fixed = target[STRICT_FEATURES].copy(deep=True)
    configuration = configurations[job["season"], job["model"]]
    for protocol, training in job["training"].items():
        probability, metadata = fit_predict(training, target, job["model"], STRICT_FEATURES, configuration)
        metadata.update({"design_commit": design_commit, "configuration_source": "original_strict_earlier_seasons",
                         "target_features_sha256": hashlib.sha256(fixed.to_csv(index=False).encode()).hexdigest(),
                         "training_ids_sha256": hashlib.sha256("\n".join(training.game_id).encode()).hexdigest()})
        rows.append(_records(target, probability, metadata, experiment="matched_protocols", protocol=protocol,
                             recipe="masked_training" if protocol == "MASKED" else "strict", model=job["model"], seed=job["seed"]))
        exposure.append(_exposure(training, target, protocol=protocol, model=job["model"], season=job["season"],
                                  seed=job["seed"], feedback_rows=0 if protocol == "EARLIER" else job["feedback_rows"]))
    if not fixed.equals(target[STRICT_FEATURES]):
        raise ValueError("Target features changed across arms")
    check = pd.DataFrame([{"season_id": job["season"], "seed": job["seed"], "model": job["model"],
                           "masked_mutation_invariant": True, "target_features_identical": True,
                           "matched_retrospective_labels": True, "matched_retrospective_ids": True,
                           "feedback_changed_training_rows": job["feedback_rows"]}])
    return pd.concat(rows, ignore_index=True), check, pd.concat(exposure, ignore_index=True)


def run_enrollment(games, features, enrollment, configurations, settings, *, design_commit):
    """Small direct API for synthetic tests; production uses prepared checkpoints."""
    outputs = [_fit_job(job, configurations, design_commit) for job in _jobs(games, features, enrollment, settings)]
    return tuple(pd.concat([result[index] for result in outputs], ignore_index=True) for index in range(3))


def validate_predictions(predictions, enrollment, configurations, settings):
    keys = ["season_id", "game_id", "seed", "protocol", "model"]
    if predictions.empty or predictions.duplicated(keys).any():
        raise ValueError("Missing or duplicate prediction keys")
    expected = enrollment.loc[enrollment.role == "test", ["target_season", "game_id", "seed", "protocol", "game_date", "home_win"]].rename(columns={"target_season": "season_id"})
    expected = pd.concat([expected.assign(model=model) for model in settings["models"]], ignore_index=True)
    expected = expected.sort_values(keys).reset_index(drop=True)
    actual = predictions.sort_values(keys).reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(actual[[*keys, "game_date", "home_win"]], expected[[*keys, "game_date", "home_win"]], check_dtype=False)
    except AssertionError as error:
        raise ValueError("Actual prediction keys, dates, or outcomes differ from enrollment") from error
    if (not np.isfinite(actual.probability).all() or not actual.probability.between(0, 1).all()
            or not actual.train_count.eq(settings["training_rows"]).all()):
        raise ValueError("Invalid prediction probabilities or training counts")
    for (season, model), group in actual.groupby(["season_id", "model"]):
        if any(json.loads(value) != configurations[season, model] for value in group.configuration.unique()):
            raise ValueError("Prediction configuration differs from original strict setting")
    expected_cutoff = enrollment.loc[enrollment.role == "train"].groupby(["target_season", "seed", "protocol"]).game_date.max()
    for (season, seed, protocol), group in actual.groupby(["season_id", "seed", "protocol"]):
        if not group.fit_cutoff.eq(expected_cutoff[season, seed, protocol]).all():
            raise ValueError("Prediction fit cutoff differs from actual training enrollment")
    return {"prediction_rows": len(actual), "unique_targets": int(actual.game_id.nunique()),
            "fits": int(actual.groupby(["season_id", "seed", "protocol", "model"]).ngroups)}


def _load_source(input_dir):
    input_dir = Path(input_dir)
    _verify_freeze(input_dir)
    games, features = _read_output(input_dir / "games.csv.gz"), _canonical(_read_output(input_dir / "features.csv.gz"))
    splits = pd.concat([_read_output(input_dir / "splits_main.csv.gz"), _read_output(input_dir / "splits_final.csv.gz")])
    p1 = splits.loc[(splits.experiment == "protocol") & (splits.protocol == "P1")]
    pool = set(p1.loc[p1.role == "train", "game_id"])
    p1_test = set(p1.loc[p1.role == "test", "game_id"])
    p4_test = set(splits.loc[(splits.experiment == "protocol") & (splits.protocol == "P4") & (splits.role == "test"), "game_id"])
    recomputed = make_protocol_splits(features)
    original = next(split for split in recomputed if split.protocol == "P1")
    if pool != set(features.iloc[original.train_indices].game_id) or p1_test != set(features.iloc[original.test_indices].game_id):
        raise ValueError("Saved P1 enrollment differs from the frozen split rule")
    expected_p4 = set().union(*(set(features.iloc[split.test_indices].game_id) for split in recomputed if split.protocol == "P4"))
    if p4_test != expected_p4:
        raise ValueError("Saved P4 test enrollment is incomplete or changed")
    shared = p1_test & p4_test
    if len(shared) != 1230:
        raise ValueError("Expected exactly 1,230 shared modern target IDs")
    targets = {season: features.loc[(features.season_id == season) & features.game_id.isin(shared), "game_id"].tolist()
               for season in FORWARD_SEASONS}
    if any(len(values) != 246 for values in targets.values()):
        raise ValueError("Expected 246 shared target IDs in every test season")
    if len(features.loc[features.game_id.isin(pool) & (features.season_id < "22021")]) != 6631:
        raise ValueError("First origin does not have the expected 6,631 eligible earlier rows")
    configurations = _configurations([input_dir / "predictions_main.csv.gz", input_dir / "predictions_final.csv.gz"])
    return games, features, pool, targets, configurations


def _code_hashes():
    return {name: _digest(Path(__file__).with_name(name)) for name in
            ("matched_protocols.py", "same_season.py", "features.py", "experiments.py", "inference.py", "draft.py")}


def prepare(input_dir, output_dir, *, design_commit, pilot=False):
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Prepare requires an absent or empty output directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    with _writer(output_dir):
        _, features, pool, targets, configurations = _load_source(input_dir)
        settings = {"seasons": list(FORWARD_SEASONS[:1] if pilot else FORWARD_SEASONS),
                    "seeds": [42] if pilot else list(SEEDS), "models": list(MODELS), "training_rows": 5000,
                    "pilot": pilot, "pool_order": "ascending_game_id", "rng": "SeedSequence([start_year, seed])",
                    "primary_reps": 6000, "pooled_reps": 6000, "descriptive_reps": 1000, "block_days": 14}
        enrollment = make_enrollment(features, pool, targets, settings)
        validation = validate_enrollment(enrollment, features, pool, targets, settings)
        _atomic_csv(enrollment, output_dir / "enrollment.csv.gz")
        identity = {"design_commit": design_commit, "settings": settings,
                    "inputs_sha256": {name: _digest(input_dir / name) for name in INPUT_NAMES},
                    "code_sha256": _code_hashes(), "lock_sha256": _digest("uv.lock"),
                    "enrollment_sha256": _digest(output_dir / "enrollment.csv.gz"),
                    "configurations": {f"{season}:{model}": value for (season, model), value in configurations.items()}}
        manifest = {"identity": identity, "fingerprint": hashlib.sha256(_json_bytes(identity)).hexdigest(),
                    "input_dir": str(input_dir.resolve()), "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
                    "validation": validation}
        _atomic_json(manifest, output_dir / "manifest.json")
        _atomic_json({"status": "prepared", **validation}, output_dir / "state.json")
    return manifest


def _prepared(output):
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text())
    identity = manifest["identity"]
    if hashlib.sha256(_json_bytes(identity)).hexdigest() != manifest["fingerprint"]:
        raise ValueError("Run identity fingerprint changed")
    input_dir = Path(manifest["input_dir"])
    if any(_digest(input_dir / name) != expected for name, expected in identity["inputs_sha256"].items()):
        raise ValueError("Prepared input bytes changed")
    if identity["code_sha256"] != _code_hashes() or identity["lock_sha256"] != _digest("uv.lock"):
        raise ValueError("Prepared code or dependency lock changed")
    if _digest(output / "enrollment.csv.gz") != identity["enrollment_sha256"]:
        raise ValueError("Recorded enrollment bytes changed")
    games, features, pool, targets, configurations = _load_source(input_dir)
    enrollment = _read(output / "enrollment.csv.gz")
    validate_enrollment(enrollment, features, pool, targets, identity["settings"])
    return manifest, games, features, configurations, enrollment


def _checkpoint(output, job, fingerprint, result=None):
    name = f"{job['season']}-{job['seed']}-{job['model']}"
    folder = Path(output) / "checkpoints"
    paths = [folder / f"{name}-{suffix}.csv.gz" for suffix in ("predictions", "verification", "exposure")]
    meta_path = folder / f"{name}.json"
    if result is not None:
        folder.mkdir(parents=True, exist_ok=True)
        for frame, path in zip(result, paths):
            _atomic_csv(frame, path)
        _atomic_json({"fingerprint": fingerprint, "files": {path.name: _digest(path) for path in paths}}, meta_path)
    if not meta_path.exists():
        return None
    metadata = json.loads(meta_path.read_text())
    if metadata["fingerprint"] != fingerprint or any(not path.exists() or _digest(path) != metadata["files"].get(path.name) for path in paths):
        raise ValueError(f"Stale or corrupt checkpoint {name}")
    return tuple(_read(path) for path in paths)


def run(output_dir):
    output = Path(output_dir)
    with _writer(output):
        manifest, games, features, configurations, enrollment = _prepared(output)
        identity, results = manifest["identity"], []
        settings = identity["settings"]
        _atomic_json({"status": "running", "expected_fits": manifest["validation"]["expected_fits"]}, output / "state.json")
        try:
            for job in _jobs(games, features, enrollment, settings):
                result = _checkpoint(output, job, manifest["fingerprint"])
                if result is None:
                    result = _fit_job(job, configurations, identity["design_commit"])
                    job_enrollment = enrollment.loc[(enrollment.target_season == job["season"]) & (enrollment.seed == job["seed"])]
                    job_settings = {**settings, "seasons": [job["season"]], "seeds": [job["seed"]], "models": [job["model"]]}
                    validate_predictions(result[0], job_enrollment, configurations, job_settings)
                    _checkpoint(output, job, manifest["fingerprint"], result)
                results.append(result)
            predictions, verification, exposure = (pd.concat([result[index] for result in results], ignore_index=True) for index in range(3))
            validation = validate_predictions(predictions, enrollment, configurations, settings)
            for name, frame in (("predictions.csv.gz", predictions), ("verification.csv", verification), ("date_exposure.csv.gz", exposure)):
                _atomic_csv(frame, output / name)
            _atomic_json({"status": "completed", **validation}, output / "state.json")
        except BaseException as error:
            _atomic_json({"status": "failed", "error": str(error)}, output / "state.json")
            raise
    return validation


def validate(output_dir, *, enrollment_only=False):
    output = Path(output_dir)
    manifest, _, _, configurations, enrollment = _prepared(output)
    if enrollment_only:
        return manifest["validation"]
    if json.loads((output / "state.json").read_text()).get("status") != "completed":
        raise ValueError("Run has not finalized all predictions")
    settings = manifest["identity"]["settings"]
    expected_names = {f"{season}-{seed}-{model}.json" for season in settings["seasons"] for seed in settings["seeds"] for model in settings["models"]}
    if {path.name for path in (output / "checkpoints").glob("*.json")} != expected_names:
        raise ValueError("Incomplete or unexpected checkpoint prediction jobs")
    pieces = []
    for season in settings["seasons"]:
        for seed in settings["seeds"]:
            for model in settings["models"]:
                result = _checkpoint(output, {"season": season, "seed": seed, "model": model}, manifest["fingerprint"])
                if result is None:
                    raise ValueError("Missing checkpoint predictions")
                pieces.append(result[0])
    predictions = _read(output / "predictions.csv.gz")
    pd.testing.assert_frame_equal(predictions, pd.concat(pieces, ignore_index=True), check_dtype=False)
    return validate_predictions(predictions, enrollment, configurations, settings)


def summarize(output_dir):
    output = Path(output_dir)
    validate(output)
    manifest = json.loads((output / "manifest.json").read_text())
    settings = manifest["identity"]["settings"]
    predictions = _read(output / "predictions.csv.gz")
    predictions[["log_loss", "brier"]] = probability_losses(predictions.home_win, predictions.probability)[:, :2]
    rows, scores = [], []
    game = ["season_id", "game_id", "game_date"]
    for model, original in predictions.groupby("model"):
        for seed in ["averaged", *settings["seeds"]]:
            selected = original if seed == "averaged" else original.loc[original.seed == seed]
            losses = selected.groupby([*game, "protocol"], as_index=False)[["log_loss", "brier"]].mean()
            wide = losses.pivot(index=game, columns="protocol", values=["log_loss", "brier"]).sort_index()
            context = wide.index.to_frame(index=False)
            for season in ["all", *settings["seasons"]]:
                keep = np.ones(len(context), dtype=bool) if season == "all" else context.season_id.to_numpy() == season
                for metric in ("log_loss", "brier"):
                    values = wide[metric].to_dict("series")
                    contrasts = {"retrospective_total_gain": values["EARLIER"] - values["RETROSPECTIVE"],
                                 "unmasked_feedback_gain": values["MASKED"] - values["RETROSPECTIVE"],
                                 "masked_retrospective_gain": values["EARLIER"] - values["MASKED"]}
                    matrix = np.column_stack([value.to_numpy()[keep] for value in contrasts.values()])
                    pooled = seed == "averaged" and season == "all"
                    reps = settings["pooled_reps"] if pooled else settings["descriptive_reps"]
                    sample = bootstrap_means(context.loc[keep], matrix, reps=reps, block_days=14)
                    bounds = np.quantile(sample, [.025, .975], axis=0)
                    for index, contrast in enumerate(contrasts):
                        primary = model == "logistic" and seed == "averaged" and season == "all" and metric == "log_loss" and index == 0
                        lower, upper = bounds[:, index]
                        rows.append({"model": model, "seed": seed, "season_id": season, "metric": metric,
                                     "contrast": contrast, "n_games": int(keep.sum()), "estimate": matrix[:, index].mean(),
                                     "lower_95": lower, "upper_95": upper, "bootstrap_reps": reps,
                                     "block_days": 14, "primary": primary, "design_commit": manifest["identity"]["design_commit"]})
        for (protocol, season, seed), group in original.groupby(["protocol", "season_id", "seed"]):
            score = probability_losses(group.home_win, group.probability).mean(axis=0)
            scores.append({"model": model, "protocol": protocol, "season_id": season, "seed": seed,
                           "n_games": len(group), "log_loss": score[0], "brier": score[1], "accuracy": score[2]})
    table = pd.DataFrame(rows)
    _atomic_csv(table.loc[table.seed == "averaged"], output / "contrasts.csv")
    _atomic_csv(table.loc[table.seed != "averaged"], output / "seed_contrasts.csv")
    _atomic_csv(table.loc[table.primary], output / "primary_contrast.csv")
    _atomic_csv(pd.DataFrame(scores), output / "forecast_scores.csv")
    exposure = _read(output / "date_exposure.csv.gz")
    columns = [column for column in exposure if column.endswith("_fraction") or column == "feedback_changed_training_rows"]
    _atomic_csv(exposure.groupby(["model", "protocol", "season_id", "seed"], as_index=False)[columns].mean(), output / "exposure_summary.csv")
    _atomic_json({"validated_prediction_rows": len(predictions), "primary_reps": settings["primary_reps"],
                  "pooled_reps": settings["pooled_reps"],
                  "descriptive_reps": settings["descriptive_reps"], "summary_sha256": _digest(output / "contrasts.csv"),
                  "fingerprint": manifest["fingerprint"]}, output / "summary_validation.json")
    return table.loc[table.primary]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "validate", "summarize"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, default=Path("artifacts/draft-v1"))
    parser.add_argument("--design-commit")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--enrollment-only", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        if not args.design_commit:
            parser.error("prepare requires --design-commit")
        result = prepare(args.input_dir, args.output_dir, design_commit=args.design_commit, pilot=args.pilot)["validation"]
    elif args.command == "run":
        result = run(args.output_dir)
    elif args.command == "validate":
        result = validate(args.output_dir, enrollment_only=args.enrollment_only)
    else:
        print(summarize(args.output_dir).to_string(index=False))
        return 0
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
