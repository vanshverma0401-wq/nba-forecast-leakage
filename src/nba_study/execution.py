"""Hash-bound, checkpointed execution without changing the frozen study methods.

Example (cached data only)::

    python -m nba_study.execution historical run --input \
      artifacts/followups/2026-12-07-historical --output artifacts/execution/historical-v1

``prepare``, ``score``, ``verify`` and ``analyze`` are also separate stages.
The generic RunPlan/FoldPlan API supports additional versioned adapters. A fold
callback receives its FoldPlan and returns predictions; completed folds are
reused only after their hashes and exact declared prediction keys validate.

Schema 2 identifies files by logical role and full content hash. Stored paths
are separately checksummed provenance, so unchanged runs can move. Completed
schema 1 artifacts can be verified through a bounded read-only compatibility
bridge; their manifests are never rewritten or adopted for new computation.
"""

from __future__ import annotations

import argparse
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
from importlib.metadata import version
from io import BytesIO
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import warnings
from tempfile import NamedTemporaryFile
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd


PREDICTION_KEY = ("experiment", "protocol", "recipe", "model", "season_id", "game_id", "seed")
ID_TYPES = {"game_id": str, "season_id": str, "home_team_id": str, "away_team_id": str}
SCHEMA_VERSION = 2
_SOURCE_ROOT = (Path.cwd().resolve() if (Path.cwd() / "pyproject.toml").is_file()
                else Path(__file__).resolve().parents[2])
# These exact pre-portability verifier revisions produced the retained v1/v2
# artifacts. Only this verification-layer file may differ under the read-only
# bridge; every scientific source file must still match its original full hash.
LEGACY_VERIFIER_SHA256 = frozenset({
    "2505fa2ff9c17d74921495712db837138a7f0d5a697e2cfadc725b6debe95a77",
    "554d27b7057ea011ce79335ba50a10fa9ce1538b5efae5b8b70de47b80df0505",
})


@dataclass(frozen=True)
class FoldPlan:
    fold_id: str
    training_keys: pd.DataFrame
    expected: pd.DataFrame
    settings: Mapping = field(default_factory=dict)


@dataclass(frozen=True)
class RunPlan:
    experiment: str
    inputs: Mapping[str, Path]
    folds: Sequence[FoldPlan]
    code_files: Mapping[str, Path] = field(default_factory=dict)
    design_files: Mapping[str, Path] = field(default_factory=dict)
    metadata: Mapping = field(default_factory=dict)
    _bound_files: Mapping = field(init=False, repr=False)
    _bound_locations: Mapping = field(init=False, repr=False)

    def __post_init__(self):
        # Bind bytes when the plan is constructed, before it can be prepared or resumed.
        object.__setattr__(self, "_bound_files", {
            "inputs": _files(self.inputs), "code_files": _files(self.code_files),
            "design_files": _files(self.design_files),
        })
        object.__setattr__(self, "_bound_locations", _locations(self))


def _now():
    return datetime.now(timezone.utc).isoformat()


def _json(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _hash(payload):
    return hashlib.sha256(payload).hexdigest()


def _digest(path):
    return _hash(Path(path).read_bytes())


def _csv(frame):
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8")


def _read(path):
    # Retain the frozen reader's numerical path while pandas still supports it.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The 'float_precision' argument is deprecated.*",
                                category=Warning)
        return pd.read_csv(path, dtype=ID_TYPES, low_memory=False, float_precision="round_trip")


def _atomic(path, payload):
    """Publish a durable complete file, never a partially written destination."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
            staging = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staging, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if staging is not None:
            staging.unlink(missing_ok=True)


def _write_frame(path, frame):
    payload = _csv(frame)
    if str(path).endswith(".gz"):
        buffer = BytesIO()
        with gzip.GzipFile(fileobj=buffer, mode="wb", filename="", mtime=0) as stream:
            stream.write(payload)
        payload = buffer.getvalue()
    _atomic(path, payload)


class RunLock(AbstractContextManager):
    """Persistent-inode POSIX writer lock; process death releases ownership."""

    def __init__(self, output):
        self.output, self.stream = Path(output), None

    def __enter__(self):
        self.output.mkdir(parents=True, exist_ok=True)
        self.stream = (self.output / ".writer.lock").open("a+", encoding="utf-8")
        try:
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self.stream.close()
            self.stream = None
            raise RuntimeError(f"Run is already owned by another writer: {self.output}") from error
        except BaseException:
            self.stream.close()
            self.stream = None
            raise
        try:
            self.stream.seek(0)
            self.stream.truncate()
            self.stream.write(_json({"pid": os.getpid(), "hostname": socket.gethostname(),
                                     "acquired_at_utc": _now()}).decode())
            self.stream.flush()
            os.fsync(self.stream.fileno())
        except BaseException:
            self.stream.close()
            self.stream = None
            raise
        return self

    def __exit__(self, *exc):
        if self.stream is not None:
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
            self.stream.close()
        return False


def _normalized(frame):
    columns = [*PREDICTION_KEY, "game_date", "home_win"]
    missing = set(columns) - set(frame)
    if missing:
        raise ValueError(f"Prediction keys/metadata missing columns: {sorted(missing)}")
    result = frame[columns].copy()
    if result.isna().any().any():
        raise ValueError("Prediction keys, dates and outcomes cannot be missing")
    for name in PREDICTION_KEY:
        if name == "seed":
            numeric = pd.to_numeric(result[name], errors="raise")
            if not np.isfinite(numeric).all() or not (numeric == numeric.astype(int)).all():
                raise ValueError("Prediction seeds must be integers")
            result[name] = numeric.astype(int)
        else:
            result[name] = result[name].astype(str)
    result["game_date"] = pd.to_datetime(result.game_date, errors="raise").dt.strftime("%Y-%m-%d")
    result["home_win"] = pd.to_numeric(result.home_win, errors="raise")
    if not result.home_win.isin([0, 1]).all():
        raise ValueError("Prediction outcomes must be zero or one")
    result["home_win"] = result.home_win.astype(int)
    if result.duplicated(list(PREDICTION_KEY)).any():
        raise ValueError("Duplicate prediction keys")
    return result


def validate_predictions(predictions: pd.DataFrame, expected: pd.DataFrame):
    """Reject missing/extra/substituted forecasts, wrong labels and invalid probabilities."""
    observed, declared = _normalized(predictions), _normalized(expected)
    observed_keys = pd.MultiIndex.from_frame(observed[list(PREDICTION_KEY)])
    declared_keys = pd.MultiIndex.from_frame(declared[list(PREDICTION_KEY)])
    missing, extra = declared_keys.difference(observed_keys), observed_keys.difference(declared_keys)
    if len(missing) or len(extra):
        raise ValueError(f"Prediction keys disagree: {len(missing)} missing keys, {len(extra)} extra keys; "
                         f"first missing={list(missing[:2])}, first extra={list(extra[:2])}")
    observed = observed.set_index(list(PREDICTION_KEY)).sort_index()
    declared = declared.set_index(list(PREDICTION_KEY)).sort_index()
    if not observed.equals(declared):
        raise ValueError("Prediction dates/outcomes disagree with declared enrollment")
    if "probability" not in predictions:
        raise ValueError("Prediction probability column is missing")
    probabilities = pd.to_numeric(predictions.probability, errors="raise").to_numpy()
    if not np.isfinite(probabilities).all() or not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Prediction probabilities must be finite and within [0, 1]")


def _path_hint(path):
    """Shareable location hint; absolute user paths remain in memory only."""
    path = Path(path).resolve()
    try:
        return path.relative_to(_SOURCE_ROOT).as_posix()
    except ValueError:
        return path.name


def _locations(plan):
    return {section: {role: str(Path(path).resolve()) for role, path in getattr(plan, section).items()}
            for section in ("inputs", "code_files", "design_files")}


def _files(mapping):
    result = {}
    for name, path in sorted(mapping.items()):
        try:
            result[name] = {"path": _path_hint(path), "sha256": _digest(path)}
        except OSError as error:
            raise ValueError(f"Required file is missing or unreadable for role {name!r}: {_path_hint(path)}") from error
    return result


def _logical_manifest(manifest):
    """Scientific/execution identity excludes locations and acquisition metadata."""
    logical = {name: value for name, value in manifest.items()
               if name not in {"plan_hash", "manifest_sha256", "execution_provenance", "_verification_only"}}
    for section in ("inputs", "code_files", "design_files"):
        logical[section] = {role: {name: value for name, value in record.items() if name != "path"}
                            for role, record in manifest[section].items()}
    return logical


def _validate_manifest_integrity(recorded):
    schema = recorded.get("schema_version")
    if schema == 1:
        original = {name: value for name, value in recorded.items() if name != "plan_hash"}
        if _hash(_json(original)) != recorded.get("plan_hash"):
            raise ValueError("Legacy original manifest checksum/plan hash is invalid")
    elif schema == SCHEMA_VERSION:
        full = {name: value for name, value in recorded.items() if name != "manifest_sha256"}
        if _hash(_json(full)) != recorded.get("manifest_sha256"):
            raise ValueError("Recorded manifest/provenance checksum is invalid")
        if _hash(_json(_logical_manifest(recorded))) != recorded.get("plan_hash"):
            raise ValueError("Recorded logical plan hash is invalid")
    else:
        raise ValueError(f"Unsupported execution manifest schema: {schema!r}")


def _legacy_matches(recorded, current):
    """Compare exact original roles/content after validating the original hash."""
    old, new = _logical_manifest(recorded), _logical_manifest(current)
    old["schema_version"] = SCHEMA_VERSION
    previous = old["code_files"].get("execution.py")
    replacement = new["code_files"].get("execution.py")
    if previous != replacement and previous is not None and replacement is not None:
        if (previous.get("sha256") not in LEGACY_VERIFIER_SHA256
                or replacement.get("sha256") != _digest(Path(__file__))):
            raise ValueError("Legacy verifier code hash is not an explicitly supported revision")
        old["code_files"]["execution.py"] = replacement
    return old == new


def _require_mutable(manifest):
    if manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("_verification_only"):
        raise ValueError("Legacy execution artifacts are verification-only; use their original engine "
                         "to resume, or prepare a new schema 2 run. Original manifests are preserved.")


def _manifest(plan, *, provenance=None):
    if _locations(plan) != plan._bound_locations:
        raise ValueError("Bound input/code/design location changed within the live plan")
    files = {"inputs": _files(plan.inputs), "code_files": _files(plan.code_files),
             "design_files": _files(plan.design_files)}
    if files != plan._bound_files:
        raise ValueError("Bound input/code/design bytes changed after the plan was constructed")
    if not plan.folds or len({f.fold_id for f in plan.folds}) != len(plan.folds):
        raise ValueError("Run must declare unique nonempty folds")
    folds = []
    for fold in plan.folds:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", fold.fold_id):
            raise ValueError(f"Unsafe fold ID: {fold.fold_id!r}")
        expected = _normalized(fold.expected)
        if not len(expected) or not len(fold.training_keys):
            raise ValueError("Fold training and target enrollment must be nonempty")
        spec = {"fold_id": fold.fold_id, "training_rows": len(fold.training_keys),
                "expected_rows": len(expected), "training_sha256": _hash(_csv(fold.training_keys)),
                "expected_sha256": _hash(_csv(expected)), "settings": dict(fold.settings)}
        folds.append({**spec, "fold_hash": _hash(_json(spec))})
    _normalized(pd.concat([f.expected for f in plan.folds], ignore_index=True))
    if provenance is None:
        try:
            revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                               stderr=subprocess.DEVNULL, timeout=5).strip()
        except (OSError, subprocess.SubprocessError):
            revision = None
        provenance = {"git_revision_at_prepare": revision, "recorded_at_utc": _now(),
                      "source_identity": "Exact consumed code hashes, including uncommitted files, are authoritative"}
    payload = {"schema_version": SCHEMA_VERSION, "experiment": plan.experiment,
               **files, "metadata": dict(plan.metadata), "folds": folds,
               "execution_provenance": provenance}
    result = {**payload, "plan_hash": _hash(_json(_logical_manifest(payload)))}
    return {**result, "manifest_sha256": _hash(_json(result))}


def _check_manifest(plan, output, *, declarations=True):
    path = output / "run_manifest.json"
    if not path.is_file():
        raise ValueError("Run has no prepared manifest; run prepare first")
    recorded = json.loads(path.read_text())
    _validate_manifest_integrity(recorded)
    current = _manifest(plan, provenance=recorded.get("execution_provenance"))
    if recorded["schema_version"] == 1:
        if not _legacy_matches(recorded, current):
            raise ValueError("Legacy run manifest changed: logical roles, content hashes, code, design, "
                             "folds or settings do not match")
        if not (output / "completion.json").is_file():
            raise ValueError("Legacy verification requires a complete artifact; incomplete legacy runs "
                             "must resume with their original engine")
        recorded = {**recorded, "_verification_only": {
            "compatibility": "schema-1-immutable-content-verification",
            "original_plan_hash": recorded["plan_hash"], "verification_engine_sha256": _digest(Path(__file__)),
        }}
    elif _logical_manifest(recorded) != _logical_manifest(current):
        raise ValueError("Run manifest changed: inputs, code, design, folds or settings do not match")
    for fold, spec in zip(plan.folds, recorded["folds"], strict=True) if declarations else ():
        for label, expected in (("training", fold.training_keys), ("expected", _normalized(fold.expected))):
            path = output / "declarations" / f"{fold.fold_id}.{label}.csv.gz"
            if not path.is_file() or _hash(gzip.decompress(path.read_bytes())) != spec[f"{label}_sha256"]:
                raise ValueError(f"Declared {label} enrollment changed for fold {fold.fold_id}")
    return recorded


def _state(output, manifest, status, **details):
    _require_mutable(manifest)
    _atomic(output / "state.json", _json({"plan_hash": manifest["plan_hash"], "status": status,
                                         "updated_at_utc": _now(), **details}))


def prepare_run(plan: RunPlan, output):
    """Bind a new directory to an immutable manifest, or validate an identical run."""
    output = Path(output).resolve()
    for path in [*plan.inputs.values(), *plan.code_files.values(), *plan.design_files.values()]:
        if output == Path(path).resolve() or output in Path(path).resolve().parents:
            raise ValueError("Run output cannot contain or replace an input/source file")
    with RunLock(output):
        if (output / "run_manifest.json").exists():
            manifest = _check_manifest(plan, output, declarations=False)
            _require_mutable(manifest)
            fresh = False
        else:
            existing = [p for p in output.iterdir() if p.name != ".writer.lock"]
            if existing:
                raise ValueError(f"Cannot adopt a nonempty unowned run directory: {output}")
            manifest, fresh = _manifest(plan), True
            # Bind ownership before writing declarations, so preparation itself
            # can resume after a process dies. This is not a completion marker.
            _atomic(output / "run_manifest.json", _json(manifest))
            _state(output, manifest, "preparing", completed_folds=[])
        try:
            for fold, spec in zip(plan.folds, manifest["folds"], strict=True):
                for label, frame in (("training", fold.training_keys), ("expected", _normalized(fold.expected))):
                    path = output / "declarations" / f"{fold.fold_id}.{label}.csv.gz"
                    if path.exists():
                        if _hash(gzip.decompress(path.read_bytes())) != spec[f"{label}_sha256"]:
                            raise ValueError(f"Declared {label} enrollment changed for fold {fold.fold_id}")
                    else:
                        _write_frame(path, frame)
            _check_manifest(plan, output)
            state = json.loads((output / "state.json").read_text()) if (output / "state.json").exists() else {}
            if fresh or state.get("status") in {None, "preparing"} or state.get("stage") == "prepare":
                _state(output, manifest, "prepared", completed_folds=[])
        except BaseException as error:
            _state(output, manifest, "failed", stage="prepare", error=f"{type(error).__name__}: {error}")
            raise
        return manifest


def _checkpoint(output, fold, spec, manifest):
    path = output / "checkpoints" / f"{fold.fold_id}.csv.gz"
    metadata_path = path.with_suffix(".json")
    if not metadata_path.exists():
        return None  # An uncommitted orphan file is never trusted as a checkpoint.
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("plan_hash") != manifest["plan_hash"] or metadata.get("fold_hash") != spec["fold_hash"]:
        raise ValueError(f"Checkpoint binding mismatch for {fold.fold_id}")
    if not path.is_file() or _digest(path) != metadata.get("output_sha256"):
        raise ValueError(f"Checkpoint checksum mismatch for {fold.fold_id}")
    frame = _read(path)
    validate_predictions(frame, fold.expected)
    if metadata.get("rows") != len(frame):
        raise ValueError(f"Checkpoint row count mismatch for {fold.fold_id}")
    return frame


def _verify_locked(plan, output, manifest):
    completion_path = output / "completion.json"
    if not completion_path.is_file():
        raise ValueError("Run is not complete: no validated completion manifest")
    completion = json.loads(completion_path.read_text())
    if completion.get("plan_hash") != manifest["plan_hash"]:
        raise ValueError("Completion belongs to another plan")
    expected_folds = [f.fold_id for f in plan.folds]
    if completion.get("folds") != expected_folds:
        raise ValueError("Completion does not contain the complete fold set")
    checkpoints = []
    for fold, spec in zip(plan.folds, manifest["folds"], strict=True):
        frame = _checkpoint(output, fold, spec, manifest)
        if frame is None:
            raise ValueError(f"Incomplete run: missing checkpoint {fold.fold_id}")
        checkpoints.append(frame)
    path = output / "predictions.csv.gz"
    if not path.is_file() or _digest(path) != completion.get("predictions_sha256"):
        raise ValueError("Final predictions checksum mismatch")
    predictions = _read(path)
    validate_predictions(predictions, pd.concat([f.expected for f in plan.folds], ignore_index=True))
    if completion.get("rows") != len(predictions):
        raise ValueError("Final prediction count disagrees with completion manifest")
    # Also bind the merged values/column order to the validated checkpoints.
    if _hash(_csv(pd.concat(checkpoints, ignore_index=True))) != _hash(_csv(predictions)):
        raise ValueError("Final predictions disagree with validated fold checkpoints")
    if manifest.get("_verification_only"):
        predictions.attrs["execution_verification"] = manifest["_verification_only"]
    return predictions


def execute_run(plan: RunPlan, output, score_fold: Callable[[FoldPlan], pd.DataFrame], *, resume=True):
    """Score/reuse validated folds and publish final predictions only when complete."""
    output = Path(output).resolve()
    with RunLock(output):
        manifest = _check_manifest(plan, output)
        _require_mutable(manifest)
        if (output / "completion.json").exists():
            return _verify_locked(plan, output, manifest)
        completed, predictions = [], []
        try:
            _state(output, manifest, "running", completed_folds=[])
            for fold, spec in zip(plan.folds, manifest["folds"], strict=True):
                _check_manifest(plan, output)
                checkpoint = _checkpoint(output, fold, spec, manifest)
                if checkpoint is not None and not resume:
                    raise ValueError("Run already has checkpoints; validated resume is required")
                if checkpoint is None:
                    frame = score_fold(fold)
                    _check_manifest(plan, output)
                    validate_predictions(frame, fold.expected)
                    path = output / "checkpoints" / f"{fold.fold_id}.csv.gz"
                    _write_frame(path, frame)
                    # Validate serialization before publishing the checkpoint sidecar.
                    checkpoint = _read(path)
                    validate_predictions(checkpoint, fold.expected)
                    _atomic(path.with_suffix(".json"), _json({"plan_hash": manifest["plan_hash"],
                            "fold_hash": spec["fold_hash"], "rows": len(checkpoint),
                            "output_sha256": _digest(path)}))
                completed.append(fold.fold_id)
                predictions.append(checkpoint)
                _state(output, manifest, "running", completed_folds=completed)
            merged = pd.concat(predictions, ignore_index=True)
            validate_predictions(merged, pd.concat([f.expected for f in plan.folds], ignore_index=True))
            _check_manifest(plan, output)
            path = output / "predictions.csv.gz"
            _write_frame(path, merged)
            _atomic(output / "completion.json", _json({"plan_hash": manifest["plan_hash"],
                    "folds": completed, "rows": len(merged), "predictions_sha256": _digest(path)}))
            _state(output, manifest, "completed", completed_folds=completed)
            return _verify_locked(plan, output, manifest)
        except BaseException as error:
            _state(output, manifest, "failed", completed_folds=completed,
                   error=f"{type(error).__name__}: {error}")
            raise


def verify_run(plan: RunPlan, output):
    """Read final forecasts only after full manifest, checkpoint and key validation."""
    output = Path(output).resolve()
    with RunLock(output):
        manifest = _check_manifest(plan, output)
        predictions = _verify_locked(plan, output, manifest)
        _verify_analysis(output, manifest)
        return predictions


def _verify_analysis(output, manifest):
    marker = output / "analysis_completion.json"
    directory = output / "analysis"
    if not marker.exists():
        if directory.is_dir() and any(directory.iterdir()):
            raise ValueError("Analysis is incomplete: no validated analysis completion manifest")
        return
    completion = json.loads(marker.read_text())
    if completion.get("plan_hash") != manifest["plan_hash"] or not completion.get("outputs"):
        raise ValueError("Analysis completion manifest does not match this run")
    expected_files = set()
    for record in completion["outputs"].values():
        path = (output / record["file"]).resolve()
        if path.parent != directory.resolve():
            raise ValueError("Analysis completion contains an unsafe output path")
        if not path.is_file() or _digest(path) != record["sha256"]:
            raise ValueError(f"Analysis output checksum mismatch: {path.name}")
        expected_files.add(path)
    if {path.resolve() for path in directory.iterdir()} != expected_files:
        raise ValueError("Analysis directory contains undeclared/stale outputs")


def historical_plan(source) -> RunPlan:
    """Declare the independently expected five-fold historical prediction ledger."""
    from . import historical

    source = Path(source).resolve()
    frozen = historical._verify_freeze(source)
    games, features = historical._read(source / "games.csv.gz"), historical._read(source / "features.csv.gz")
    historical.validate_ledger(games)
    identity = ["game_id", "season_id", "game_date", "home_win"]
    if not games[identity].reset_index(drop=True).equals(features[identity].reset_index(drop=True)):
        raise ValueError("Historical games and feature identity/labels disagree")
    folds, enrollment = [], []
    for split in historical.make_historical_splits(features):
        training, target = features.iloc[split.train_indices], features.iloc[split.test_indices]
        expected = []
        for experiment, recipes, models in (("protocol", ("strict",), ("home_rate", "elo", "logistic", "boosted")),
                                            ("factorial", historical.DESIGN["recipes"], ("logistic", "boosted"))):
            for recipe in recipes:
                for model in models:
                    expected.append(target[identity].assign(experiment=experiment, protocol="P4", recipe=recipe,
                                                             model=model, seed=42))
        settings = {"cohort": historical.DESIGN["cohort"], "design_commit": frozen["design_commit"],
                    "tuning": historical.DESIGN["tuning"], "recipes": historical.DESIGN["recipes"],
                    "fit_cutoff": str(training.game_date.max()), "train_count": len(training)}
        folds.append(FoldPlan(split.season_id, training[identity].reset_index(drop=True),
                              pd.concat(expected, ignore_index=True), settings))
        for role, frame in (("train", training), ("test", target)):
            enrollment.append(frame[["game_id", "season_id", "game_date"]].assign(
                target_season_id=split.season_id, role=role))
    declared = historical._read(source / "splits.csv.gz")
    declared["target_season_id"] = declared.target_season_id.astype(str)
    actual = pd.concat(enrollment, ignore_index=True)[declared.columns]
    if not declared.reset_index(drop=True).equals(actual.reset_index(drop=True)):
        raise ValueError("Historical frozen fold enrollment does not match derived folds")
    if len(folds) != 5 or sum(len(f.expected) for f in folds) != 70908:
        raise ValueError("Historical expectation must contain five folds and 70,908 forecasts")
    inputs = {name: source / name for name in frozen["input_sha256"]}
    inputs["historical_freeze"] = source / "freeze.json"
    # Retain source cache provenance too, although scoring itself consumes only prepared files.
    for path in sorted((source / "data").glob("*/*/manifest.json")):
        manifest = json.loads(path.read_text())
        raw = path.with_name("response.json")
        if _digest(raw) != manifest["sha256"]:
            raise ValueError(f"Historical raw source checksum mismatch: {raw}")
        inputs[str(path.relative_to(source))] = path
        inputs[str(raw.relative_to(source))] = raw
    module = Path(__file__).parent
    code = {name: module / name for name in frozen["code_sha256"]}
    code["execution.py"] = Path(__file__)
    designs = {"historical_addendum": Path("docs/follow-up-methods.md"),
               "dependency_lock": Path("uv.lock")}
    if _digest(designs["historical_addendum"]) != frozen["design_addendum_sha256"]:
        raise ValueError("Historical design differs from its source freeze")
    environment = {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "scipy", "threadpoolctl")}
    environment["python"] = sys.version.split()[0]
    plan = RunPlan("historical-v1", inputs, tuple(folds), code, designs,
                   {"design_commit": frozen["design_commit"], "environment": environment,
                    "methods": "Unchanged historical.py / experiments.py; strict temporal selection per fold"})
    # Recheck after parsing/binding too: changed prepared inputs cannot be adopted
    # between the original freeze check and the new execution manifest.
    historical._verify_freeze(source)
    _manifest(plan)
    return plan


def _historical_scorer(source):
    from . import historical

    # Use the original historical CSV parser to preserve the original numerical path.
    frozen = historical._verify_freeze(Path(source))
    payload = (Path(source) / "features.csv.gz").read_bytes()
    if _hash(payload) != frozen["input_sha256"]["features.csv.gz"]:
        raise ValueError("Historical feature bytes changed before model fitting")
    features = pd.read_csv(BytesIO(payload), compression="gzip", dtype=ID_TYPES, low_memory=False)
    splits = {s.season_id: s for s in historical.make_historical_splits(features)}

    def score_fold(fold):
        split = splits[fold.fold_id]
        train, target = features.iloc[split.train_indices], features.iloc[split.test_indices]
        choices = {model: historical.select_configuration(train, model) for model in ("logistic", "boosted")}
        predictions = []
        for experiment, recipes, models in (("protocol", ("strict",), ("home_rate", "elo", "logistic", "boosted")),
                                            ("factorial", historical.DESIGN["recipes"], ("logistic", "boosted"))):
            for recipe in recipes:
                for model in models:
                    probability, metadata = historical.fit_predict(train, target, model,
                                                                    historical.feature_columns(recipe), choices.get(model))
                    rows = target[["game_id", "season_id", "game_date", "home_win"]].copy()
                    for name, value in {"experiment": experiment, "protocol": "P4", "recipe": recipe,
                                        "model": model, "seed": 42, "cohort": fold.settings["cohort"],
                                        "probability": probability, "design_commit": fold.settings["design_commit"],
                                        **metadata}.items():
                        rows[name] = value
                    predictions.append(rows)
        print(f"Validated historical fold {fold.fold_id}: {len(target):,} games.", flush=True)
        return pd.concat(predictions, ignore_index=True)

    return score_fold


def analyze_historical(plan, output):
    """Keep verification and analysis under the same ownership lock."""
    from .inference import analyze_predictions

    output = Path(output).resolve()
    with RunLock(output):
        manifest = _check_manifest(plan, output)
        predictions = _verify_locked(plan, output, manifest)
        _state(output, manifest, "running", stage="analyze", completed_folds=[f.fold_id for f in plan.folds])
        try:
            tables = analyze_predictions(predictions, simulation_reps=0)
            tables["replication_hypotheses"] = tables["hypotheses"].assign(
                replication_role=tables["hypotheses"].hypothesis.map({"H1": "primary", "H3": "secondary"}))
            names = {f"{name}.csv" for name in tables}
            directory = output / "analysis"
            if directory.exists():
                for path in directory.iterdir():
                    if path.name in names:
                        continue
                    if path.is_file() and any(path.name.startswith(f".{name}.") for name in names):
                        path.unlink()  # Unpublished NamedTemporaryFile left by SIGKILL.
                    else:
                        raise ValueError(f"Analysis contains undeclared/stale output: {path.name}")
            (output / "analysis_completion.json").unlink(missing_ok=True)
            files = {}
            for name, frame in tables.items():
                path = output / "analysis" / f"{name}.csv"
                _write_frame(path, frame)
                files[name] = {"file": str(path.relative_to(output)), "sha256": _digest(path)}
            _check_manifest(plan, output)
            _atomic(output / "analysis_completion.json", _json({"plan_hash": manifest["plan_hash"], "outputs": files}))
            _verify_analysis(output, manifest)
            _state(output, manifest, "completed", stage="analyze", completed_folds=[f.fold_id for f in plan.folds])
            return tables
        except BaseException as error:
            _state(output, manifest, "failed", stage="analyze", error=f"{type(error).__name__}: {error}")
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("historical",))
    parser.add_argument("stage", choices=("prepare", "score", "verify", "analyze", "run"))
    parser.add_argument("--input", type=Path, default=Path("artifacts/followups/2026-12-07-historical"))
    parser.add_argument("--output", type=Path, help="New isolated execution directory; original outputs remain untouched")
    parser.add_argument("--predictions", type=Path, help="verify an external historical file against declared keys")
    args = parser.parse_args(argv)
    plan = historical_plan(args.input)
    if args.stage == "verify" and args.predictions:
        validate_predictions(_read(args.predictions), pd.concat([f.expected for f in plan.folds], ignore_index=True))
        print("Historical predictions contain all 70,908 declared keys with matching labels/dates.")
        return 0
    if args.output is None:
        parser.error("--output is required for execution stages")
    source, output = args.input.resolve(), args.output.resolve()
    if source == output or source in output.parents or output in source.parents:
        parser.error("use an isolated output directory outside the original historical directory")
    if args.stage in ("prepare", "run"):
        prepare_run(plan, output)
    if args.stage in ("score", "run"):
        execute_run(plan, output, _historical_scorer(source))
    if args.stage == "verify":
        predictions = verify_run(plan, output)
        print(f"Verified {len(predictions):,} predictions and all five complete folds.", flush=True)
    if args.stage in ("analyze", "run"):
        analyze_historical(plan, output)
    if args.stage == "run":
        predictions = verify_run(plan, output)
        print(f"Verified {len(predictions):,} predictions, all five folds and completed analysis.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
