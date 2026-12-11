#!/usr/bin/env python3
"""Reproduce the execution work in an isolated checkout with HTTP disabled."""

import argparse
from datetime import datetime, timezone
from decimal import Decimal
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from verify_clean_draft import FILES, checksum
from nba_study.datasets import YEARS, season_name


ROOT = Path(__file__).resolve().parents[1]
FOLLOWUPS = Path("artifacts/followups")
TAG = "2026-12-07-"
DESIGN = "92c3913"
RTOL, ATOL = 1e-11, 1e-12
CROSS_PLATFORM_ATOL = 1e-6
# These are discrete even when a missing value makes pandas write them as floats.
INTEGER_FLOAT_COLUMNS = {"count", "block_days", "eligible_test_games", "full_test_games",
                         "feedback_changed_training_rows",
                         "home_previous_players", "away_previous_players", "home_rest", "away_rest",
                         "training_seasons", "seed", "prior", "home_win", "home_points", "away_points"}
FLOAT_TEXT = r"[+-]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|inf)"
SMOKE_TESTS = ["tests/test_execution.py", "tests/test_execution_comparison.py", "tests/test_execution_followups.py",
               "tests/test_short_window_coverage.py", "tests/test_matched_protocols.py",
               "tests/test_pregame_replay.py", "tests/test_pregame_live.py",
               "tests/test_pregame_live_hardening.py"]
ID_TYPES = {column: str for column in ("game_id", "season_id", "target_season_id", "team_id",
                                      "home_team_id", "away_team_id", "fold_id", "origin")}
TABLES = {
    "historical": ("predictions.csv.gz",),
    "timing": ("timing_enrollment.csv.gz", "timing_feature_sources.csv.gz", "timing_predictions.csv.gz",
               "timing_contrasts.csv", "timing_eligibility.csv", "timing_gains.csv", "timing_scores.csv", "timing_weights.csv"),
    "same-season": ("enrollment.csv.gz", "predictions.csv.gz", "split_manifest.csv.gz", "summary.csv",
                    "verification.csv", "forecast_scores.csv"),
    "short-window-coverage": ("target_calendar.csv", "simulation_targets.csv", "coverage.csv", "observed_sensitivity.csv"),
    "matched-protocols": ("enrollment.csv.gz", "predictions.csv.gz", "verification.csv", "date_exposure.csv.gz",
                          "contrasts.csv", "seed_contrasts.csv", "primary_contrast.csv", "forecast_scores.csv",
                          "exposure_summary.csv"),
    "pregame-replay": ("pregame_features.csv.gz", "predictions.csv.gz"),
}
HISTORICAL_TABLES = tuple(f"{name}.csv" for name in
                          ("bootstrap", "brier_decomposition", "calibration", "classification", "dm", "factorial_by_season",
                           "factorial_ranking", "hypotheses", "hypothesis_sensitivity", "precision_recall", "protocol_gap",
                           "replication_hypotheses", "retrospective_draws", "scores", "scores_by_season", "simulation"))
REFERENCE_DIRS = {"matched-protocols": FOLLOWUPS / (TAG + "matched-protocols-locked")}

# Installed only in the fresh execution subprocesses, after environment setup.
OFFLINE_GUARD = '''
import os
import socket
import sys

def prohibit_network(event, args):
    if event == "socket.getaddrinfo":
        host = args[0]
    elif event == "socket.connect" and args[0].family in (socket.AF_INET, socket.AF_INET6):
        host = args[1][0]
    else:
        return
    if host in (None, "localhost", "127.0.0.1", "::1", socket.gethostname()):
        return
    with open(os.environ["NBA_EXECUTION_NETWORK_LOG"], "a", encoding="utf-8") as log:
        log.write(f"{event} {host}\\n")
    raise RuntimeError(f"Offline execution attempted network access to {host}")

sys.addaudithook(prohibit_network)
'''


def offline_env(directory, source):
    guard = directory / "offline"
    guard.mkdir()
    (guard / "sitecustomize.py").write_text(OFFLINE_GUARD)
    log = directory / "network-attempts.log"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(guard), str(source / "src")]),
               NBA_EXECUTION_NETWORK_LOG=str(log), KERAS_BACKEND="jax", JAX_PLATFORMS="cpu",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return env, log


def compare_tables(reference, actual):
    if checksum(reference) == checksum(actual):
        return "identical content"
    left = pd.read_csv(reference, dtype=ID_TYPES, low_memory=False, float_precision="round_trip")
    right = pd.read_csv(actual, dtype=ID_TYPES, low_memory=False, float_precision="round_trip")
    if left.shape != right.shape or not left.columns.equals(right.columns):
        raise ValueError(f"Output shape or columns differ for {reference.name}")
    numerical = list(left.select_dtypes(include="number").columns)
    exact = [name for name in left if name not in numerical]
    if (not left[exact].equals(right[exact])
            or not np.allclose(left[numerical], right[numerical], rtol=RTOL, atol=ATOL, equal_nan=True)):
        raise ValueError(f"Output values differ for {reference.name}")
    exact_counts = [name for name in numerical if pd.api.types.is_integer_dtype(left[name])]
    if not left[exact_counts].equals(right[exact_counts]):
        raise ValueError(f"Integer output keys or counts differ for {reference.name}")
    return "values agree to tolerance"


def _continuous_differences(left, right):
    values, actual = left.to_numpy(dtype=float), right.to_numpy(dtype=float)
    if not (np.isfinite(values).all() and np.isfinite(actual).all()):
        raise ValueError("changed nonfinite value")
    with np.errstate(over="ignore"):
        differences = np.abs(values - actual)
    if not np.isfinite(differences).all():
        raise ValueError("absolute difference is too large to represent")
    # Check close calls using the published decimal values. Binary conversion and
    # subtraction can place a difference exactly at the cutoff on either side.
    roundoff = 4 * np.finfo(float).eps * np.maximum(1, np.maximum(np.abs(values), np.abs(actual)))
    near_cutoff = np.flatnonzero(np.abs(differences - CROSS_PLATFORM_ATOL) <= roundoff)
    exact_cutoff = Decimal(str(CROSS_PLATFORM_ATOL))
    for index in near_cutoff:
        difference = abs(Decimal(left.iat[index]) - Decimal(right.iat[index]))
        differences[index] = float(difference)
        if difference > exact_cutoff and differences[index] <= CROSS_PLATFORM_ATOL:
            differences[index] = np.nextafter(CROSS_PLATFORM_ATOL, np.inf)
    return differences


class CrossPlatformMismatch(ValueError):
    def __init__(self, reference, record, mismatches):
        self.evidence = {**record, "comparison": "mismatch", "mismatches": mismatches}
        details = ", ".join(f"{name} ({reason})" for name, reason in mismatches.items())
        super().__init__(f"Cross-platform output differs for {reference}: {details}")


def compare_cross_platform_tables(reference, actual):
    reference_hash, actual_hash = checksum(reference), checksum(actual)
    record = {"comparison": "identical content", "reference_sha256": reference_hash,
              "actual_sha256": actual_hash, "max_absolute_difference": 0.0,
              "continuous_differences": {}}
    if reference_hash == actual_hash:
        return record
    left = pd.read_csv(reference, dtype=str, keep_default_na=False, low_memory=False)
    right = pd.read_csv(actual, dtype=str, keep_default_na=False, low_memory=False)
    if left.shape != right.shape or not left.columns.equals(right.columns):
        raise CrossPlatformMismatch(reference, record, {"table": "shape or columns differ"})
    mismatches = {}
    for name in left:
        expected, observed = left[name], right[name]
        changed = expected.ne(observed)
        if not changed.any():
            continue
        present = expected.ne("")
        reference_values = expected[present]
        # Decide type from the reference so a change cannot turn an exact column
        # into a continuous one. Preserve IDs as text, including leading zeros.
        if (name in ID_TYPES or name in INTEGER_FLOAT_COLUMNS or name.startswith("n_")
                or name.endswith(("_id", "_count"))
                or name == "threshold" and reference.name in {"hypotheses.csv", "replication_hypotheses.csv"}
                or reference_values.str.fullmatch(r"[+-]?\d+").all()
                or not reference_values.str.fullmatch(FLOAT_TEXT).all()):
            mismatches[name] = f"{int(changed.sum())} exact values differ"
            continue
        if not present.equals(observed.ne("")):
            mismatches[name] = "missingness differs"
            continue
        try:
            differences = _continuous_differences(expected[changed], observed[changed])
        except ValueError as error:
            mismatches[name] = str(error)
            continue
        maximum = float(differences.max())
        if maximum > CROSS_PLATFORM_ATOL:
            mismatches[name] = f"absolute difference {maximum:.17g} exceeds {CROSS_PLATFORM_ATOL}"
        if maximum:
            record["continuous_differences"][name] = {
                "changed_values": int(np.count_nonzero(differences)), "max_absolute_difference": maximum}
            record["max_absolute_difference"] = max(record["max_absolute_difference"], maximum)
    if mismatches:
        raise CrossPlatformMismatch(reference, record, mismatches)
    record["comparison"] = "values agree to tolerance"
    return record


def smoke(root=ROOT):
    with TemporaryDirectory(prefix="nba-smoke-") as directory:
        env, log = offline_env(Path(directory), root)
        subprocess.run([sys.executable, "-m", "pytest", "-q", *SMOKE_TESTS], cwd=root, env=env, check=True)
        if log.exists():
            raise ValueError(f"The smoke test attempted network access:\n{log.read_text()}")


def verify_modern_caches(data):
    inputs = {}

    def check(path, manifest):
        expected = json.loads(manifest.read_text())["sha256"]
        actual = checksum(path)
        if actual != expected:
            raise ValueError(f"Cached modern input hash differs for {path.relative_to(data)}")
        inputs[path.relative_to(data).as_posix()] = actual

    for year in YEARS:
        season = season_name(year)
        for name in ("nba_stats", "nba_schedule"):
            root = data / "raw" / name / season
            manifest = root / "manifest.json"
            if manifest.is_file():
                check(root / "response.json", manifest)
                break
        else:
            raise ValueError(f"No cached team ledger for {season}")
        players = data / "raw/nba_players" / season
        sidecar = players / "response.manifest.json"
        check(players / "response.json", sidecar if sidecar.is_file() else players / "manifest.json")

    venues = data / "interim/venue_schedule"
    for path in sorted(venues.glob("????.json")):
        check(path, path.with_suffix(".manifest.json"))
    for path in sorted((data / "interim/official_boxscores").glob("*.json")):
        if path.stem.isdigit():
            check(path, path.with_suffix(".manifest.json"))
    coords = venues / "geonames-cities15000.zip"
    check(coords, coords.with_suffix(".manifest.json"))
    return inputs


def _run_pipeline(checkout, invoke, compare):
    def module(name, *args):
        invoke("-m", f"nba_study.{name}", *map(str, args))

    for stage in ("prepare", "freeze", "main", "final", "extensions", "neural", "results", "report"):
        module("draft", stage)
    compare(Path("artifacts/draft-v1"), Path("artifacts/draft-v1"), FILES)

    historical = FOLLOWUPS / (TAG + "historical")
    historical_run = Path("artifacts/execution/historical-clean")
    shutil.copytree(ROOT / historical / "data", checkout / historical / "data")
    for stage in ("prepare", "freeze"):
        module("historical", stage, "--output", historical, "--design-commit", "0b12c24")
    module("execution", "historical", "run", "--input", historical, "--output", historical_run)
    compare(historical, historical_run, TABLES["historical"])
    compare(historical, historical_run / "analysis", HISTORICAL_TABLES)
    shutil.copy2(checkout / historical_run / "predictions.csv.gz", checkout / historical / "predictions.csv.gz")

    timing = FOLLOWUPS / (TAG + "timing")
    module("execution_followups", "timing", "run", "--output", timing)
    convert_timing = (
        "from pathlib import Path; import sys; "
        "from nba_study.execution_followups import execution, native_predictions; "
        "root = Path(sys.argv[1]); "
        "native_predictions(execution._read(root / 'predictions.csv.gz'), 'timing').to_csv("
        "root / 'timing_predictions.csv.gz', index=False)"
    )
    invoke("-c", convert_timing, str(timing))
    compare(timing, timing / "preparation", TABLES["timing"][:2])
    compare(timing, timing, TABLES["timing"][2:3])
    compare(timing, timing / "analysis", TABLES["timing"][3:])

    same_season = FOLLOWUPS / (TAG + "same-season")
    module("same_season")
    compare(same_season, same_season, TABLES["same-season"])
    same_season_run = Path("artifacts/execution/same-season-clean")
    module("execution_followups", "same-season", "run", "--output", same_season_run)
    compare(same_season, same_season_run, ("predictions.csv.gz",))
    compare(same_season, same_season_run / "preparation", ("enrollment.csv.gz",))
    compare(same_season, same_season_run / "analysis", ("summary.csv", "verification.csv", "forecast_scores.csv"))

    coverage = FOLLOWUPS / (TAG + "short-window-coverage")
    module("short_window_coverage", "--audit-dir", same_season, "--games", "artifacts/draft-v1/games.csv.gz",
           "--output-dir", coverage, "--design-commit", DESIGN)
    compare(coverage, coverage, TABLES["short-window-coverage"])

    matched = FOLLOWUPS / (TAG + "matched-protocols")
    module("matched_protocols", "prepare", "--input-dir", "artifacts/draft-v1", "--output-dir", matched,
           "--design-commit", DESIGN)
    for stage in ("run", "validate", "summarize"):
        module("matched_protocols", stage, "--output-dir", matched)
    compare(REFERENCE_DIRS["matched-protocols"], matched, TABLES["matched-protocols"])

    replay = FOLLOWUPS / (TAG + "pregame-replay")
    module("pregame_replay")
    compare(replay, replay, TABLES["pregame-replay"])


def verify_clean(revision, uv, report, *, cross_platform=False):
    if report.exists():
        raise ValueError("Choose a new file with --report to preserve the completed verification")
    expected = [ROOT / "artifacts/draft-v1" / name for name in FILES]
    expected += [ROOT / REFERENCE_DIRS.get(key, FOLLOWUPS / (TAG + key)) / name
                 for key, names in TABLES.items() for name in names]
    expected += [ROOT / FOLLOWUPS / (TAG + "historical") / name for name in HISTORICAL_TABLES]
    missing = [str(path.relative_to(ROOT)) for path in expected if not path.is_file()]
    if missing:
        raise ValueError(f"Complete the reference runs before starting a clean reproduction. Missing {missing}.")
    report.parent.mkdir(parents=True, exist_ok=True)
    log_path = report.with_suffix(".log")
    if log_path.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        log_path = log_path.with_stem(f"{log_path.stem}-{stamp}")
    start = perf_counter()
    compared = []
    with TemporaryDirectory(prefix="nba-clean-execution-") as folder, log_path.open("w", encoding="utf-8") as log:
        directory = Path(folder)
        checkout = directory / "checkout"
        subprocess.run(["git", "worktree", "add", "--detach", str(checkout), revision], cwd=ROOT,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
        try:
            shutil.copytree(ROOT / "data", checkout / "data", dirs_exist_ok=True)
            cached_inputs = verify_modern_caches(checkout / "data")
            sync = [str(uv), "sync", "--locked", "--no-editable", "--extra", "neural", "--python", sys.executable]
            subprocess.run(sync, cwd=checkout, stdout=log, stderr=subprocess.STDOUT, check=True)
            env, network_log = offline_env(directory, checkout)
            python = checkout / ".venv/bin/python"

            def invoke(*args):
                log.write(f"$ {' '.join(args)}\n")
                log.flush()
                subprocess.run([str(python), *args], cwd=checkout, env=env, stdout=log, stderr=subprocess.STDOUT,
                               check=True)
                if network_log.exists():
                    raise ValueError(f"Execution attempted network access:\n{network_log.read_text()}")

            def compare(reference, actual, names):
                matched = 0
                for name in names:
                    path = reference / name
                    reference_file, actual_file = ROOT / path, checkout / actual / name
                    if cross_platform:
                        try:
                            evidence = compare_cross_platform_tables(reference_file, actual_file)
                        except CrossPlatformMismatch as error:
                            evidence = error.evidence
                        except (OSError, ValueError) as error:
                            evidence = {"comparison": "mismatch", "mismatches": {"table": str(error)}}
                    else:
                        evidence = {"comparison": compare_tables(reference_file, actual_file)}
                    compared.append({"path": str(path), **evidence})
                    matched += evidence["comparison"] != "mismatch"
                    if cross_platform:
                        log.write(json.dumps(compared[-1]) + "\n")
                print(f"Verified {matched} of {len(names)} outputs from {reference}.", flush=True)

            _run_pipeline(checkout, invoke, compare)
            invoke("-m", "pytest", "-q", "-rs")
            metadata = {"revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip(),
                        "platform": f"{platform.system()} {platform.machine()}", "python": platform.python_version(),
                        "network_attempts": 0, "elapsed_seconds": round(perf_counter() - start, 2),
                        "modern_source_sha256": cached_inputs,
                        "comparison_mode": "strict", "verified": True,
                        "numeric_tolerance": {"rtol": RTOL, "atol": ATOL}, "compared": compared}
            if cross_platform:
                mismatches = sum(item["comparison"] == "mismatch" for item in compared)
                metadata.update(comparison_mode="cross-platform", verified=not mismatches,
                                failed_comparisons=mismatches,
                                numeric_tolerance={"rtol": 0.0, "atol": CROSS_PLATFORM_ATOL, "inclusive": True},
                                max_absolute_difference=max(item.get("max_absolute_difference", 0.0)
                                                            for item in compared))
            report.write_text(json.dumps(metadata, indent=2) + "\n")
            if not metadata["verified"]:
                raise ValueError(f"{mismatches} of {len(compared)} output comparisons failed. "
                                 f"Diagnostic at {report}.")
            print(f"Matched {len(compared)} tables in a clean offline checkout. Report at {report}.")
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"A clean execution stage failed. See {log_path}.") from error
        finally:
            subprocess.run(["git", "worktree", "remove", "--force", str(checkout)], cwd=ROOT,
                           stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run focused tests with HTTP blocked")
    parser.add_argument("--cross-platform", action="store_true",
                        help="Allow an absolute difference up to 1e-6 in continuous results")
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--uv", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.smoke:
        if args.cross_platform:
            parser.error("--cross-platform requires the full reproduction")
        smoke()
        return
    local = ROOT / ".tools/uv-env/bin/uv"
    uv = args.uv or (local if local.is_file() else shutil.which("uv"))
    if not uv or not Path(uv).is_file():
        parser.error("Install uv or provide its path via --uv")
    default = ROOT / "artifacts/revision-checks" / ("clean_execution_cross_platform.json"
                                                  if args.cross_platform else "clean_execution.json")
    if args.report is None and default.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        default = default.with_stem(f"{default.stem}-{stamp}")
    verify_clean(args.revision, Path(uv).resolve(), (args.report or default).resolve(),
                 cross_platform=args.cross_platform)


if __name__ == "__main__":
    main()
