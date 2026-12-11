"""Run draft v1 in a clean Git checkout and compare it with the original run."""
import argparse
from hashlib import sha256
import gzip
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


FILES = (
    "data_provenance.csv", "declared_test_ids.csv", "source_coverage.csv", "features.csv.gz",
    "splits_main.csv.gz", "splits_final.csv.gz", "predictions_main.csv.gz", "predictions_final.csv.gz",
    "predictions_neural.csv.gz", "predictions_extensions.csv.gz", "hypotheses.csv", "scores.csv",
    "factorial_by_season.csv", "simulation.csv",
)


def checksum(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as file:
            return sha256(file.read()).hexdigest()
    return sha256(path.read_bytes()).hexdigest()


def compare(reference, rerun, name):
    if checksum(reference / name) == checksum(rerun / name):
        return "identical content"
    if not name.startswith(("features.", "predictions_", "hypotheses.", "scores.", "factorial_by_season.")):
        return "differs"
    types = {"game_id": str, "season_id": str, "home_team_id": str, "away_team_id": str}
    first = pd.read_csv(reference / name, dtype=types, low_memory=False)
    second = pd.read_csv(rerun / name, dtype=types, low_memory=False)
    if first.shape != second.shape or not first.columns.equals(second.columns):
        return "differs"
    numerical = list(first.select_dtypes(include="number").columns)
    other = [field for field in first if field not in numerical]
    if first[other].equals(second[other]) and np.allclose(first[numerical], second[numerical],
                                                          rtol=1e-11, atol=1e-12, equal_nan=True):
        return "values agree to numerical tolerance"
    return "differs"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default="2ebee79")
    parser.add_argument("--uv", type=Path)
    args = parser.parse_args()
    root = Path.cwd()
    local_uv = root / ".tools/uv-env/bin/uv"
    uv = args.uv or (local_uv if local_uv.is_file() else Path(shutil.which("uv") or ""))
    if not uv.is_file():
        parser.error("provide a uv executable with --uv")
    uv = uv.resolve()
    python = root / ".venv/bin/python"
    if not python.is_file():
        parser.error("create the study's locked environment before running this check")
    output = root / "artifacts/revision-checks"
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / "clean_rerun.log"
    with TemporaryDirectory(prefix="nba-clean-reproduction-") as directory, log_path.open("w", encoding="utf-8") as log:
        checkout = Path(directory) / "checkout"
        env = dict(os.environ, PATH=str(uv.parent) + os.pathsep + os.environ["PATH"],
                   KERAS_BACKEND="jax", JAX_PLATFORMS="cpu")

        def run(argv, cwd):
            subprocess.run(argv, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

        run(["git", "worktree", "add", "--detach", str(checkout), args.revision], root)
        print(f"Clean worktree created for {args.revision}. Log: {log_path}", flush=True)
        try:
            shutil.copytree(root / "data", checkout / "data", dirs_exist_ok=True)
            log.write("Copied existing source caches into an isolated worktree.\n")
            log.flush()
            run([str(uv), "sync", "--locked", "--no-editable", "--extra", "neural", "--python", str(python)], checkout)
            run(["make", "UV=uv", "test", "draft"], checkout)
            mismatches = []
            for name in FILES:
                rerun = checkout / "artifacts/draft-v1"
                verdict = compare(root / "artifacts/draft-v1", rerun, name)
                log.write(f"{name}: {verdict}\n")
                if verdict == "differs":
                    mismatch_dir = output / "clean-rerun-diffs"
                    mismatch_dir.mkdir(exist_ok=True)
                    shutil.copyfile(rerun / name, mismatch_dir / name)
                    mismatches.append(name)
            log.flush()
            if mismatches:
                print(f"Compared {len(FILES)} files. Differences: {mismatches}. See {log_path}")
                return 1
            print(f"Clean-checkout pipeline completed. Compared all {len(FILES)} files. See {log_path}")
            return 0
        finally:
            run(["git", "worktree", "remove", "--force", str(checkout)], root)


if __name__ == "__main__":
    raise SystemExit(main())
