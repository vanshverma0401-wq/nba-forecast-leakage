#!/usr/bin/env python3
"""Bundle the executable study and aggregate results into a local review ZIP."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROOF = ROOT / "artifacts/revision-checks/clean_execution.json"
CORE_FILES = (".python-version", "pyproject.toml", "uv.lock", "Makefile", "ANALYSIS_PLAN.md",
              "docs/feature-availability.md", "docs/follow-up-methods.md",
              "scripts/verify_clean_draft.py",
              "scripts/verify_clean_execution.py", "scripts/build_execution_release.py",
              "scripts/compare_archived_platform_deltas.py",
              "scripts/render_writing_sample.py")
AGGREGATES = {
    "historical": ("replication_hypotheses.csv", "hypothesis_sensitivity.csv"),
    "timing": ("timing_contrasts.csv", "timing_eligibility.csv"),
    "same-season": ("summary.csv",),
    "short-window-coverage": ("coverage.csv", "observed_sensitivity.csv"),
    "matched-protocols": ("primary_contrast.csv", "contrasts.csv", "exposure_summary.csv"),
}
QUICKSTART = """# NBA evaluation study execution package

Set up the locked Python environment with `uv sync --locked --no-editable`, then run `make execution-smoke`.
The command uses synthetic fixtures to check failure recovery, the paired-loss simulation, the matched training
comparison, and outcome-free pregame execution. The smoke test blocks network access after setup.

The aggregate evidence in `results/` comes from the full NBA runs. For full scientific reproduction, use the
workspace's verified source caches and Git history with `make verify-execution`. The ZIP contains code, tests,
design settings, aggregate tables, and file hashes. The NBA source records and game-level predictions are stored
in the private workspace. The design records and timing rules explain the forecast information boundaries.
The verification records are under `results/verification/`.
"""


UBUNTU_DIAGNOSTICS = ("ubuntu-extraction.log", "ubuntu-native-refit.json",
                      "ubuntu-fitted-model-replay.json", "ubuntu_per_model_deltas.json")
DIAGNOSTIC_TOLERANCE = {"rtol": 0.0, "atol": 1e-6, "inclusive": True}


def _validate_cross_platform_tolerance(proof):
    if (proof.get("numeric_tolerance") != DIAGNOSTIC_TOLERANCE
            or not 0 <= proof.get("max_absolute_difference", float("inf")) <= DIAGNOSTIC_TOLERANCE["atol"]):
        raise ValueError("The cross-platform release proof exceeds the absolute tolerance or lacks its declaration")


def validate_cross_platform_proof(reference, proof):
    if proof.get("comparison_mode") != "cross-platform" or proof["platform"] == reference["platform"]:
        raise ValueError("The additional proof must be a cross-platform run on a different platform")
    _validate_cross_platform_tolerance(proof)
    if (proof.get("modern_source_sha256") != reference.get("modern_source_sha256")
            or [row["path"] for row in proof["compared"]] != [row["path"] for row in reference["compared"]]):
        raise ValueError("The two execution proofs must use the same reference tables and cached NBA inputs")


def _read_proof(proof_path, revision):
    content = proof_path.read_bytes()
    proof = json.loads(content)
    if (proof["network_attempts"] or not proof["compared"] or not proof.get("verified", True)
            or proof.get("failed_comparisons")
            or any(row.get("comparison") == "mismatch" for row in proof["compared"])):
        raise ValueError("The release requires a completed offline reproduction")
    mode = proof.get("comparison_mode")
    if mode == "cross-platform":
        _validate_cross_platform_tolerance(proof)
    # Earlier Darwin evidence used the model-source scope recorded by its
    # release builder. Newly issued proofs also bind all shipped core files.
    scope = CORE_FILES if mode else ("uv.lock", "pyproject.toml", "ANALYSIS_PLAN.md")
    sources = subprocess.run(["git", "diff", "--quiet", proof["revision"], revision,
                              "--", "src", "tests", *scope], cwd=ROOT)
    if sources.returncode:
        raise ValueError(f"The release source differs from the clean execution revision for {proof_path}")
    return proof, content


def _check_diagnostic_revisions(revision, native_revision, extraction_revision):
    for ancestor in (native_revision, extraction_revision):
        if not re.fullmatch(r"[0-9a-f]{40}", ancestor) or subprocess.run(
            ["git", "merge-base", "--is-ancestor", ancestor, revision], cwd=ROOT
        ).returncode:
            raise ValueError("Ubuntu diagnostic revision is not an ancestor of the release")

    # Operational pilot fixes can follow the native study run. All other study
    # source, the design and the locked dependencies must still match that run.
    scope = ("src", ":(exclude)src/nba_study/pregame_live.py", "ANALYSIS_PLAN.md", "uv.lock", "pyproject.toml")
    if subprocess.run(["git", "diff", "--quiet", native_revision, revision, "--", *scope], cwd=ROOT).returncode:
        raise ValueError("Study source differs from the Ubuntu native refit")


def collect_ubuntu_diagnostics(directory, revision, reference):
    """Attach scoped Ubuntu evidence independently of the passing release proof."""
    files = {name: (directory / name).read_bytes() for name in UBUNTU_DIAGNOSTICS}
    log = files["ubuntu-extraction.log"].decode()
    native, replay, deltas = (json.loads(files[name]) for name in UBUNTU_DIAGNOSTICS[1:])
    extraction_revision = re.search(r"(?m)^Release revision ([0-9a-f]{40})$", log)
    if (not extraction_revision or not re.search(r"(?m)^ZIP SHA-256 [0-9a-f]{64}$", log)
            or "Ubuntu 24.04" not in log or not re.search(r"\b[1-9]\d* passed\b", log)):
        raise ValueError("Ubuntu extraction log lacks its archive identity or passing fixture result")
    _check_diagnostic_revisions(revision, native["revision"], extraction_revision[1])

    failed = {Path(row["path"]).name: row["reference_sha256"] for row in native["compared"]
              if row["comparison"] == "mismatch"}
    if (native["comparison_mode"] != "cross-platform" or native["verified"] is not False
            or not failed or native["failed_comparisons"] != len(failed) or native["network_attempts"]
            or not native["platform"].startswith("Linux ") or native["numeric_tolerance"] != DIAGNOSTIC_TOLERANCE
            or native["modern_source_sha256"] != reference["modern_source_sha256"]
            or [row["path"] for row in native["compared"]] != [row["path"] for row in reference["compared"]]):
        raise ValueError("Ubuntu native refit diagnostic does not match the release's study inputs and tables")

    if (replay["source_revision"] != native["revision"] or replay["platform"] != native["platform"]
            or replay["model_fits"] != 0 or replay["numeric_atol"] != DIAGNOSTIC_TOLERANCE["atol"]
            or replay["tables"].keys() != failed.keys()
            or any(row["reference_sha256"] != failed[name] or row["comparison"] == "mismatch"
                   or not 0 <= row["max_absolute_difference"] <= replay["numeric_atol"]
                   for name, row in replay["tables"].items())):
        raise ValueError("Ubuntu fitted-model replay does not cover the native refit exceptions")
    if deltas["source_proofs"]["ubuntu_native_refit_sha256"] != sha256(files["ubuntu-native-refit.json"]).hexdigest():
        raise ValueError("Ubuntu per-model differences do not bind the included native refit report")

    passed = len(native["compared"]) - len(failed)
    readme = (
        f"\nThe Ubuntu ARM64 extraction log records the fixture run for its archive at revision {extraction_revision[1][:7]}. "
        f"At revision {native['revision'][:7]}, fresh Ubuntu refits matched {passed} of {len(native['compared'])} "
        "tables at 1e-6. Fitted-model replay of the remaining tables met the same tolerance.\n"
        "The native comparison, fitted-model replay, and per-model results are under "
        "results/verification/diagnostics/. The cache-backed release proof is the macOS record.\n"
    )
    return {f"results/verification/diagnostics/{name}": content for name, content in files.items()}, readme


def build(output, uv, *, proof_path=DEFAULT_PROOF, cross_platform_proof=None, diagnostics_dir=None):
    output = output.resolve()
    if output.exists():
        raise ValueError("Choose a new local release ZIP path")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    proof, proof_content = _read_proof(proof_path, revision)
    tracked = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", "HEAD", "src", "tests"],
                                     cwd=ROOT, text=True).splitlines()
    names = [*CORE_FILES, *(name for name in tracked if name.endswith(".py"))]
    contents = {name: subprocess.check_output(["git", "show", f"{revision}:{name}"], cwd=ROOT) for name in names}
    contents["README.md"] = QUICKSTART.encode()
    for name, tables in AGGREGATES.items():
        for table in tables:
            folder = "matched-protocols-locked" if name == "matched-protocols" else name
            source = ROOT / "artifacts/followups" / f"2026-12-07-{folder}" / table
            contents[f"results/{name}/{table}"] = source.read_bytes()
    for table in ("hypotheses.csv", "hypothesis_sensitivity.csv", "scores.csv"):
        contents[f"results/modern/{table}"] = (ROOT / "artifacts/draft-v1" / table).read_bytes()
    contents["results/verification/replay.json"] = (
        ROOT / "artifacts/followups/2026-12-07-pregame-replay/replay.json").read_bytes()
    contents["results/verification/clean_execution.json"] = proof_content
    if cross_platform_proof is not None:
        cross_proof, cross_content = _read_proof(cross_platform_proof, revision)
        validate_cross_platform_proof(proof, cross_proof)
        contents["results/verification/clean_execution_cross_platform.json"] = cross_content
    if diagnostics_dir is not None:
        diagnostics, readme = collect_ubuntu_diagnostics(diagnostics_dir, revision, proof)
        contents.update(diagnostics)
        contents["README.md"] += readme.encode()
    contents["manifest.json"] = (json.dumps({"code_revision": revision,
                                             "sha256": {name: sha256(value).hexdigest()
                                                        for name, value in sorted(contents.items())}},
                                            indent=2) + "\n").encode()

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".nba-release-") as folder:
        scratch = Path(folder)
        candidate = scratch / "candidate.zip"
        extracted = scratch / "extracted"
        with ZipFile(candidate, "w", compression=ZIP_DEFLATED) as bundle:
            for name, value in sorted(contents.items()):
                bundle.writestr(name, value)
        with ZipFile(candidate) as bundle:
            if bundle.testzip() is not None:
                raise ValueError("The release ZIP failed integrity validation")
            bundle.extractall(extracted)
        manifest = json.loads((extracted / "manifest.json").read_text())
        expected = set(manifest["sha256"]) | {"manifest.json"}
        actual = {path.relative_to(extracted).as_posix() for path in extracted.rglob("*") if path.is_file()}
        if expected != actual:
            raise ValueError("The extracted release does not match its allowlist")
        for name, digest in manifest["sha256"].items():
            if sha256((extracted / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Release member hash mismatch for {name}")
        subprocess.run([str(uv), "sync", "--locked", "--no-editable", "--offline", "--python", sys.executable],
                       cwd=extracted, check=True)
        subprocess.run(["make", f"UV={uv}", "execution-smoke"], cwd=extracted,
                       env=dict(os.environ, UV_OFFLINE="1"), check=True)
        candidate.rename(output)
    print(f"Verified {len(contents)} release members and the extracted offline smoke test. Saved {output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/releases/nba-execution-2026-12-07.zip")
    parser.add_argument("--uv", type=Path)
    parser.add_argument("--proof", type=Path, default=DEFAULT_PROOF, help="Completed clean execution report to bundle")
    parser.add_argument("--cross-platform-proof", type=Path,
                        help="Additional completed report from a different platform")
    parser.add_argument("--ubuntu-diagnostics", type=Path, help="Directory with the labeled Ubuntu diagnostic records")
    args = parser.parse_args()
    local = ROOT / ".tools/uv-env/bin/uv"
    uv = args.uv or (local if local.is_file() else shutil.which("uv"))
    if not uv or not Path(uv).is_file():
        parser.error("Install uv or provide its path via --uv")
    build(args.output, Path(uv).resolve(), proof_path=args.proof, cross_platform_proof=args.cross_platform_proof,
          diagnostics_dir=args.ubuntu_diagnostics)


if __name__ == "__main__":
    main()
