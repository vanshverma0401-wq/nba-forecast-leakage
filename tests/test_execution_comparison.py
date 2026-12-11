from hashlib import sha256
import json
from pathlib import Path

import pytest


@pytest.fixture
def verifier(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import verify_clean_execution

    return verify_clean_execution


def table_pair(tmp_path, second_row):
    columns = "game_id,decision,n_games,home_rest,probability,estimate\n"
    ref = tmp_path / "reference.csv"
    ref.write_text(columns + "001,watch,6,2.0,0.5,\n")
    actual = tmp_path / "actual.csv"
    actual.write_text(columns + second_row + "\n")
    return ref, actual


def test_cross_platform_reports_accepted_continuous_difference_at_threshold(verifier, tmp_path):
    ref, actual = table_pair(tmp_path, "001,watch,6,2.0,0.500001,")
    proof = verifier.compare_cross_platform_tables(ref, actual)
    assert proof["comparison"] == "values agree to tolerance"
    assert proof["max_absolute_difference"] == 1e-6
    assert proof["continuous_differences"] == {
        "probability": {"changed_values": 1, "max_absolute_difference": 1e-6}
    }
    assert proof["reference_sha256"] != proof["actual_sha256"]
    with pytest.raises(ValueError, match="values differ"):
        verifier.compare_tables(ref, actual)


@pytest.mark.parametrize(("row", "error"), [
    ("1,watch,6,2.0,0.5,", "game_id"),
    ("001,support,6,2.0,0.5,", "decision"),
    ("001,watch,6.0000001,2.0,0.5,", "n_games"),
    ("001,watch,6,2.0000001,0.5,", "home_rest"),
    ("001,watch,6,2.0,0.5000010000000001,", "probability"),
    ("001,watch,6,2.0,0.5,0", "estimate"),
    ("001,watch,6,2.0,0.5,NaN", "estimate"),
])
def test_cross_platform_fails_discrete_missing_or_excess_changes(verifier, tmp_path, row, error):
    with pytest.raises(ValueError, match=error):
        verifier.compare_cross_platform_tables(*table_pair(tmp_path, row))


def test_cross_platform_identical_content_records_checksums(verifier, tmp_path):
    ref, actual = table_pair(tmp_path, "001,watch,6,2.0,0.5,")
    proof = verifier.compare_cross_platform_tables(ref, actual)
    assert proof["comparison"] == "identical content"
    assert proof["max_absolute_difference"] == 0
    assert proof["continuous_differences"] == {}
    assert proof["reference_sha256"] == proof["actual_sha256"]


def test_companion_proof_covers_same_references_and_tolerance(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from build_execution_release import validate_cross_platform_proof

    reference = {"platform": "Darwin arm64", "modern_source_sha256": {"cached.json": "abcd"},
                 "compared": [{"path": "results.csv", "comparison": "identical content"}]}
    companion = {**reference, "platform": "Linux aarch64", "comparison_mode": "cross-platform",
                 "numeric_tolerance": {"rtol": 0.0, "atol": 1e-6, "inclusive": True},
                 "max_absolute_difference": 1e-7}
    validate_cross_platform_proof(reference, companion)
    with pytest.raises(ValueError, match="same reference"):
        validate_cross_platform_proof(reference, {**companion, "compared": [{"path": "other.csv"}]})
    with pytest.raises(ValueError, match="tolerance"):
        validate_cross_platform_proof(reference, {**companion, "max_absolute_difference": 1.01e-6})


def test_mixed_categorical_column_stays_exact(verifier, tmp_path):
    ref = tmp_path / "reference.csv"
    actual = tmp_path / "actual.csv"
    ref.write_text("category\n1.0\nmissing\n")
    actual.write_text("category\n1.0000001\nmissing\n")
    with pytest.raises(ValueError, match="category"):
        verifier.compare_cross_platform_tables(ref, actual)


def test_cross_platform_failure_records_all_changed_fields(verifier, tmp_path):
    ref, actual = table_pair(tmp_path, "001,support,6,2.0,0.5001,")
    with pytest.raises(ValueError) as caught:
        verifier.compare_cross_platform_tables(ref, actual)
    evidence = caught.value.evidence
    assert evidence["comparison"] == "mismatch"
    assert set(evidence["mismatches"]) == {"decision", "probability"}
    assert evidence["continuous_differences"]["probability"]["max_absolute_difference"] == pytest.approx(0.0001)


def test_release_bundles_ubuntu_diagnostics_without_promoting_failed_refit(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import build_execution_release as release

    native_revision, archive_revision, current_revision = ("a" * 40, "b" * 40, "c" * 40)
    table = "predictions_main.csv.gz"
    reference_row = {"path": f"artifacts/draft-v1/{table}", "comparison": "identical content"}
    reference = {"platform": "Darwin arm64", "modern_source_sha256": {"source.json": "sha"},
                 "compared": [reference_row]}
    native = {**reference, "revision": native_revision, "platform": "Linux aarch64",
              "comparison_mode": "cross-platform", "verified": False, "network_attempts": 0,
              "failed_comparisons": 1, "numeric_tolerance": {"rtol": 0.0, "atol": 1e-6, "inclusive": True},
              "compared": [{**reference_row, "comparison": "mismatch", "reference_sha256": "recorded"}]}
    native_bytes = json.dumps(native).encode()
    replay = {"source_revision": native_revision, "platform": "Linux aarch64", "model_fits": 0,
              "numeric_atol": 1e-6, "tables": {table: {"comparison": "values agree to tolerance",
                                                      "reference_sha256": "recorded",
                                                      "max_absolute_difference": 1e-7}}}
    extraction = (f"ZIP SHA-256 {'d' * 64}\nLinux aarch64\nUbuntu 24.04 LTS\n"
                  f"Release revision {archive_revision}\n90 passed, 3 skipped\n")
    (tmp_path / "ubuntu-extraction.log").write_text(extraction)
    (tmp_path / "ubuntu-native-refit.json").write_bytes(native_bytes)
    (tmp_path / "ubuntu-fitted-model-replay.json").write_text(json.dumps(replay))
    (tmp_path / "ubuntu_per_model_deltas.json").write_text(json.dumps({
        "source_proofs": {"ubuntu_native_refit_sha256": sha256(native_bytes).hexdigest()}}))
    monkeypatch.setattr(release, "_check_diagnostic_revisions", lambda *args: None)

    files, readme = release.collect_ubuntu_diagnostics(tmp_path, current_revision, reference)
    assert files["results/verification/diagnostics/ubuntu-native-refit.json"] == native_bytes
    assert len(files) == 4
    assert "0 of 1 tables" in readme and "fitted-model replay" in readme
    with pytest.raises(ValueError, match="completed offline reproduction"):
        release._read_proof(tmp_path / "ubuntu-native-refit.json", current_revision)

    (tmp_path / "ubuntu_per_model_deltas.json").write_text(json.dumps({
        "source_proofs": {"ubuntu_native_refit_sha256": "different"}}))
    with pytest.raises(ValueError, match="per-model.*native refit"):
        release.collect_ubuntu_diagnostics(tmp_path, current_revision, reference)
