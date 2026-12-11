"""Execution safety tests use tiny forecasts; no NBA models are refitted here."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd
import pytest


def api():
    from nba_study import execution
    return execution


def tiny_plan(tmp_path, *, changed_setting=False):
    execution = api()
    source = tmp_path / "input.csv"
    if not source.exists():
        source.write_text("source,version\nfixture,1\n")
    folds = []
    for season in ("22009", "22010"):
        expected = pd.DataFrame({
            "experiment": ["protocol"] * 2, "protocol": ["P4"] * 2,
            "recipe": ["strict"] * 2, "model": ["logistic"] * 2,
            "season_id": [season] * 2, "game_id": [f"00{season}1", f"00{season}2"],
            "seed": [42] * 2, "game_date": [f"{season[1:]}-11-01", f"{season[1:]}-11-02"],
            "home_win": [0, 1],
        })
        training = pd.DataFrame({"game_id": ["00001", "00002"], "season_id": ["22004"] * 2,
                                 "game_date": ["2004-11-01", "2004-11-02"], "home_win": [0, 1]})
        folds.append(execution.FoldPlan(season, training, expected,
                                       {"C": 10 if changed_setting else 1}))
    return execution.RunPlan("synthetic", {"source": source}, tuple(folds),
                             metadata={"fixture": "execution-v1"})


def score(fold):
    return fold.expected.assign(probability=[0.25, 0.75], configuration='{"C": 1}')


def test_missing_historical_fold_is_rejected_before_any_analysis(tmp_path):
    execution = api()
    plan = tiny_plan(tmp_path)
    complete = pd.concat([score(fold) for fold in plan.folds], ignore_index=True)
    missing_fold = complete[complete.season_id != "22010"]
    with pytest.raises(ValueError, match="missing.*keys|prediction keys"):
        execution.validate_predictions(missing_fold, pd.concat([f.expected for f in plan.folds]))
    assert not (tmp_path / "run" / "analysis").exists()


@pytest.mark.parametrize("mutation", ["duplicate", "substitute", "date", "outcome", "probability"])
def test_exact_keys_labels_dates_and_probability_are_enforced(tmp_path, mutation):
    execution = api()
    expected = tiny_plan(tmp_path).folds[0].expected
    predictions = expected.assign(probability=[0.25, 0.75])
    if mutation == "duplicate":
        predictions.iloc[1] = predictions.iloc[0]
    elif mutation == "substitute":
        predictions.loc[0, "game_id"] = "0099999999"
    elif mutation == "date":
        predictions.loc[0, "game_date"] = "2009-11-10"
    elif mutation == "outcome":
        predictions.loc[0, "home_win"] = 1
    else:
        predictions.loc[0, "probability"] = float("nan")
    with pytest.raises(ValueError):
        execution.validate_predictions(predictions, expected)


def test_interrupted_fold_resumes_and_matches_clean_content(tmp_path):
    execution = api()
    plan = tiny_plan(tmp_path)
    interrupted, clean = tmp_path / "interrupted", tmp_path / "clean"
    calls = []

    def fail_on_second(fold):
        calls.append(fold.fold_id)
        if fold.fold_id == "22010":
            raise RuntimeError("injected interruption")
        return score(fold)

    execution.prepare_run(plan, interrupted)
    with pytest.raises(RuntimeError, match="injected"):
        execution.execute_run(plan, interrupted, fail_on_second)
    assert json.loads((interrupted / "state.json").read_text())["status"] == "failed"
    assert not (interrupted / "completion.json").exists()
    assert not (interrupted / "predictions.csv.gz").exists()
    with pytest.raises(ValueError, match="complete"):
        execution.verify_run(plan, interrupted)
    resumed_calls = []

    def resumed_score(fold):
        resumed_calls.append(fold.fold_id)
        return score(fold)

    execution.execute_run(plan, interrupted, resumed_score)
    assert resumed_calls == ["22010"]
    execution.prepare_run(plan, clean)
    execution.execute_run(plan, clean, score)
    pd.testing.assert_frame_equal(execution.verify_run(plan, interrupted), execution.verify_run(plan, clean))
    assert (interrupted / "predictions.csv.gz").read_bytes() == (clean / "predictions.csv.gz").read_bytes()
    execution.execute_run(plan, interrupted, lambda fold: pytest.fail("completed run refitted"))


def test_changed_inputs_and_settings_cannot_resume(tmp_path):
    execution = api()
    plan = tiny_plan(tmp_path)
    output = tmp_path / "run"
    execution.prepare_run(plan, output)
    changed = tiny_plan(tmp_path, changed_setting=True)
    with pytest.raises(ValueError, match="manifest|plan|changed"):
        execution.execute_run(changed, output, score)
    (tmp_path / "input.csv").write_text("source,version\nfixture,2\n")
    with pytest.raises(ValueError, match="manifest|plan|changed"):
        execution.execute_run(plan, output, score)


def test_input_change_between_plan_and_preparation_is_rejected(tmp_path):
    execution = api()
    plan = tiny_plan(tmp_path)
    (tmp_path / "input.csv").write_text("source,version\nfixture,unexpected\n")
    with pytest.raises(ValueError, match="changed|bound"):
        execution.prepare_run(plan, tmp_path / "run")


def test_checkpoint_corruption_is_not_silently_refitted(tmp_path):
    execution = api()
    plan = tiny_plan(tmp_path)
    output = tmp_path / "run"
    execution.prepare_run(plan, output)
    execution.execute_run(plan, output, score)
    path = output / "checkpoints" / "22009.csv.gz"
    path.write_bytes(path.read_bytes()[:-4])
    with pytest.raises(ValueError, match="checkpoint|checksum"):
        execution.execute_run(plan, output, score)


def test_concurrent_writer_is_rejected_and_lock_survives_release(tmp_path):
    execution = api()
    output = tmp_path / "run"
    with execution.RunLock(output):
        with pytest.raises(RuntimeError, match="owned|writer|lock"):
            with execution.RunLock(output):
                pytest.fail("second writer acquired the run")
    assert (output / ".writer.lock").exists()
    with execution.RunLock(output):
        pass


def test_unrelated_outputs_cannot_be_adopted_as_a_new_run(tmp_path):
    execution = api()
    plan = tiny_plan(tmp_path)
    output = tmp_path / "run"
    output.mkdir()
    (output / "predictions_neural.csv.gz").write_bytes(b"stale supplementary results")
    with pytest.raises(ValueError, match="nonempty|unowned|existing"):
        execution.prepare_run(plan, output)


def test_orphan_checkpoint_and_abandoned_running_state_resume_safely(tmp_path):
    execution = api()
    plan = tiny_plan(tmp_path)
    output = tmp_path / "run"
    execution.prepare_run(plan, output)
    (output / "checkpoints").mkdir(exist_ok=True)
    (output / "checkpoints" / "22009.csv.gz").write_bytes(b"unpublished orphan")
    (output / "state.json").write_text(json.dumps({"status": "running"}))
    execution.execute_run(plan, output, score)
    assert len(execution.verify_run(plan, output)) == 4


def test_analysis_rejects_incomplete_run_before_writing_summaries(tmp_path):
    execution = api()
    plan = tiny_plan(tmp_path)
    output = tmp_path / "run"
    execution.prepare_run(plan, output)
    with pytest.raises(ValueError, match="complete"):
        execution.analyze_historical(plan, output)
    assert not (output / "analysis").exists()


def test_manifest_records_original_revision_without_rebinding_on_unrelated_commit(tmp_path):
    execution = api()
    plan = tiny_plan(tmp_path)
    output = tmp_path / "run"
    manifest = execution.prepare_run(plan, output)
    assert "git_revision_at_prepare" in manifest["execution_provenance"]
    assert manifest["execution_provenance"]["recorded_at_utc"]
    assert execution.prepare_run(plan, output) == manifest


def test_lock_setup_failure_releases_ownership(tmp_path, monkeypatch):
    execution = api()
    owner = execution.RunLock(tmp_path / "run")
    original = execution.os.fsync
    monkeypatch.setattr(execution.os, "fsync", lambda fd: (_ for _ in ()).throw(OSError("disk error")))
    with pytest.raises(OSError, match="disk"):
        owner.__enter__()
    monkeypatch.setattr(execution.os, "fsync", original)
    with execution.RunLock(tmp_path / "run"):
        pass


def test_verification_rejects_corrupt_or_uncommitted_analysis(tmp_path):
    execution = api()
    plan = tiny_plan(tmp_path)
    output = tmp_path / "run"
    execution.prepare_run(plan, output)
    execution.execute_run(plan, output, score)
    (output / "analysis").mkdir()
    (output / "analysis" / "scores.csv").write_text("stale,table\n1,2\n")
    with pytest.raises(ValueError, match="analysis|Analysis"):
        execution.verify_run(plan, output)


def test_preparation_resumes_owned_but_incomplete_declarations(tmp_path, monkeypatch):
    execution = api()
    plan = tiny_plan(tmp_path)
    output = tmp_path / "run"
    original = execution._write_frame
    interrupted = False

    def interrupted_write(path, frame):
        nonlocal interrupted
        original(path, frame)
        if not interrupted:
            interrupted = True
            raise RuntimeError("interrupted preparation")

    monkeypatch.setattr(execution, "_write_frame", interrupted_write)
    with pytest.raises(RuntimeError, match="preparation"):
        execution.prepare_run(plan, output)
    monkeypatch.setattr(execution, "_write_frame", original)
    execution.prepare_run(plan, output)
    execution.execute_run(plan, output, score)
    assert len(execution.verify_run(plan, output)) == 4


def test_resumed_analysis_discards_only_recognizable_atomic_staging_files(tmp_path, monkeypatch):
    execution = api()
    from nba_study import inference
    plan = tiny_plan(tmp_path)
    output = tmp_path / "run"
    execution.prepare_run(plan, output)
    execution.execute_run(plan, output, score)
    (output / "analysis").mkdir()
    orphan = output / "analysis" / ".hypotheses.csv.orphan123"
    orphan.write_text("unfinished temp file")
    monkeypatch.setattr(inference, "analyze_predictions", lambda *args, **kwargs: {
        "hypotheses": pd.DataFrame({"hypothesis": ["H1", "H3"], "estimate": [0.1, 0.0]})})
    execution.analyze_historical(plan, output)
    assert not orphan.exists()
    execution.verify_run(plan, output)
    (output / "analysis" / "unknown.csv").write_text("unknown\n")
    with pytest.raises(ValueError, match="undeclared|stale|unknown"):
        execution.analyze_historical(plan, output)


def test_killed_writer_releases_os_lock_without_deleting_lock_file(tmp_path):
    execution = api()
    output = tmp_path / "run"
    code = "\n".join([
        "import sys, time", "from nba_study.execution import RunLock",
        "with RunLock(sys.argv[1]):", "    print('owned', flush=True)", "    time.sleep(30)",
    ])
    inherited_path = os.environ.get("PYTHONPATH", "")
    env = {**os.environ, "PYTHONPATH": str(Path("src").resolve())
           + (os.pathsep + inherited_path if inherited_path else "")}
    process = subprocess.Popen([sys.executable, "-c", code, str(output)], stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, env=env)
    try:
        assert process.stdout.readline().strip() == "owned"
        with pytest.raises(RuntimeError, match="owned"):
            with execution.RunLock(output):
                pass
        process.kill()
        process.wait(timeout=5)
        with execution.RunLock(output):
            pass
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)


def test_failed_analysis_resumes_to_the_same_summary_as_clean_run(tmp_path, monkeypatch):
    execution = api()
    from nba_study import inference
    plan = tiny_plan(tmp_path)
    output, clean = tmp_path / "resumed", tmp_path / "clean"
    for path in (output, clean):
        execution.prepare_run(plan, path)
        execution.execute_run(plan, path, score)

    def failed_analysis(*args, **kwargs):
        raise RuntimeError("interrupted analysis")

    monkeypatch.setattr(inference, "analyze_predictions", failed_analysis)
    with pytest.raises(RuntimeError, match="interrupted"):
        execution.analyze_historical(plan, output)
    state = json.loads((output / "state.json").read_text())
    assert state["status"] == "failed" and state["stage"] == "analyze"
    monkeypatch.setattr(inference, "analyze_predictions", lambda *args, **kwargs: {
        "hypotheses": pd.DataFrame({"hypothesis": ["H1", "H3"], "estimate": [0.1, 0.0]})})
    for path in (output, clean):
        execution.analyze_historical(plan, path)
        execution.verify_run(plan, path)
    assert (output / "analysis/hypotheses.csv").read_bytes() == (clean / "analysis/hypotheses.csv").read_bytes()


def test_historical_real_reference_has_independently_declared_complete_keys():
    execution = api()
    source = Path("artifacts/followups/2026-12-07-historical")
    if not (source / "freeze.json").is_file():
        pytest.skip("real cached historical cohort is not shipped with the offline fixture")
    plan = execution.historical_plan(source)
    assert len(plan.folds) == 5
    expected = pd.concat([fold.expected for fold in plan.folds], ignore_index=True)
    assert len(expected) == 70908
    assert expected.game_id.nunique() == 5909
    predictions = execution._read(source / "predictions.csv.gz")
    execution.validate_predictions(predictions, expected)
    with pytest.raises(ValueError, match="missing.*keys|prediction keys"):
        execution.validate_predictions(predictions[predictions.season_id != "22013"], expected)


def test_moving_only_output_with_original_inputs_already_verifies(tmp_path):
    execution = api()
    plan = tiny_plan(tmp_path)
    original, moved = tmp_path / "original", tmp_path / "moved"
    execution.prepare_run(plan, original)
    execution.execute_run(plan, original, score)
    shutil.move(original, moved)
    assert len(execution.verify_run(plan, moved)) == 4


def test_identical_input_and_output_relocation_resumes_without_refitting_first_fold(tmp_path):
    execution = api()
    original = tmp_path / "original"
    original.mkdir()
    plan = tiny_plan(original)
    output = original / "run"
    execution.prepare_run(plan, output)

    def interrupted(fold):
        if fold.fold_id == "22010":
            raise RuntimeError("interrupted before relocation")
        return score(fold)

    with pytest.raises(RuntimeError, match="interrupted"):
        execution.execute_run(plan, output, interrupted)
    moved = tmp_path / "relocated"
    shutil.move(original, moved)
    relocated = tiny_plan(moved)
    calls = []

    def resumed(fold):
        calls.append(fold.fold_id)
        return score(fold)

    execution.execute_run(relocated, moved / "run", resumed)
    assert calls == ["22010"]
    assert len(execution.verify_run(relocated, moved / "run")) == 4


def test_new_logical_plan_hash_ignores_paths_but_records_their_provenance(tmp_path):
    execution = api()
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    original = tiny_plan(first)
    shutil.copyfile(first / "input.csv", second / "input.csv")
    relocated = tiny_plan(second)
    one, two = execution._manifest(original), execution._manifest(relocated)
    assert one["plan_hash"] == two["plan_hash"]
    assert one["inputs"]["source"]["path"] == "input.csv"
    assert two["inputs"]["source"]["path"] == "input.csv"
    assert not Path(one["inputs"]["source"]["path"]).is_absolute()


def test_schema2_records_safe_path_hints_and_keeps_live_location_bindings(tmp_path):
    execution = api()
    basic = tiny_plan(tmp_path)
    plan = execution.RunPlan(basic.experiment, basic.inputs, basic.folds,
                             {"execution.py": Path("src/nba_study/execution.py")}, metadata=basic.metadata)
    manifest = execution._manifest(plan)
    text = json.dumps(manifest)
    assert str(tmp_path.resolve()) not in text
    assert str(Path.cwd().resolve()) not in text
    assert manifest["code_files"]["execution.py"]["path"] == "src/nba_study/execution.py"
    replacement = tmp_path / "other" / "input.csv"
    replacement.parent.mkdir()
    shutil.copyfile(tmp_path / "input.csv", replacement)
    plan.inputs["source"] = replacement
    with pytest.raises(ValueError, match="location|changed"):
        execution._manifest(plan)


def _as_legacy_fixture(execution, output, *, verifier_hash=None):
    """Build the exact prior schema/bindings from a completed synthetic run."""
    path = output / "run_manifest.json"
    manifest = json.loads(path.read_text())
    manifest.pop("manifest_sha256")
    manifest.pop("plan_hash")
    manifest["schema_version"] = 1
    if verifier_hash is not None:
        manifest["code_files"]["execution.py"]["sha256"] = verifier_hash
    manifest["plan_hash"] = execution._hash(execution._json(manifest))
    path.write_bytes(execution._json(manifest))
    for path in [output / "completion.json", output / "state.json", *sorted((output / "checkpoints").glob("*.json"))]:
        record = json.loads(path.read_text())
        record["plan_hash"] = manifest["plan_hash"]
        path.write_bytes(execution._json(record))
    return manifest


def _preserved_files(output):
    return {str(path.relative_to(output)): path.read_bytes() for path in output.rglob("*")
            if path.is_file() and path.name != ".writer.lock"}


def test_legacy_relocation_verifies_without_rewriting_any_original_artifact(tmp_path):
    execution = api()
    original = tmp_path / "original"
    original.mkdir()
    basic = tiny_plan(original)
    plan = execution.RunPlan(basic.experiment, basic.inputs, basic.folds,
                             {"execution.py": Path(execution.__file__)}, metadata=basic.metadata)
    output = original / "run"
    execution.prepare_run(plan, output)
    execution.execute_run(plan, output, score)
    manifest = _as_legacy_fixture(execution, output, verifier_hash=sorted(execution.LEGACY_VERIFIER_SHA256)[-1])
    moved = tmp_path / "relocated"
    shutil.move(original, moved)
    basic = tiny_plan(moved)
    relocated = execution.RunPlan(basic.experiment, basic.inputs, basic.folds, plan.code_files,
                                  metadata=basic.metadata)
    before = _preserved_files(moved / "run")
    predictions = execution.verify_run(relocated, moved / "run")
    assert len(predictions) == 4
    assert predictions.attrs["execution_verification"]["original_plan_hash"] == manifest["plan_hash"]
    assert _preserved_files(moved / "run") == before
    for action in (lambda: execution.prepare_run(relocated, moved / "run"),
                   lambda: execution.execute_run(relocated, moved / "run", lambda fold: pytest.fail("legacy refit")),
                   lambda: execution.analyze_historical(relocated, moved / "run")):
        with pytest.raises(ValueError, match="verification-only"):
            action()
    assert _preserved_files(moved / "run") == before


@pytest.mark.parametrize("mutation", ["input", "role", "code", "design", "metadata", "fold"])
def test_relocation_preserves_every_nonpath_identity_check(tmp_path, mutation):
    execution = api()
    original, relocated = tmp_path / "original", tmp_path / "relocated"
    original.mkdir()
    basic = tiny_plan(original)
    code, design = original / "science.py", original / "design.md"
    code.write_text("fixed_scientific_algorithm\n")
    design.write_text("fixed_design\n")
    plan = execution.RunPlan(basic.experiment, basic.inputs, basic.folds,
                             {"science": code}, {"design": design}, basic.metadata)
    output = original / "run"
    execution.prepare_run(plan, output)
    execution.execute_run(plan, output, score)
    shutil.move(original, relocated)
    inputs = {"source": relocated / "input.csv"}
    if mutation == "input":
        inputs["source"].write_text("changed_source\n")
    if mutation == "role":
        inputs = {"other_source_role": relocated / "input.csv"}
    if mutation == "code":
        (relocated / "science.py").write_text("different_scientific_algorithm\n")
    if mutation == "design":
        (relocated / "design.md").write_text("different_design\n")
    metadata = {**basic.metadata, "changed": True} if mutation == "metadata" else basic.metadata
    folds = list(basic.folds)
    if mutation == "fold":
        first = folds[0]
        folds[0] = execution.FoldPlan(first.fold_id, first.training_keys, first.expected, {"C": 999})
    changed = execution.RunPlan(plan.experiment, inputs, folds, {"science": relocated / "science.py"},
                                {"design": relocated / "design.md"}, metadata)
    with pytest.raises(ValueError, match="manifest|changed"):
        execution.verify_run(changed, relocated / "run")


def test_missing_relocated_input_is_rejected_before_verification(tmp_path):
    execution = api()
    plan = tiny_plan(tmp_path)
    (tmp_path / "input.csv").unlink()
    with pytest.raises(ValueError, match="missing|unreadable"):
        execution.prepare_run(plan, tmp_path / "run")


@pytest.mark.parametrize("schema", [1, 2])
def test_tampered_stored_path_provenance_is_rejected(schema, tmp_path):
    execution = api()
    plan = tiny_plan(tmp_path)
    output = tmp_path / "run"
    execution.prepare_run(plan, output)
    execution.execute_run(plan, output, score)
    if schema == 1:
        _as_legacy_fixture(execution, output)
    path = output / "run_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["inputs"]["source"]["path"] = "/invented/original/path"
    path.write_bytes(execution._json(manifest))
    with pytest.raises(ValueError, match="checksum|hash"):
        execution.verify_run(plan, output)


def test_unknown_legacy_verifier_hash_is_not_accepted(tmp_path):
    execution = api()
    basic = tiny_plan(tmp_path)
    plan = execution.RunPlan(basic.experiment, basic.inputs, basic.folds,
                             {"execution.py": Path(execution.__file__)}, metadata=basic.metadata)
    output = tmp_path / "run"
    execution.prepare_run(plan, output)
    execution.execute_run(plan, output, score)
    _as_legacy_fixture(execution, output, verifier_hash="0" * 64)
    with pytest.raises(ValueError, match="supported revision"):
        execution.verify_run(plan, output)
