"""Small offline enrollment/schema checks for the unchanged follow-up methods."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nba_study.features import build_features


def api():
    from nba_study import execution_followups
    return execution_followups


def fixture_features():
    records = []
    for year in range(2018, 2026):
        for day, date in enumerate(pd.date_range(f"{year}-11-01", periods=25)):
            won = day % 3 != 0
            records.append({"game_id": f"002{year % 100:02}{day:05}", "season_id": f"2{year}",
                            "game_date": str(date.date()), "home_team_id": "100", "away_team_id": "200",
                            "home_points": 105 if won else 95, "away_points": 100, "home_win": int(won),
                            "neutral_site": 0})
    return build_features(pd.DataFrame(records))


def test_timing_enrollment_retains_every_prior_in_exact_prediction_keys():
    module = api()
    features = fixture_features()
    eligible, sources, splits, folds = module.timing_enrollment(features)
    assert len(folds) == len(splits) == 5
    assert len(sources) == 2 * len(eligible)
    expected = pd.concat([fold.expected for fold in folds], ignore_index=True)
    assert len(expected) == expected.game_id.nunique() * 42
    assert not expected.duplicated(list(module.execution.PREDICTION_KEY)).any()
    predictions = expected.assign(probability=0.55)
    module.validate_followup_predictions("timing", predictions, expected)
    native = module.native_predictions(predictions, "timing")
    assert set(native.recipe) == {"strict", "stale", "target", "later_1", "later_3", "later_5", "full"}
    assert set(native.prior) == {2, 5, 10}
    assert "timing_recipe" not in native and "experiment" not in native
    with pytest.raises(ValueError, match="keys"):
        module.validate_followup_predictions("timing", predictions[predictions.prior != 10], expected)


def test_timing_metadata_substitution_does_not_pass_key_validation():
    module = api()
    _, _, _, folds = module.timing_enrollment(fixture_features())
    expected = folds[0].expected
    predictions = expected.assign(probability=0.55)
    predictions.loc[0, "target_weight"] += 0.01
    with pytest.raises(ValueError, match="metadata"):
        module.validate_followup_predictions("timing", predictions, expected)


def test_same_season_enrollment_freezes_arm_specific_training_and_configurations():
    module = api()
    features = fixture_features()
    configurations = {(f"2{year}", model): {"C": 1} if model == "logistic" else
                       {"max_leaf_nodes": 7, "l2_regularization": 1}
                       for year in range(2021, 2026) for model in ("logistic", "boosted")}
    enrollment, folds = module.same_season_enrollment(features, configurations)
    assert len(enrollment) == len(folds) == 5
    for fold in folds:
        keys = fold.training_keys
        b = keys[keys.protocol == "B_RETROSPECTIVE"]
        c = keys[keys.protocol == "C_MASKED"]
        assert b.game_id.tolist() == c.game_id.tolist()
        assert not set(fold.expected.game_id) & set(keys.game_id)
        assert len(fold.expected) == fold.expected.game_id.nunique() * 6
        assert fold.settings["configurations"]["logistic"] == {"C": 1}


def test_interrupted_timing_checkpoint_resumes_with_all_recipes(tmp_path):
    module = api()
    _, _, _, folds = module.timing_enrollment(fixture_features())
    source = tmp_path / "fixture.csv"
    source.write_text("fixture\n")
    plan = module.execution.RunPlan("timing", {"fixture": source}, folds[:2])
    output = tmp_path / "run"
    module.execution.prepare_run(plan, output)
    calls = []

    def scorer(fold):
        calls.append(fold.fold_id)
        if fold.fold_id == folds[1].fold_id and len(calls) == 2:
            raise RuntimeError("timing interruption")
        return fold.expected.assign(probability=np.linspace(0.1, 0.9, len(fold.expected)))

    with pytest.raises(RuntimeError, match="interruption"):
        module.execution.execute_run(plan, output, scorer)
    module.execution.execute_run(plan, output, scorer)
    predictions = module.execution.verify_run(plan, output)
    assert calls == [folds[0].fold_id, folds[1].fold_id, folds[1].fold_id]
    module.validate_followup_predictions("timing", predictions, pd.concat([f.expected for f in folds[:2]]))


@pytest.mark.parametrize("mutation", ["checksum", "invariant", "split"])
def test_same_season_evidence_corruption_prevents_checkpoint_reuse(tmp_path, monkeypatch, mutation):
    module = api()
    features = fixture_features()
    configurations = {(f"2{year}", model): {"C": 1} if model == "logistic" else
                       {"max_leaf_nodes": 7, "l2_regularization": 1}
                       for year in range(2021, 2026) for model in ("logistic", "boosted")}
    enrollment, folds = module.same_season_enrollment(features, configurations)
    source = tmp_path / "fixture.csv"
    source.write_text("fixture\n")
    plan = module.execution.RunPlan("same-season", {"fixture": source}, folds[:1])
    adapter = module.FollowupAdapter("same-season", plan, features, features,
                                     splits=enrollment, configurations=configurations)
    output = tmp_path / "run"
    module.prepare_followup(adapter, output)
    assert (output / "preparation" / "enrollment.csv.gz").is_file()
    module.score_followup(adapter, output)
    module.verify_followup(adapter, output)
    path = output / "evidence" / folds[0].fold_id / "verification.csv"
    if mutation == "checksum":
        path.write_text("corrupt,evidence\n")
    else:
        if mutation == "invariant":
            frame = module.execution._read(path)
            frame["masked_mutation_invariant"] = False
        else:
            path = path.with_name("split_manifest.csv.gz")
            frame = module.execution._read(path)
            frame.loc[0, "game_id"] = "0099999999"
        module.execution._write_frame(path, frame)
        marker = path.parent / "completion.json"
        record = json.loads(marker.read_text())
        record["outputs"][path.name] = module.execution._digest(path)
        marker.write_text(json.dumps(record))
    monkeypatch.setattr(adapter, "score_fold", lambda *args: pytest.fail("corrupt evidence was silently refitted"))
    with pytest.raises(ValueError, match="checksum|evidence"):
        module.score_followup(adapter, output)


def test_timing_preparation_saves_and_validates_native_source_ledger(tmp_path, monkeypatch):
    module = api()
    features = fixture_features()
    eligible, sources, splits, folds = module.timing_enrollment(features)
    source = tmp_path / "fixture.csv"
    source.write_text("fixture\n")
    plan = module.execution.RunPlan("timing", {"fixture": source}, folds)
    adapter = module.FollowupAdapter("timing", plan, features, features,
                                     eligible=eligible, sources=sources, splits=splits)
    output = tmp_path / "run"
    module.prepare_followup(adapter, output)
    path = output / "preparation" / "timing_feature_sources.csv.gz"
    saved = module.execution._read(path)
    assert saved.game_id.tolist() == sources.game_id.tolist()
    path.write_bytes(b"corrupt pre-fit provenance")
    monkeypatch.setattr(adapter, "score_fold", lambda *args: pytest.fail("invalid provenance entered fitting"))
    with pytest.raises(ValueError, match="checksum|preparation"):
        module.score_followup(adapter, output)


@pytest.mark.parametrize("kind", ["timing", "same-season"])
def test_real_followup_enrollment_matches_gold_without_refitting(kind):
    module = api()
    source = Path("artifacts/draft-v1")
    if not all((source / name).is_file() for name in
               ("freeze.json", "games.csv.gz", "features.csv.gz", "predictions_main.csv.gz", "predictions_final.csv.gz")):
        pytest.skip("complete modern source cache is not shipped with the offline fixture")
    adapter = module.make_adapter(kind, source)
    path = Path("artifacts/followups/2026-12-07-timing/timing_predictions.csv.gz") if kind == "timing" else \
        Path("artifacts/followups/2026-12-07-same-season/predictions.csv.gz")
    if not path.is_file():
        pytest.skip("gold follow-up predictions are not present")
    native = module.execution._read(path)
    predictions = module.normalize_predictions(native, kind)
    module.validate_followup_predictions(kind, predictions, pd.concat([f.expected for f in adapter.plan.folds]))
    assert len(predictions) == (238644 if kind == "timing" else 7284)
