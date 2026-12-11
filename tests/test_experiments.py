"""Synthetic checks of the actual study's information and pairing contracts."""

import numpy as np
import pandas as pd
import pytest

from nba_study import experiments


def toy_games():
    rows = []
    for start in range(2014, 2026):
        for number in range(20):
            rows.append({
                "game_id": f"002{start % 100:02d}{number:05d}",
                "game_date": f"{start}-11-{number + 1:02d}",
                "season_id": f"2{start}",
                "home_win": number % 2,
            })
    return pd.DataFrame(rows)


def test_random_protocols_pair_games_and_forward_splits_never_train_in_target():
    frame = toy_games()
    splits = experiments.make_protocol_splits(frame)
    p1, p2 = [split for split in splits if split.protocol in {"P1", "P2"}]
    assert np.array_equal(p1.train_indices, p2.train_indices)
    assert np.array_equal(p1.test_indices, p2.test_indices)
    assert len(p1.test_indices) == 48
    assert frame.iloc[p1.test_indices].groupby("season_id").size().eq(4).all()
    for split in splits:
        assert not set(split.train_indices) & set(split.test_indices)
        if split.protocol in {"P3", "P4"}:
            assert frame.iloc[split.train_indices].game_date.max() < frame.iloc[split.test_indices].game_date.min()


def test_retrospective_swap_keeps_count_excludes_target_and_is_reproducible():
    frame = toy_games()
    past, retrospective, count = experiments.select_retrospective_training(frame, "22021", 42)
    again = experiments.select_retrospective_training(frame, "22021", 42)
    assert np.array_equal(retrospective, again[1])
    assert len(past) == len(retrospective)
    assert count == 20  # capped by immediately prior / next season sizes
    seasons = frame.iloc[retrospective].season_id
    assert "22021" not in set(seasons)
    assert sum(seasons == "22022") == count
    assert set(past) - set(retrospective) == set(frame.index[frame.season_id == "22020"])


def test_final_partition_does_not_emit_earlier_or_random_splits():
    frame = toy_games()
    final = experiments.make_protocol_splits(frame, final_only=True)
    assert {split.protocol for split in final} == {"P3", "P4"}
    assert all(split.season_id == "22025" for split in final)
    earlier = experiments.make_protocol_splits(frame, include_final=False)
    assert not any(split.protocol in {"P3", "P4"} and split.season_id == "22025" for split in earlier)


def test_validation_uses_latest_outer_training_season_only():
    frame = toy_games().query("season_id < '22021'").sample(frac=1, random_state=4)
    candidate, validation = experiments.split_training_validation(frame)
    assert set(frame.iloc[validation].season_id) == {"22020"}
    assert frame.iloc[candidate].game_date.max() < frame.iloc[validation].game_date.min()
    assert set(candidate).isdisjoint(validation)


def test_feature_recipes_replace_for_factorial_but_augment_for_p2():
    from nba_study.features import RECIPE_COLUMNS, STRICT_FEATURES

    strict = list(STRICT_FEATURES)
    factorial = experiments.feature_columns("full")
    augmented = experiments.feature_columns("full", augment=True)
    assert set(RECIPE_COLUMNS["full"]).issubset(factorial)
    assert not set(RECIPE_COLUMNS["strict"]) & set(factorial)
    assert set(strict).issubset(augmented)
    assert len(augmented) == len(set(augmented))
    assert experiments.feature_columns("strict") == strict
    assert augmented[:len(strict)] == strict
    for before, after in zip(strict, factorial):
        if before not in RECIPE_COLUMNS["strict"]:
            assert before == after  # only the intended aggregate inputs move


@pytest.mark.filterwarnings("error:'penalty' was deprecated:FutureWarning")
def test_real_pipeline_selects_from_plan_grid_and_predicts_valid_probabilities():
    from nba_study.features import RECIPE_COLUMNS, STRICT_FEATURES

    frame = toy_games().query("season_id < '22018'").copy()
    for number, column in enumerate(set(STRICT_FEATURES) | {c for columns in RECIPE_COLUMNS.values() for c in columns}):
        frame[column] = np.sin(np.arange(len(frame)) * .31 + number)
    config = experiments.select_configuration(frame, "logistic")
    assert config["C"] in {.1, 1., 10.}
    probability, metadata = experiments.fit_predict(frame.iloc[:60], frame.iloc[60:], "logistic", list(STRICT_FEATURES), config)
    assert probability.shape == (20,)
    assert np.isfinite(probability).all()
    assert ((probability >= 0) & (probability <= 1)).all()
    assert metadata["train_count"] == 60
    assert metadata["fit_cutoff"] == frame.iloc[:60].game_date.max()


def test_duplicate_game_ids_are_rejected():
    frame = toy_games()
    with pytest.raises(ValueError, match="unique"):
        experiments.make_protocol_splits(pd.concat([frame, frame.iloc[:1]]))


def test_final_runner_emits_paired_experiments_and_separate_final_manifest():
    from nba_study.features import RECIPE_COLUMNS, STRICT_FEATURES

    frame = toy_games()
    for number, column in enumerate(sorted(set(STRICT_FEATURES) | {c for columns in RECIPE_COLUMNS.values() for c in columns})):
        frame[column] = np.sin(np.arange(len(frame)) * .31 + number)
    frame["elo_probability"] = .55
    predictions, manifest = experiments.run_experiments(frame, final_only=True, include_appendix=False)
    assert set(predictions.experiment) == {"protocol", "factorial", "schedule_ablation"}
    assert set(predictions.season_id) == {"22025"}
    assert set(predictions.protocol) == {"P3", "P4"}
    assert set(predictions.query("experiment == 'factorial'").recipe) == {"strict", "current", "future", "full"}
    assert not predictions.duplicated(["experiment", "protocol", "recipe", "model", "game_id", "seed"]).any()
    assert (predictions.probability.between(0, 1)).all()
    assert (predictions.fit_cutoff < predictions.game_date).all()
    assert set(manifest.role) == {"train", "test"}
    protocol = predictions.query("experiment == 'protocol'")
    left = protocol.query("protocol == 'P3'").sort_values(["model", "game_id"])
    right = protocol.query("protocol == 'P4'").sort_values(["model", "game_id"])
    np.testing.assert_allclose(left.probability, right.probability)


@pytest.mark.filterwarnings("error::FutureWarning")
def test_temporal_svm_calibration_produces_probabilities_on_unseen_rows():
    from nba_study.features import STRICT_FEATURES

    frame = toy_games().query("season_id < '22018'").copy()
    for number, column in enumerate(STRICT_FEATURES):
        frame[column] = np.sin(np.arange(len(frame)) * .31 + number)
    probability, metadata = experiments.fit_predict(frame.iloc[:60], frame.iloc[60:], "svm_linear")
    assert probability.shape == (20,)
    assert np.isfinite(probability).all()
    assert ((probability >= 0) & (probability <= 1)).all()
    assert metadata["fit_cutoff"] < frame.iloc[60:].game_date.min()
