"""Predeclared V1 experiments; this module never downloads or loads source data.

Call only after freezing the draft's scientific configuration. ``final_only``
isolates the final chronological origin; random protocols always use all seasons.
H2 repeats the identical PAST prediction for every draw so pairing is explicit.
"""

from dataclasses import dataclass
import json

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import AdaBoostClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from .features import RECIPE_COLUMNS, SCHEDULE_FEATURES, STRICT_FEATURES

SEED = 42
FORWARD_SEASONS = tuple(f"2{year}" for year in range(2021, 2026))
RETROSPECTIVE_SEASONS = ("22021", "22022", "22023")
RETROSPECTIVE_SEEDS = tuple(range(42, 52))
APPENDIX_MODELS = ("logistic_l1", "decision_tree", "knn", "naive_bayes", "svm_linear", "svm_rbf", "random_forest", "adaboost")


@dataclass(frozen=True)
class ExperimentSplit:
    protocol: str
    season_id: str
    train_indices: np.ndarray
    test_indices: np.ndarray
    seed: int = SEED


def _check_games(features):
    required = {"game_id", "game_date", "season_id", "home_win"}
    missing = required - set(features.columns)
    if missing:
        raise ValueError(f"Missing experiment columns: {sorted(missing)}")
    if features.game_id.duplicated().any():
        raise ValueError("Experiment game_id values must be unique")
    if features.empty or not features.home_win.isin([0, 1]).all():
        raise ValueError("Experiments require nonempty games with binary outcomes")
    pd.to_datetime(features.game_date, errors="raise")


def make_protocol_splits(features, *, include_final=True, final_only=False):
    """Return positional outer splits; all game pairing is preserved."""
    _check_games(features)
    season = features.season_id.astype(str)
    splits = []
    if not final_only:
        train, test = train_test_split(np.arange(len(features)), test_size=.2, random_state=SEED, stratify=season)
        for protocol in ("P1", "P2"):
            splits.append(ExperimentSplit(protocol, "all", np.sort(train), np.sort(test)))
    for target in FORWARD_SEASONS:
        if (final_only and target != "22025") or (not include_final and target == "22025"):
            continue
        train, test = np.flatnonzero(season < target), np.flatnonzero(season == target)
        if not len(test):
            continue
        if not len(train):
            raise ValueError(f"No prior training games for {target}")
        if pd.to_datetime(features.iloc[train].game_date).max() >= pd.to_datetime(features.iloc[test].game_date).min():
            raise ValueError("Forward training must precede every target game date")
        splits.append(ExperimentSplit("P4", target, train, test))
        if target == "22025":
            splits.append(ExperimentSplit("P3", target, train, test))
    return splits


def split_training_validation(training):
    """Use the newest allowed season for validation; return positions."""
    season = training.season_id.astype(str)
    latest = season.max()
    train, validation = np.flatnonzero(season < latest), np.flatnonzero(season == latest)
    if not len(train) or not len(validation):
        raise ValueError("Temporal validation requires at least two training seasons")
    return train, validation


def select_retrospective_training(features, target_season, seed):
    """Swap rows only from the immediately prior into the immediately next season."""
    season = features.season_id.astype(str)
    target = str(target_season)
    past = np.flatnonzero(season < target)
    previous = np.flatnonzero(season == str(int(target) - 1))
    following = np.flatnonzero(season == str(int(target) + 1))
    count = min(int(np.floor(.2 * len(past))), len(previous), len(following))
    if not count:
        raise ValueError(f"No eligible retrospective exchange for {target}")
    rng = np.random.default_rng(seed)
    remove = rng.choice(previous, count, replace=False)
    add = rng.choice(following, count, replace=False)
    retrospective = np.sort(np.concatenate([np.setdiff1d(past, remove), add]))
    return past, retrospective, count


def feature_columns(recipe="strict", *, augment=False):
    """P2 augments strict inputs; factorial recipes replace only aggregates."""
    if recipe == "no_schedule":
        return [column for column in STRICT_FEATURES if column not in SCHEDULE_FEATURES]
    if recipe not in RECIPE_COLUMNS:
        raise ValueError(f"Unknown feature recipe: {recipe}")
    if augment:
        columns = [*STRICT_FEATURES, *RECIPE_COLUMNS[recipe]]
    else:
        replacement = dict(zip(RECIPE_COLUMNS["strict"], RECIPE_COLUMNS[recipe]))
        columns = [replacement.get(column, column) for column in STRICT_FEATURES]
    return list(dict.fromkeys(columns))


def _pipeline(model, configuration=None, *, training_count=5):
    settings = configuration or {}
    scale = True
    if model in {"logistic", "logistic_l1"}:
        estimator = LogisticRegression(C=settings.get("C", 1.), l1_ratio=1 if model.endswith("l1") else 0, solver="liblinear" if model.endswith("l1") else "lbfgs", max_iter=1000, random_state=SEED)
    elif model == "boosted":
        estimator = HistGradientBoostingClassifier(learning_rate=.05, max_iter=200, early_stopping=False, max_leaf_nodes=settings.get("max_leaf_nodes", 7), l2_regularization=settings.get("l2_regularization", 1.), random_state=SEED)
        scale = False
    elif model == "decision_tree":
        estimator = DecisionTreeClassifier(random_state=SEED)
        scale = False
    elif model == "random_forest":
        estimator = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1, oob_score=True)
        scale = False
    elif model == "adaboost":
        estimator = AdaBoostClassifier(random_state=SEED)
        scale = False
    elif model == "knn":
        estimator = KNeighborsClassifier(n_neighbors=min(5, training_count), n_jobs=1)
    elif model == "naive_bayes":
        estimator = GaussianNB()
    elif model in {"svm_linear", "svm_rbf"}:
        estimator = SVC(kernel="linear" if model == "svm_linear" else "rbf", C=1., random_state=SEED, cache_size=256)
    else:
        raise ValueError(f"Unknown model: {model}")
    steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline([*steps, ("model", estimator)])


def fit_predict(training, target, model, columns=None, configuration=None):
    """Fit only supplied rows; SVM sigmoid calibration uses a later training season."""
    metadata = {"train_count": len(training), "fit_cutoff": pd.to_datetime(training.game_date).max().date().isoformat()}
    if model == "home_rate":
        return np.full(len(target), training.home_win.mean()), metadata
    if model == "elo":
        return target.elo_probability.to_numpy(dtype=float), metadata
    columns = list(columns or STRICT_FEATURES)
    if any(column not in training or column not in target for column in columns):
        raise ValueError("Requested model features are missing")
    if training.home_win.nunique() != 2:
        raise ValueError("Classifier training needs both outcome classes")
    estimator = _pipeline(model, configuration, training_count=len(training))
    if model.startswith("svm_"):
        inner, validation = split_training_validation(training)
        # Explicit time split avoids SVC(probability=True)'s internal random CV.
        estimator = CalibratedClassifierCV(estimator=estimator, method="sigmoid", cv=[(inner, validation)], ensemble=True, n_jobs=1)
    with threadpool_limits(limits=1):
        estimator.fit(training[columns], training.home_win.astype(int))
        probability = estimator.predict_proba(target[columns])[:, 1]
    metadata["feature_columns"] = json.dumps(columns)
    metadata["configuration"] = json.dumps(configuration or {}, sort_keys=True)
    if model == "random_forest":
        metadata["oob_accuracy"] = float(estimator.named_steps["model"].oob_score_)
    if model == "logistic_l1":
        metadata["selected_features"] = json.dumps([column for column, coefficient in zip(columns, estimator.named_steps["model"].coef_[0]) if coefficient != 0])
    return probability, metadata


def select_configuration(training, model, columns=None):
    """Strict-only temporal selection with the plan's deterministic tie order."""
    inner, validation = split_training_validation(training)
    if model in {"logistic", "logistic_l1"}:
        candidates = [{"C": c} for c in (.1, 1., 10.)]
    elif model == "boosted":
        candidates = [{"l2_regularization": l2, "max_leaf_nodes": leaves} for l2 in (1., 0.) for leaves in (7, 15)]
    else:
        return {}
    best, best_loss = None, np.inf
    for candidate in candidates:
        probability, _ = fit_predict(training.iloc[inner], training.iloc[validation], model, columns or feature_columns(), candidate)
        loss = log_loss(training.iloc[validation].home_win, np.clip(probability, 1e-6, 1 - 1e-6), labels=[0, 1])
        if loss < best_loss:
            best, best_loss = candidate, loss
    return best


def _records(target, probability, metadata, *, experiment, protocol, recipe, model, seed=SEED, swap_count=0):
    result = target[["season_id", "game_id", "game_date", "home_win"]].copy()
    result["game_date"] = pd.to_datetime(result.game_date).dt.strftime("%Y-%m-%d")
    for name, value in {"experiment": experiment, "protocol": protocol, "recipe": recipe, "model": model, "seed": seed, "probability": probability, "swap_count": swap_count, "swapped_fraction": swap_count / metadata["train_count"], **metadata}.items():
        result[name] = value
    return result


def _manifest(features, train, test, *, experiment, protocol, season_id, seed=SEED):
    pieces = []
    for role, indices in (("train", train), ("test", test)):
        part = features.iloc[indices][["game_id"]].copy()
        for name, value in {"experiment": experiment, "protocol": protocol, "season_id": season_id, "seed": seed, "role": role}.items():
            part[name] = value
        pieces.append(part)
    return pd.concat(pieces, ignore_index=True)


def run_experiments(features: pd.DataFrame, *, include_appendix=True, include_final=True, final_only=False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run frozen protocols, factorial intervention, H2, and schedule ablation.

    No neural model is silently substituted for the separately specified Keras
    experiment. Random P1/P2 runs are omitted only with ``final_only=True``.
    """
    _check_games(features)
    frame = features.copy().reset_index(drop=True)
    frame["season_id"] = frame.season_id.astype(str)
    predictions, manifests = [], []
    cache = {}
    splits = make_protocol_splits(frame, include_final=include_final, final_only=final_only)
    for split in splits:
        train, test = frame.iloc[split.train_indices], frame.iloc[split.test_indices]
        key = "random" if split.protocol in {"P1", "P2"} else split.season_id
        if key not in cache:
            cache[key] = {model: select_configuration(train, model) for model in ("logistic", "boosted")}
        configurations = cache[key]
        manifests.append(_manifest(frame, split.train_indices, split.test_indices, experiment="protocol", protocol=split.protocol, season_id=split.season_id))
        recipe = "full" if split.protocol == "P2" else "strict"
        for model in ("home_rate", "elo", "logistic", "boosted"):
            probability, metadata = fit_predict(train, test, model, feature_columns(recipe, augment=split.protocol == "P2"), configurations.get(model))
            predictions.append(_records(test, probability, metadata, experiment="protocol", protocol=split.protocol, recipe=recipe, model=model))
        if split.protocol == "P4":
            for recipe in RECIPE_COLUMNS:
                for model in ("logistic", "boosted"):
                    probability, metadata = fit_predict(train, test, model, feature_columns(recipe), configurations[model])
                    predictions.append(_records(test, probability, metadata, experiment="factorial", protocol="P4", recipe=recipe, model=model))
            no_schedule = feature_columns("no_schedule")
            configuration = select_configuration(train, "logistic", no_schedule)
            probability, metadata = fit_predict(train, test, "logistic", no_schedule, configuration)
            predictions.append(_records(test, probability, metadata, experiment="schedule_ablation", protocol="P4", recipe="no_schedule", model="logistic"))
        if include_appendix and split.protocol in {"P2", "P4"}:
            for model in APPENDIX_MODELS:
                configuration = select_configuration(train, model) if model == "logistic_l1" else {}
                probability, metadata = fit_predict(train, test, model, feature_columns(recipe if split.protocol == "P2" else "strict", augment=split.protocol == "P2"), configuration)
                predictions.append(_records(test, probability, metadata, experiment="appendix", protocol=split.protocol, recipe="full" if split.protocol == "P2" else "strict", model=model))
    if not final_only:
        for season in RETROSPECTIVE_SEASONS:
            target_indices = np.flatnonzero(frame.season_id == season)
            if not len(target_indices):
                continue
            target = frame.iloc[target_indices]
            past, _, _ = select_retrospective_training(frame, season, SEED)
            training = frame.iloc[past]
            configurations = {model: select_configuration(training, model) for model in ("logistic", "boosted")}
            reference = {model: fit_predict(training, target, model, feature_columns(), configurations[model]) for model in configurations}
            for seed in RETROSPECTIVE_SEEDS:
                _, retrospective, count = select_retrospective_training(frame, season, seed)
                for protocol, indices in (("PAST", past), ("RETROSPECTIVE", retrospective)):
                    manifests.append(_manifest(frame, indices, target_indices, experiment="retrospective", protocol=protocol, season_id=season, seed=seed))
                for model, configuration in configurations.items():
                    probability, metadata = reference[model]
                    predictions.append(_records(target, probability, metadata, experiment="retrospective", protocol="PAST", recipe="strict", model=model, seed=seed))
                    probability, metadata = fit_predict(frame.iloc[retrospective], target, model, feature_columns(), configuration)
                    predictions.append(_records(target, probability, metadata, experiment="retrospective", protocol="RETROSPECTIVE", recipe="strict", model=model, seed=seed, swap_count=count))
    if not predictions:
        raise ValueError("No eligible experiment targets")
    return pd.concat(predictions, ignore_index=True), pd.concat(manifests, ignore_index=True)
