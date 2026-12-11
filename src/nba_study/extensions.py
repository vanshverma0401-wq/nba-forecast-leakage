"""Runnable exploratory extensions; configuration is fixed before inspection.

The schedule intervals condition on the observed eligible target schedule and
refit a fixed logistic specification on training-date blocks. These are model
scenario contrasts, not identified causal effects of scheduling.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .experiments import (
    SEED, _pipeline, _records, feature_columns, fit_predict,
    make_protocol_splits, select_configuration,
)
from .features import SCHEDULE_FEATURES, STRICT_FEATURES, build_features


TRAVEL_COLUMNS = ["home_travel_km", "away_travel_km"]
SCHEDULE_BOOTSTRAPS = 100
PERMUTATION_REPEATS = 5


def _aligned(games, features):
    if games.game_id.astype(str).duplicated().any() or features.game_id.astype(str).duplicated().any():
        raise ValueError("Extensions require unique game_id values")
    frame = features.copy().reset_index(drop=True)
    frame["game_id"] = frame.game_id.astype(str)
    frame["season_id"] = frame.season_id.astype(str)
    source = games.copy()
    source["game_id"] = source.game_id.astype(str)
    additions = [column for column in source if column not in frame and column != "game_id"]
    if additions:
        frame = frame.merge(source[["game_id", *additions]], on="game_id", how="left", validate="one_to_one")
    return frame


def _configuration(training, columns):
    # One-season learning/development fixtures have no season validation split.
    if training.season_id.nunique() < 2:
        return {"C": 1.}
    return select_configuration(training, "logistic", columns)


def _eligible(frame, columns):
    return frame.loc[frame[columns].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)].copy()


def _predict(training, target, columns, *, experiment, recipe, configuration=None, **metadata):
    configuration = configuration or _configuration(training, columns)
    probability, fitted = fit_predict(training, target, "logistic", columns, configuration)
    fitted.update(metadata)
    return _records(target, probability, fitted, experiment=experiment, protocol="P4", recipe=recipe, model="logistic")


def _block_indices(training, rng, block_days=14):
    """Circular date blocks within each training season; retain all same-day rows."""
    dates = pd.to_datetime(training.game_date).dt.normalize().reset_index(drop=True)
    seasons = training.season_id.astype(str).reset_index(drop=True)
    samples = []
    for season in seasons.unique():
        positions = np.flatnonzero(seasons == season)
        first, last = dates.iloc[positions].min(), dates.iloc[positions].max()
        span = (last - first).days + 1
        day_rows = {}
        for position in positions:
            day_rows.setdefault((dates.iloc[position] - first).days, []).append(position)
        draws = []
        for _ in range(int(np.ceil(span / block_days))):
            start = int(rng.integers(span))
            draws.extend((start + np.arange(block_days)) % span)
        for day in draws[:span]:
            samples.extend(day_rows.get(int(day), []))
    return np.asarray(samples, dtype=int)


def _scenario_profile(training):
    """Choose an observed, clear-schedule joint profile using training rows only."""
    continuous = ["home_rest", "away_rest", *TRAVEL_COLUMNS]
    flags = [column for column in SCHEDULE_FEATURES if column not in continuous]
    candidates = _eligible(training, continuous)
    candidates = candidates.loc[(candidates[flags] == 0).all(axis=1)].copy()
    if candidates.empty:
        raise ValueError("No observed joint neutral schedule profile in training rows")
    reference = _eligible(training, continuous)[continuous].astype(float)
    medians = reference.median()
    scale = reference.std(ddof=0).replace(0, 1.)
    candidates["_distance"] = (((candidates[continuous] - medians) / scale) ** 2).sum(axis=1)
    return candidates.sort_values(["_distance", "game_id"], kind="stable").iloc[0]


def _team_totals(target, difference):
    values = np.concatenate([difference, -difference])
    teams = pd.concat([target.home_team_id, target.away_team_id]).astype(str).to_numpy()
    return pd.Series(values, index=teams).groupby(level=0).sum().sort_index()


def _schedule_scenario(training, target, configuration):
    columns = [*STRICT_FEATURES, *TRAVEL_COLUMNS]
    profile = _scenario_profile(training)
    neutral = target.copy()
    for column in [*SCHEDULE_FEATURES, *TRAVEL_COLUMNS]:
        neutral[column] = profile[column]
    estimator = _pipeline("logistic", configuration)
    with threadpool_limits(limits=1):
        estimator.fit(training[columns], training.home_win.astype(int))
        actual_probability = estimator.predict_proba(target[columns])[:, 1]
        neutral_probability = estimator.predict_proba(neutral[columns])[:, 1]
    difference = actual_probability - neutral_probability
    point = _team_totals(target, difference)
    draws, rng = [], np.random.default_rng(SEED)
    for _ in range(SCHEDULE_BOOTSTRAPS):
        indices = _block_indices(training, rng)
        sample = training.iloc[indices]
        if sample.empty or sample.home_win.nunique() != 2:
            continue
        estimator = _pipeline("logistic", configuration)
        with threadpool_limits(limits=1):
            estimator.fit(sample[columns], sample.home_win.astype(int))
            delta = estimator.predict_proba(target[columns])[:, 1] - estimator.predict_proba(neutral[columns])[:, 1]
        draws.append(_team_totals(target, delta).reindex(point.index).to_numpy())
    if not draws:
        raise ValueError("No valid schedule model bootstrap fits")
    bounds = np.quantile(np.asarray(draws), [.025, .975], axis=0)
    wins = pd.DataFrame({"team_id": point.index, "schedule_wins": point.values,
                         "interval_low": bounds[0], "interval_high": bounds[1]})
    wins["season_id"] = str(target.season_id.iloc[0])
    wins["bootstrap_fits"] = len(draws)
    wins["interval_target"] = "conditional_model_fit_fixed_target_schedule"
    wins["scenario_profile_game_id"] = str(profile.game_id)
    wins["fit_cutoff"] = pd.to_datetime(training.game_date).max().date().isoformat()
    effects = target[["game_id", "season_id", "home_team_id", "away_team_id"]].copy()
    effects["actual_probability"], effects["neutral_probability"] = actual_probability, neutral_probability
    effects["home_schedule_effect"] = difference
    effects["scenario_profile_game_id"] = str(profile.game_id)
    for column in [*SCHEDULE_FEATURES, *TRAVEL_COLUMNS]:
        effects[f"reference_{column}"] = profile[column]
    return wins, effects


def _permutation_table(training, target, *, protocol, recipe):
    columns = feature_columns(recipe, augment=protocol == "P2")
    configuration = _configuration(training, STRICT_FEATURES)
    estimator = _pipeline("logistic", configuration)
    with threadpool_limits(limits=1):
        estimator.fit(training[columns], training.home_win.astype(int))
        importance = permutation_importance(estimator, target[columns], target.home_win.astype(int),
                                             scoring="neg_log_loss", n_repeats=PERMUTATION_REPEATS,
                                             random_state=SEED, n_jobs=1)
    return pd.DataFrame({"protocol": protocol, "recipe": recipe,
                         "season_id": "all" if protocol == "P2" else str(target.season_id.iloc[0]),
                         "feature": columns, "importance_mean": importance.importances_mean,
                         "importance_std": importance.importances_std,
                         "repeats": PERMUTATION_REPEATS,
                         "fit_cutoff": pd.to_datetime(training.game_date).max().date().isoformat()})


def _team_season_tables(frame):
    pieces = []
    for side, opposite in (("home", "away"), ("away", "home")):
        part = pd.DataFrame({"season_id": frame.season_id.astype(str),
                             "team_id": frame[f"{side}_team_id"].astype(str),
                             "wins": frame.home_win if side == "home" else 1 - frame.home_win,
                             "margin": frame[f"{side}_points"] - frame[f"{opposite}_points"],
                             "rest": frame[f"{side}_rest"], "b2b": frame[f"{side}_b2b"],
                             "four_in_six": frame[f"{side}_four_in_six"],
                             "travel": frame.get(f"{side}_travel_km", pd.Series(np.nan, index=frame.index))})
        pieces.append(part)
    summary = pd.concat(pieces).groupby(["season_id", "team_id"], as_index=False).agg(
        season_wins=("wins", "sum"), win_rate=("wins", "mean"), mean_margin=("margin", "mean"),
        mean_rest=("rest", "mean"), mean_travel=("travel", "mean"),
        b2b_rate=("b2b", "mean"), four_in_six_rate=("four_in_six", "mean"))
    training = summary.season_id < "22025"
    if training.sum() < 3:
        return {}
    columns = ["win_rate", "mean_margin", "mean_rest", "mean_travel", "b2b_rate", "four_in_six_rate"]
    preprocessing = Pipeline([("impute", SimpleImputer(keep_empty_features=True)), ("scale", StandardScaler())])
    x_train = preprocessing.fit_transform(summary.loc[training, columns])
    x = preprocessing.transform(summary[columns])
    pca = PCA(n_components=2, random_state=SEED).fit(x_train)
    embedded_train, embedded = pca.transform(x_train), pca.transform(x)
    cluster_count = min(3, len(np.unique(embedded_train.round(10), axis=0)))
    clustering = KMeans(n_clusters=max(1, cluster_count), random_state=SEED, n_init=10).fit(embedded_train)
    labels = clustering.predict(embedded)
    silhouette = (silhouette_score(embedded_train, clustering.labels_)
                  if 1 < cluster_count < len(embedded_train) else np.nan)
    points = summary.copy()
    points["pc1"], points["pc2"] = embedded[:, 0], embedded[:, 1]
    points["cluster"], points["is_training"] = labels, training
    pca_summary = pd.DataFrame([{"training_through": "22024", "training_team_seasons": int(training.sum()),
                                 "silhouette_training": silhouette,
                                 "pc1_variance": pca.explained_variance_ratio_[0],
                                 "pc2_variance": pca.explained_variance_ratio_[1]}])
    schedule_columns = ["mean_rest", "mean_travel", "b2b_rate", "four_in_six_rate"]
    regression = Pipeline([("impute", SimpleImputer(keep_empty_features=True)),
                           ("scale", StandardScaler()), ("linear", LinearRegression())])
    regression.fit(summary.loc[training, schedule_columns], summary.loc[training, "season_wins"])
    residuals = summary.copy()
    residuals["predicted_season_wins"] = regression.predict(summary[schedule_columns])
    residuals["residual"] = residuals.season_wins - residuals.predicted_season_wins
    residuals["is_training"] = training
    return {"team_season_pca": points, "pca_summary": pca_summary, "team_season_residuals": residuals}


def run_neural(features, *, epochs=40, patience=5):
    """Lazy compatibility wrapper for the independently verified Keras module."""
    from .neural import run_neural as run_keras_experiment

    return run_keras_experiment(features, epochs=epochs, patience=patience)


def run_extensions(games: pd.DataFrame, features: pd.DataFrame, *, include_neural=True) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Run exploratory comparisons on common eligible games and historical fits."""
    frame = _aligned(games, features)
    splits = make_protocol_splits(frame)
    forwards = [split for split in splits if split.protocol == "P4"]
    predictions, importance, schedule_wins, schedule_effects, learning, status = [], [], [], [], [], []
    forms = {window: _aligned(games, build_features(games, form_window=window)) for window in (5, 10, 20)}
    retained = games.loc[~games.season_id.astype(str).isin(["22019", "22020"])].copy()
    pandemic = _aligned(retained, build_features(retained))
    for split in forwards:
        training, target = frame.iloc[split.train_indices], frame.iloc[split.test_indices]
        for window, modified in forms.items():
            train = modified.loc[modified.season_id < split.season_id]
            test = modified.loc[modified.season_id == split.season_id]
            predictions.append(_predict(train, test, STRICT_FEATURES, experiment="form_sensitivity", recipe=f"window_{window}"))
        for recipe, modified in (("all_seasons", frame), ("exclude_2019_2020", pandemic)):
            train = modified.loc[modified.season_id < split.season_id]
            test = modified.loc[modified.game_id.isin(target.game_id)]
            predictions.append(_predict(train, test, STRICT_FEATURES, experiment="pandemic_sensitivity", recipe=recipe))

        if set(TRAVEL_COLUMNS).issubset(frame):
            train, test = _eligible(training, TRAVEL_COLUMNS), _eligible(target, TRAVEL_COLUMNS)
            if not train.empty and not test.empty and train.home_win.nunique() == 2:
                travel_configuration = _configuration(train, [*STRICT_FEATURES, *TRAVEL_COLUMNS])
                for recipe, columns in (("no_travel", STRICT_FEATURES), ("with_travel", [*STRICT_FEATURES, *TRAVEL_COLUMNS])):
                    predictions.append(_predict(train, test, columns, experiment="travel_ablation", recipe=recipe,
                                                configuration=travel_configuration if recipe == "with_travel" else None,
                                                eligible_test_games=len(test), full_test_games=len(target)))
                try:
                    wins, effects = _schedule_scenario(train, test, travel_configuration)
                    wins["eligible_test_games"], wins["full_test_games"] = len(test), len(target)
                    schedule_wins.append(wins)
                    schedule_effects.append(effects)
                except ValueError as error:
                    status.append({"component": "schedule_wins", "season_id": split.season_id,
                                   "status": "unavailable", "reason": str(error)})

        pairs = []
        for suffix in ("players", "top8_minutes"):
            columns = [f"{side}_{when}_{suffix}" for when in ("previous", "current") for side in ("home", "away")]
            if set(columns).issubset(frame):
                pairs.append(columns)
        player_columns = [column for columns in pairs for column in columns]
        if player_columns:
            train, test = _eligible(training, player_columns), _eligible(target, player_columns)
            if not train.empty and not test.empty and train.home_win.nunique() == 2:
                for recipe, when in (("previous_game", "previous"), ("current_game", "current"), ("without_players", None)):
                    columns = [*STRICT_FEATURES, *[column for column in player_columns if when and f"_{when}_" in column]]
                    predictions.append(_predict(train, test, columns, experiment="player_history", recipe=recipe,
                                                eligible_test_games=len(test), full_test_games=len(target)))

        if split.season_id == "22025":
            seasons = sorted(training.season_id.unique())
            for count in range(1, len(seasons) + 1):
                train = training.loc[training.season_id.isin(seasons[-count:])]
                predictions.append(_predict(train, target, STRICT_FEATURES, experiment="learning_curve",
                                            recipe=f"seasons_{count}", configuration={"C": 1.}, training_seasons=count))
                learning.append({"training_seasons": count, "train_count": len(train), "C": 1.,
                                 "season_id": split.season_id, "fit_cutoff": pd.to_datetime(train.game_date).max().date().isoformat()})
            importance.append(_permutation_table(training, target, protocol="P4", recipe="strict"))
    random_split = next((split for split in splits if split.protocol == "P2"), None)
    if random_split is not None:
        importance.append(_permutation_table(frame.iloc[random_split.train_indices], frame.iloc[random_split.test_indices],
                                            protocol="P2", recipe="full"))
    tables = _team_season_tables(frame)
    for name, pieces in (("schedule_wins", schedule_wins), ("schedule_game_effects", schedule_effects),
                         ("permutation_importance", importance)):
        tables[name] = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()
    tables["learning_curve"] = pd.DataFrame(learning)
    if include_neural:
        try:
            predictions.append(run_neural(frame))
            status.append({"component": "neural", "status": "complete", "reason": "Keras backend recorded per prediction"})
        except ImportError as error:
            status.append({"component": "neural", "status": "dependency_unavailable", "reason": str(error)})
    for component, present in (("travel_ablation", set(TRAVEL_COLUMNS).issubset(frame)),
                               ("player_history", any(column.startswith("home_previous_") for column in frame))):
        status.append({"component": component, "status": "complete" if present else "source_unavailable",
                       "reason": "Predictions use common eligible games" if present else "Required source columns absent"})
    tables["extension_status"] = pd.DataFrame(status)
    return pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame(), tables
