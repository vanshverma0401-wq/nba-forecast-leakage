"""Supplementary, temporally validated Keras classifier on the frozen splits.

Keras/JAX imports are lazy. Importing this module does not initialize a backend,
read data, or fit a model. The caller controls experiment/result exposure.
"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .experiments import (
    SEED,
    feature_columns,
    make_protocol_splits,
    split_training_validation,
)


NEURAL_SPEC = {
    "hidden_units": [16, 8],
    "hidden_activation": "relu",
    "dropout": 0.2,
    "output_activation": "sigmoid",
    "optimizer": "Adam",
    "learning_rate": 0.001,
    "batch_size": 256,
    "backend": "jax",
    "platform": "cpu",
    "seed": SEED,
    "tuning": "newest outer-training season; strict inputs; minimum validation loss",
    "p2_epochs": "reuse strict P1 selected epoch count",
}


def _load_keras():
    os.environ.setdefault("KERAS_BACKEND", "jax")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import keras

    if keras.backend.backend() != "jax":
        raise RuntimeError("Run the neural experiment with KERAS_BACKEND=jax")
    if os.environ.get("JAX_PLATFORMS") != "cpu":
        raise RuntimeError("Run the neural experiment with JAX_PLATFORMS=cpu")
    return keras


def _preprocessor():
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])


def _model(keras, n_features):
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)
    model = keras.Sequential([
        keras.layers.Input(shape=(n_features,)),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dropout(0.2, seed=SEED),
        keras.layers.Dense(8, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss=keras.losses.BinaryCrossentropy(),
        jit_compile=True,
    )
    return model


def _selected_epochs(keras, training, epochs, patience):
    """Fit preprocessing on older training rows, leaving validation untouched."""
    older, validation = split_training_validation(training)
    columns = feature_columns("strict")
    prep = _preprocessor()
    x = prep.fit_transform(training.iloc[older][columns]).astype("float32")
    x_validation = prep.transform(training.iloc[validation][columns]).astype("float32")
    y = training.iloc[older].home_win.to_numpy(dtype="float32")
    y_validation = training.iloc[validation].home_win.to_numpy(dtype="float32")
    model = _model(keras, x.shape[1])
    history = model.fit(
        x, y,
        validation_data=(x_validation, y_validation),
        epochs=epochs,
        batch_size=NEURAL_SPEC["batch_size"],
        shuffle=True,
        callbacks=[keras.callbacks.EarlyStopping(
            monitor="val_loss", mode="min", patience=patience,
            restore_best_weights=True,
        )],
        verbose=0,
    )
    losses = np.asarray(history.history["val_loss"], dtype=float)
    if not len(losses) or not np.isfinite(losses).all():
        raise ValueError("Neural validation did not produce finite losses")
    return int(np.argmin(losses)) + 1


def _refit_predict(keras, training, target, columns, epochs):
    """Fresh preprocessing/model refit to all allowed outer training rows."""
    prep = _preprocessor()
    x = prep.fit_transform(training[columns]).astype("float32")
    x_target = prep.transform(target[columns]).astype("float32")
    y = training.home_win.to_numpy(dtype="float32")
    model = _model(keras, x.shape[1])
    model.fit(x, y, epochs=epochs, batch_size=NEURAL_SPEC["batch_size"], shuffle=True, verbose=0)
    probability = np.asarray(model.predict(x_target, batch_size=512, verbose=0)).reshape(-1)
    if len(probability) != len(target) or not np.isfinite(probability).all():
        raise ValueError("Neural predictions must be finite and aligned to target games")
    if not ((probability >= 0) & (probability <= 1)).all():
        raise ValueError("Neural probabilities must lie in [0, 1]")
    return probability


def run_neural(features: pd.DataFrame, *, epochs=40, patience=5) -> pd.DataFrame:
    """Fit the supplementary network under the exact frozen P1–P4 game splits.

    Temporal validation selects the epoch count on strict inputs. P2 uses that
    P1 choice while adding full-season columns; the architecture never changes.
    Each model is then fitted from scratch on all allowed training rows. P3 is
    an alias of the final P4 origin and reuses its exact predictions.
    """
    if not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if not isinstance(patience, int) or patience < 0:
        raise ValueError("patience must be a nonnegative integer")
    frame = features.copy().reset_index(drop=True)
    splits = make_protocol_splits(frame)
    keras = _load_keras()
    choices, fitted, rows = {}, {}, []
    with threadpool_limits(limits=1):
        for split in splits:
            training = frame.iloc[split.train_indices]
            target = frame.iloc[split.test_indices]
            if training.home_win.nunique() != 2:
                raise ValueError("Neural training requires both outcome classes")
            origin = "random" if split.protocol in {"P1", "P2"} else split.season_id
            if origin not in choices:
                choices[origin] = _selected_epochs(keras, training, epochs, patience)
            selected = choices[origin]
            recipe = "full" if split.protocol == "P2" else "strict"
            columns = feature_columns(recipe, augment=split.protocol == "P2")
            fit_key = origin, recipe
            if fit_key not in fitted:
                fitted[fit_key] = _refit_predict(keras, training, target, columns, selected)
            probability = fitted[fit_key]
            result = target[["game_id", "season_id", "game_date", "home_win"]].copy()
            result["season_id"] = result.season_id.astype(str)
            result["game_date"] = pd.to_datetime(result.game_date).dt.strftime("%Y-%m-%d")
            metadata = {
                "experiment": "neural", "protocol": split.protocol,
                "recipe": recipe, "model": "keras_nn", "seed": SEED,
                "fit_cutoff": pd.to_datetime(training.game_date).max().date().isoformat(),
                "train_count": len(training), "selected_epochs": selected,
                "feature_columns": json.dumps(columns),
                "configuration": json.dumps({**NEURAL_SPEC, "max_epochs": epochs,
                                             "patience": patience, "selected_epochs": selected}, sort_keys=True),
            }
            for name, value in metadata.items():
                result[name] = value
            result["probability"] = probability
            rows.append(result)
    keras.backend.clear_session()
    if not rows:
        raise ValueError("No eligible neural experiment targets")
    return pd.concat(rows, ignore_index=True)
