"""Data loading and preprocessing for the California Housing dataset."""
from dataclasses import dataclass

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import config


@dataclass
class Splits:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    X_tune: np.ndarray       # subset of X_train used during the search
    y_tune: np.ndarray
    feature_names: list
    scaler: StandardScaler


def load_splits(random_state: int = config.RANDOM_STATE) -> Splits:
    """Return train / validation / test splits, scaled on training data only.

    The scaler is fitted on the training rows only, so no information from
    the validation or test sets leaks into training (a common mistake).
    Target = median house value in units of $100,000.
    """
    ds = fetch_california_housing()
    X, y, names = ds.data, ds.target, list(ds.feature_names)

    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=random_state)
    val_frac = config.VAL_SIZE / (1 - config.TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=val_frac, random_state=random_state)

    scaler = StandardScaler().fit(X_train)
    X_train, X_val, X_test = (scaler.transform(a) for a in (X_train, X_val, X_test))

    rng = np.random.default_rng(random_state)
    idx = rng.choice(len(X_train), size=min(config.TUNING_SUBSET, len(X_train)),
                     replace=False)
    return Splits(X_train, y_train, X_val, y_val, X_test, y_test,
                  X_train[idx], y_train[idx], names, scaler)
