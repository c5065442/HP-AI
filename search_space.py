"""Hyperparameter search space, chromosome decoding and the fitness function.

A chromosome is a list of 16 real numbers in [0, 1]:

    gene 0      number of hidden layers        -> 1, 2 or 3
    genes 1-3   neurons in layers 1..3         -> 16 .. 256 (log scale)
    gene 4      learning rate                  -> 1e-4 .. 3e-2 (log scale)
    gene 5      L2 penalty (alpha)             -> 1e-6 .. 1e-1 (log scale)
    gene 6      activation                     -> relu / tanh
    gene 7      batch size                     -> 32, 64, 128, 256
    genes 8-15  feature mask (one per feature) -> include if gene >= 0.5

Keeping every gene in [0, 1] lets us use standard real-valued crossover and
Gaussian mutation from DEAP and decode afterwards, rather than writing
custom operators for each data type.
"""
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_squared_error
from sklearn.neural_network import MLPRegressor

import config

N_HYPER_GENES = 8
N_FEATURES = 8
N_GENES = N_HYPER_GENES + N_FEATURES
ACTIVATIONS = ["relu", "tanh"]
BATCH_SIZES = [32, 64, 128, 256]


def _log_scale(g, lo, hi):
    return float(10 ** (np.log10(lo) + g * (np.log10(hi) - np.log10(lo))))


def _pick(g, options):
    return options[min(int(g * len(options)), len(options) - 1)]


def decode(chromosome) -> dict:
    """Translate a chromosome (list of floats) into model settings."""
    g = np.clip(np.asarray(chromosome, dtype=float), 0.0, 1.0)
    n_layers = _pick(g[0], [1, 2, 3])
    layers = tuple(int(round(_log_scale(g[1 + i], 16, 256))) for i in range(n_layers))
    mask = [bool(v >= 0.5) for v in g[N_HYPER_GENES:]]
    if not any(mask):                      # a model needs at least one input
        mask[int(np.argmax(g[N_HYPER_GENES:]))] = True
    return {
        "hidden_layer_sizes": layers,
        "learning_rate_init": round(_log_scale(g[4], 1e-4, 3e-2), 6),
        "alpha": round(_log_scale(g[5], 1e-6, 1e-1), 8),
        "activation": _pick(g[6], ACTIVATIONS),
        "batch_size": _pick(g[7], BATCH_SIZES),
        "feature_mask": tuple(mask),
    }


def params_key(params: dict) -> tuple:
    """Hashable key so identical settings are never trained twice (cache)."""
    return tuple(sorted(params.items()))


def build_model(params: dict, max_iter: int, random_state: int = 0) -> MLPRegressor:
    return MLPRegressor(
        hidden_layer_sizes=params["hidden_layer_sizes"],
        learning_rate_init=params["learning_rate_init"],
        alpha=params["alpha"],
        activation=params["activation"],
        batch_size=params["batch_size"],
        max_iter=max_iter,
        early_stopping=True,          # stop when an internal 10% split stalls
        n_iter_no_change=10,
        random_state=random_state,
    )


# ---- Fitness evaluation (runs inside worker processes) ----------------------
_DATA = {}


def init_worker():
    """Load data once per worker process instead of once per evaluation."""
    from data import load_splits
    s = load_splits()
    _DATA.update(X_tune=s.X_tune, y_tune=s.y_tune, X_val=s.X_val, y_val=s.y_val)


def evaluate(params: dict) -> float:
    """Fitness = validation RMSE (lower is better)."""
    if not _DATA:
        init_worker()
    mask = np.array(params["feature_mask"])
    model = build_model(params, max_iter=config.SEARCH_MAX_ITER)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        try:
            model.fit(_DATA["X_tune"][:, mask], _DATA["y_tune"])
            pred = model.predict(_DATA["X_val"][:, mask])
        except (ValueError, FloatingPointError):
            return 99.0                 # diverged network -> very poor fitness
    if not np.all(np.isfinite(pred)):
        return 99.0
    return float(np.sqrt(mean_squared_error(_DATA["y_val"], pred)))
