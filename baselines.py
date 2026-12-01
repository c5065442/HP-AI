"""Baseline models the tuned network has to beat.

1. Linear Regression - the simplest regression model; assumes price is a
   weighted sum of the features.
2. Default MLP        - scikit-learn's neural network with its out-of-the-box
   settings (one hidden layer of 100 neurons), i.e. "no tuning at all".
"""
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor

import config


def metrics(y_true, y_pred) -> dict:
    return {"rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred))}


def run_baselines(s) -> dict:
    out = {}
    models = {
        "Linear Regression": LinearRegression(),
        "Default MLP": MLPRegressor(max_iter=config.FINAL_MAX_ITER,
                                    early_stopping=True, random_state=0),
    }
    for name, model in models.items():
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(s.X_train, s.y_train)
        fit_time = time.perf_counter() - t0
        out[name] = {"val": metrics(s.y_val, model.predict(s.X_val)),
                     "test": metrics(s.y_test, model.predict(s.X_test)),
                     "fit_time": fit_time, "model": model}
        print(f"  {name:18s} test RMSE {out[name]['test']['rmse']:.4f}  "
              f"R2 {out[name]['test']['r2']:.3f}")
    return out
