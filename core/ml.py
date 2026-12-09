"""Regression, classification, clustering, conformal prediction and training.

Data split (stratified by property type):
    60% train        fit every model
    20% calibration  residuals for conformal prediction ranges
    20% test         final evaluation, used once

Everything runs single-threaded and trains in seconds on a laptop.
"""

import time
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_absolute_percentage_error, r2_score, silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from . import config, data, fairness


# ----------------------------------------------------------------- preprocessing
def preprocessor(scale: bool = True) -> ColumnTransformer:
    """The same transformations for every model, fitted on training data only."""
    num = [("impute", SimpleImputer(strategy="median"))] + ([("scale", StandardScaler())] if scale else [])
    epc = [("encode", OrdinalEncoder(categories=[config.EPC_RATINGS], handle_unknown="use_encoded_value",
                                     unknown_value=np.nan)),
           ("impute", SimpleImputer(strategy="median"))] + ([("scale", StandardScaler())] if scale else [])
    return ColumnTransformer(
        [("num", Pipeline(num), config.NUMERIC),
         ("epc", Pipeline(epc), [config.ORDINAL]),          # A..G is ordered: encode as 0..6
         ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), config.CATEGORICAL)],
        sparse_threshold=0.0, verbose_feature_names_out=False)


def group_feature(name: str) -> str:
    """Map a one-hot column (area_Hillcrest) back to its original feature (area)."""
    return next((c for c in config.CATEGORICAL if name.startswith(c + "_")), name)


# ---------------------------------------------------------------- 1. regression
def regressors() -> dict[str, Pipeline]:
    return {
        "Ridge regression (baseline)": Pipeline([("prep", preprocessor()), ("model", Ridge(alpha=1.0))]),
        "Random forest": Pipeline([("prep", preprocessor(scale=False)),
                                   ("model", RandomForestRegressor(200, min_samples_leaf=2, n_jobs=1,
                                                                   random_state=config.SEED))]),
        "Gradient boosting": Pipeline([("prep", preprocessor(scale=False)),
                                       ("model", HistGradientBoostingRegressor(
                                           learning_rate=0.06, max_iter=400, min_samples_leaf=20,
                                           l2_regularization=0.1, random_state=config.SEED))]),
    }


def regression_scores(y, pred) -> dict:
    return {"MAE (£)": mean_absolute_error(y, pred), "MAPE (%)": mean_absolute_percentage_error(y, pred) * 100,
            "R²": r2_score(y, pred)}


# ----------------------------------------- advanced element: conformal prediction
def conformal_q(residuals: np.ndarray, alpha: float) -> float:
    """Split-conformal quantile: the ceil((n+1)(1-alpha))/n quantile of residuals.

    Guarantee: P(true value inside the range) >= 1 - alpha, assuming only that
    new homes are exchangeable with the calibration homes (no normality).
    """
    n = len(residuals)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(residuals, level, method="higher"))


@dataclass
class Conformal:
    """Price ranges; Mondrian = a separate guarantee for each property type."""
    residuals: np.ndarray        # |log y - log y_hat| on the calibration set
    groups: np.ndarray

    def q(self, alpha: float, group: str | None = None) -> float:
        r = self.residuals if group is None else self.residuals[self.groups == group]
        return conformal_q(r if len(r) >= 30 else self.residuals, alpha)

    def interval(self, log_pred: np.ndarray, groups, alpha: float = 0.1, mondrian: bool = True):
        q = np.array([self.q(alpha, g if mondrian else None) for g in groups])
        return np.exp(log_pred - q), np.exp(log_pred), np.exp(log_pred + q)


def coverage_table(conf: Conformal, log_pred, y, groups, alpha=0.1, mondrian=True) -> pd.DataFrame:
    lo, mid, hi = conf.interval(log_pred, groups, alpha, mondrian)
    f = pd.DataFrame({"group": groups, "covered": (y >= lo) & (y <= hi), "width": (hi - lo) / 2 / mid * 100})
    t = f.groupby("group").agg(coverage=("covered", "mean"), half_width_pct=("width", "mean"), n=("covered", "size"))
    t.loc["All"] = [f["covered"].mean(), f["width"].mean(), len(f)]
    return t


# ------------------------------------------------------------ 2. classification
def classifiers() -> dict[str, Pipeline]:
    return {
        "Logistic regression": Pipeline([("prep", preprocessor()),
                                         ("model", LogisticRegression(max_iter=2000))]),
        "Random forest": Pipeline([("prep", preprocessor(scale=False)),
                                   ("model", RandomForestClassifier(200, min_samples_leaf=2, n_jobs=1,
                                                                    random_state=config.SEED))]),
    }


def price_bands(prices, edges=None):
    """Budget / Mid-market / Premium using tertiles of the training prices."""
    edges = list(np.quantile(prices, [1 / 3, 2 / 3])) if edges is None else edges
    return np.array(config.PRICE_BANDS)[np.searchsorted(edges, np.asarray(prices), side="right")], edges


# ---------------------------------------------------------------- 3. clustering
CLUSTER_FEATURES = ["bedrooms", "bathrooms", "floor_area_sqm", "age_years", "distance_to_centre_km",
                    "distance_to_station_km", "school_rating", "crime_index", "has_garden", "has_parking"]


def segment(df: pd.DataFrame, k: int = 4) -> dict:
    """K-means on physical and location attributes (not price)."""
    X = StandardScaler().fit_transform(df[CLUSTER_FEATURES].astype(float))
    sample = np.random.default_rng(0).choice(len(X), min(len(X), 1500), replace=False)
    silhouettes = {}
    for kk in range(2, 9):
        lab = KMeans(kk, n_init=5, random_state=config.SEED).fit_predict(X)
        silhouettes[kk] = float(silhouette_score(X[sample], lab[sample]))
    labels = KMeans(k, n_init=10, random_state=config.SEED).fit_predict(X)
    prof = df.assign(segment=labels).groupby("segment").agg(
        homes=("price", "size"), avg_price=("price", "mean"), floor_area=("floor_area_sqm", "mean"),
        bedrooms=("bedrooms", "mean"), age=("age_years", "mean"), km_to_centre=("distance_to_centre_km", "mean"),
        flats=("property_type", lambda s: (s == "Flat").mean() * 100), garden=("has_garden", "mean"))
    avg = df[["floor_area_sqm", "distance_to_centre_km", "age_years"]].mean()

    def name(r):
        size = ("Large" if r.floor_area > 1.2 * avg.floor_area_sqm
                else "Compact" if r.floor_area < 0.8 * avg.floor_area_sqm else "Mid-size")
        where = ("central" if r.km_to_centre < 0.8 * avg.distance_to_centre_km
                 else "outer" if r.km_to_centre > 1.2 * avg.distance_to_centre_km else "suburban")
        age = " period" if r.age > 1.4 * avg.age_years else " modern" if r.age < 0.6 * avg.age_years else ""
        return f"{size}{age} {where} homes"

    prof.index = [f"{i + 1}. {name(r)}" for i, r in prof.iterrows()]
    pcs = PCA(2, random_state=0).fit_transform(X)
    return {"labels": np.array(prof.index)[labels], "profiles": prof, "silhouette": silhouettes,
            "pca": pd.DataFrame({"PC1": pcs[:, 0], "PC2": pcs[:, 1]})}


# ----------------------------------------------------------------------- training
@dataclass
class Trained:
    model: Pipeline                       # production valuation model (gradient boosting)
    conformal: Conformal
    classifier: Pipeline
    band_edges: list
    reg_scores: pd.DataFrame
    clf_scores: dict
    coverage: dict
    audit: dict
    split: dict
    seconds: float


def train(df: pd.DataFrame | None = None, log=print) -> Trained:
    start = time.perf_counter()
    df = data.load() if df is None else df
    idx = np.arange(len(df))
    tr, rest = train_test_split(idx, test_size=0.4, random_state=config.SEED, stratify=df["property_type"])
    cal, te = train_test_split(rest, test_size=0.5, random_state=config.SEED, stratify=df["property_type"].iloc[rest])
    X, y = df[config.FEATURES], df[config.TARGET].to_numpy()
    log(f"Rows: train {len(tr)}, calibration {len(cal)}, test {len(te)}")

    # 1. Regression on log(price), so errors are relative (percent).
    fitted, rows = {}, []
    for name, pipe in regressors().items():
        t0 = time.perf_counter()
        pipe.fit(X.iloc[tr], np.log(y[tr]))
        fitted[name] = pipe
        rows.append({"model": name, **regression_scores(y[te], np.exp(pipe.predict(X.iloc[te]))),
                     "train_s": time.perf_counter() - t0})
        log(f"  {name:<28} MAPE {rows[-1]['MAPE (%)']:5.2f}%  R² {rows[-1]['R²']:.3f}")
    reg_scores = pd.DataFrame(rows).set_index("model")
    model = fitted["Gradient boosting"]   # accurate, fast, and exactly explainable with SHAP

    # Advanced element: conformal calibration.
    conf = Conformal(np.abs(np.log(y[cal]) - model.predict(X.iloc[cal])), df["property_type"].iloc[cal].to_numpy())
    log_te = model.predict(X.iloc[te])
    groups_te = df["property_type"].iloc[te].to_numpy()
    coverage = {"standard": coverage_table(conf, log_te, y[te], groups_te, mondrian=False),
                "mondrian": coverage_table(conf, log_te, y[te], groups_te, mondrian=True)}
    log(f"  90% range coverage on test: {coverage['mondrian'].loc['All', 'coverage']:.1%}")

    # 2. Classification of price band.
    bands_tr, edges = price_bands(y[tr])
    bands_te, _ = price_bands(y[te], edges)
    clf_scores, best, best_f1 = {}, None, -1.0
    for name, pipe in classifiers().items():
        p = pipe.fit(X.iloc[tr], bands_tr).predict(X.iloc[te])
        s = {"accuracy": accuracy_score(bands_te, p), "macro F1": f1_score(bands_te, p, average="macro"),
             "confusion": confusion_matrix(bands_te, p, labels=config.PRICE_BANDS)}
        clf_scores[name] = s
        log(f"  {name:<28} accuracy {s['accuracy']:.3f}  macro-F1 {s['macro F1']:.3f}")
        if s["macro F1"] > best_f1:
            best, best_f1 = pipe, s["macro F1"]

    # Responsible-AI check: errors by group on the test set.
    audit = fairness.audit(df.iloc[te].assign(predicted=np.exp(log_te)))
    return Trained(model, conf, best, edges, reg_scores, clf_scores, coverage, audit,
                   {"train": tr, "cal": cal, "test": te}, time.perf_counter() - start)


def save(t: Trained) -> None:
    config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(t, config.MODEL_PATH, compress=3)


def load_trained() -> Trained:
    return joblib.load(config.MODEL_PATH)
