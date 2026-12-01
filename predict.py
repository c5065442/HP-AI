"""Command-line price predictor with a per-prediction SHAP explanation.

Works in any terminal - no IDE needed. Uses the model saved by
run_experiments.py (outputs/model.joblib).

    python predict.py --MedInc 8.3 --HouseAge 41 --AveRooms 6.9 --AveBedrms 1.0 \
        --Population 322 --AveOccup 2.5 --Latitude 37.88 --Longitude -122.23

Any feature not given defaults to the training-set median.
"""
import argparse

import joblib
import numpy as np

import config
from explain import make_explainer

HELP = {"MedInc": "median household income in block group ($10k)",
        "HouseAge": "median house age (years)",
        "AveRooms": "average rooms per household",
        "AveBedrms": "average bedrooms per household",
        "Population": "block group population",
        "AveOccup": "average occupants per household",
        "Latitude": "latitude", "Longitude": "longitude"}


def load_bundle():
    path = config.OUTPUT_DIR / "model.joblib"
    if not path.exists():
        raise SystemExit("No trained model found - run `python run_experiments.py` first.")
    return joblib.load(path)


def predict_with_explanation(bundle, raw_values):
    """raw_values: dict feature -> value in original units. Returns price, contributions."""
    names = bundle["feature_names"]
    x = bundle["scaler"].transform(np.array([[raw_values[n] for n in names]]))
    mask = bundle["mask"]
    f = lambda X: bundle["model"].predict(X[:, mask])
    sv = make_explainer(f, bundle["shap_background"], names)(x)
    contrib = dict(zip(names, sv.values[0] * 100_000))
    return float(f(x)[0]) * 100_000, float(sv.base_values[0]) * 100_000, contrib


def main():
    b = load_bundle()
    names = b["feature_names"]
    medians = dict(zip(names, b["scaler"].inverse_transform(
        np.median(b["shap_background"], axis=0, keepdims=True))[0]))
    ap = argparse.ArgumentParser(description="Predict a California block-group house value")
    for n in names:
        ap.add_argument(f"--{n}", type=float, default=medians[n], help=HELP.get(n, n))
    args = vars(ap.parse_args())

    price, base, contrib = predict_with_explanation(b, args)
    print(f"\nPredicted median house value: ${price:,.0f}")
    print(f"Average prediction (baseline): ${base:,.0f}\n")
    print("How each feature moved the price (SHAP):")
    for n, c in sorted(contrib.items(), key=lambda kv: -abs(kv[1])):
        used = "" if b["mask"][names.index(n)] else "  (not used by model)"
        print(f"  {n:11s} = {args[n]:>9.2f}   {c:+12,.0f}{used}")
    print("\nNote: trained on 1990 US census data; values are not current prices.")


if __name__ == "__main__":
    main()
