"""Explainable AI (XAI) with SHAP.

SHAP (SHapley Additive exPlanations) splits each individual prediction into
a contribution from every feature, based on Shapley values from cooperative
game theory:

    prediction = average prediction + sum(feature contributions)

Global importance = mean absolute SHAP value of each feature across houses.
Local explanation = the contributions for one specific house.
A model-agnostic permutation explainer is used because a neural network has
no built-in feature importance.
"""
import numpy as np
import shap


def make_explainer(predict_fn, X_background, feature_names):
    masker = shap.maskers.Independent(X_background, max_samples=len(X_background))
    return shap.Explainer(predict_fn, masker, feature_names=feature_names,
                          algorithm="permutation")


def explain(predict_fn, X_background, X_explain, feature_names, seed=0):
    explainer = make_explainer(predict_fn, X_background, feature_names)
    sv = explainer(X_explain, silent=True)
    importance = dict(zip(feature_names, np.abs(sv.values).mean(axis=0).round(4)))
    return sv, dict(sorted(importance.items(), key=lambda kv: -kv[1]))
