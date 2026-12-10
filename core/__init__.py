"""Core machine-learning logic for the Property Price Predictor.

Four techniques:
  1. Regression       predict sale price (+ conformal prediction ranges: advanced element)
  2. Classification   predict the price band: Budget / Mid-market / Premium
  3. Clustering       K-means market segments
  4. Explainable AI   SHAP explanations of every valuation

config    paths, feature lists, fictional neighbourhoods
data      synthetic housing data generator
ml        preprocessing, regression, classification, clustering, conformal, training
explain   SHAP explanations
fairness  error and bias audit by group (responsible-AI check)
"""
