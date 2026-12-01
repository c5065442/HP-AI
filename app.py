"""Interactive web demo (Streamlit).

    streamlit run app.py

Tab 1 - Predict: sliders for each feature, predicted price and a SHAP
        explanation of that single prediction.
Tab 2 - Experiment results: the GA vs grid vs random comparison, convergence,
        Pareto front and global SHAP importance from run_experiments.py.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import config
from predict import HELP, load_bundle, predict_with_explanation

st.set_page_config(page_title="Property Price Predictor", layout="wide")
st.title("Property Price Predictor")
st.caption("Neural network tuned by a genetic algorithm, explained with SHAP - "
           "California Housing (1990 census)")

bundle = load_bundle()
names = bundle["feature_names"]
raw_bg = bundle["scaler"].inverse_transform(bundle["shap_background"])
tab1, tab2 = st.tabs(["Predict", "Experiment results"])

with tab1:
    left, right = st.columns([1, 1.3])
    values = {}
    with left:
        st.subheader("House / neighbourhood")
        for i, n in enumerate(names):
            lo, hi = np.percentile(raw_bg[:, i], [1, 99])
            values[n] = st.slider(f"{n} - {HELP[n]}", float(lo), float(hi),
                                  float(np.median(raw_bg[:, i])))
    price, base, contrib = predict_with_explanation(bundle, values)
    with right:
        st.metric("Predicted median house value", f"${price:,.0f}",
                  delta=f"{price - base:+,.0f} vs average")
        order = sorted(contrib, key=lambda k: abs(contrib[k]))
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.barh(order, [contrib[k] for k in order],
                color=["#257de0" if contrib[k] > 0 else "#f47230" for k in order])
        ax.axvline(0, color="#666", lw=0.8)
        ax.set_xlabel("Contribution to price ($)")
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig)
        unused = [n for n, m in zip(names, bundle["mask"]) if not m]
        if unused:
            st.info("The GA's feature selection dropped: " + ", ".join(unused))
        st.warning("Educational demo. Do not use for real valuations - the data is "
                   "from 1990 and prices are capped at $500k.")

with tab2:
    path = config.OUTPUT_DIR / "results.json"
    if path.exists():
        res = json.loads(path.read_text())
        rows = [{"Method": m, "Test RMSE ($100k)": round(v["test_rmse"]["mean"], 4),
                 "Test R²": round(v["test_r2"]["mean"], 3),
                 "Time (s)": round(v["time_s"]["mean"], 1)}
                for m, v in res["summary"].items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.write("**Deployed model:**", res["deployed"]["description"])
    for f in ["method_comparison", "convergence", "pareto_front", "shap_bar", "shap_beeswarm"]:
        p = config.FIG_DIR / f"{f}.png"
        if p.exists():
            st.image(str(p))
