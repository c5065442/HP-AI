import math

import altair as alt
import streamlit as st

from ui import get_explainer, get_trained, home_form, money

t = get_trained()
st.caption("Describe a property. Regression gives the value and range, classification gives the price band, "
           "and SHAP explains the result.")

home = home_form("valuation_form")
confidence = st.segmented_control("Range confidence", [80, 90, 95], default=90, required=True,
                                  format_func=lambda c: f"{c}%", key="confidence")

lo, mid, hi = t.conformal.interval(t.model.predict(home), home["property_type"], alpha=1 - confidence / 100)
band = t.classifier.predict(home)[0]
proba = dict(zip(t.classifier.classes_, t.classifier.predict_proba(home)[0]))

with st.container(horizontal=True):
    st.metric("1. Estimated value (regression)", money(mid[0]), border=True, height="stretch")
    st.metric(f"{confidence}% range (conformal)", f"{money(lo[0])} – {money(hi[0])}", border=True,
              height="stretch", help="Across unseen homes, the true price falls inside this range at least "
                                     f"{confidence}% of the time.")
    st.metric("2. Price band (classification)", band, border=True, height="stretch",
              help=" · ".join(f"{k} {v:.0%}" for k, v in proba.items()))

st.subheader("4. Why this value? (explainable AI)")
explainer = get_explainer()
exp = explainer.explain(home)
st.altair_chart(
    alt.Chart(exp).mark_bar().encode(
        x=alt.X("effect_pct:Q", title="Effect on price compared with the average home (%)"),
        y=alt.Y("feature:N", sort=list(exp["feature"]), title=None),
        color=alt.condition("datum.effect_pct > 0", alt.value("#2e7d32"), alt.value("#c62828")),
        tooltip=["feature", "value", alt.Tooltip("effect_pct:Q", format="+.1f")]),
    alt="SHAP contributions: features that raise or lower this valuation")
st.caption(f"SHAP starts from the average prediction ({money(math.exp(explainer.base))}) and shows how much each "
           "feature moves this home's value up (green) or down (red).")
st.dataframe(exp[["feature", "value", "effect_pct"]].rename(columns={"effect_pct": "effect (%)"}),
             hide_index=True, column_config={"effect (%)": st.column_config.NumberColumn(format="%+.1f")},
             alt="SHAP contribution of each feature")
