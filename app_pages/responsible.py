import streamlit as st

from core.fairness import THRESHOLD
from ui import get_trained

t = get_trained()
gb = t.reg_scores.loc["Gradient boosting"]

st.subheader("Fairness audit")
st.caption("Valuation errors per group on the test set. The model never sees the deprivation flag, but area, "
           "crime and school ratings act as proxies for it, so we check outcomes directly.")
group = st.segmented_control("Group by", list(t.audit), default="Deprivation", required=True, key="audit_by")
a = t.audit[group]
c1, c2 = st.columns([1, 3])
c1.metric("Disparity ratio", f"{a['disparity']:.2f}", border=True,
          help=f"Worst-group MAPE / best-group MAPE. Ratios above {THRESHOLD} are flagged for review.")
if a["flagged"]:
    c1.error("Flagged for review", icon=":material/flag:")
else:
    c1.success("Within threshold", icon=":material/check:")
c2.dataframe(a["table"].style.format({"MAPE": "{:.2f}%", "bias": "{:+.2f}%", "within_10": "{:.0f}%"}),
             alt="Error metrics by group")
st.caption("Bias below zero means the group is under-valued on average. MAPE is the average size of the error.")

st.subheader("Do the price ranges keep their promise?")
c1, c2 = st.columns(2)
for col, kind, title in ((c1, "standard", "One range width for all homes"),
                         (c2, "mondrian", "Mondrian: a width per property type")):
    with col, st.container(border=True):
        st.markdown(f"**{title}**")
        st.dataframe(t.coverage[kind].style.format({"coverage": "{:.1%}", "half_width_pct": "±{:.1f}%",
                                                    "n": "{:.0f}"}),
                     alt=f"90% range coverage, {kind}")
st.caption("Target coverage is 90%. Mondrian conformal prediction calibrates each property type separately so "
           "harder-to-value homes get wider ranges. With only ~100-190 test homes per group, coverage figures vary "
           "by several points from run to run.")

st.subheader("Model card")
st.markdown(f"""
| | |
|---|---|
| **Intended use** | Indicative valuations and market analysis for estate agents and investors. |
| **Not for** | Mortgage decisions or formal valuations without a qualified surveyor (RICS) in the loop. |
| **Techniques** | Regression (gradient boosting on log price), classification (price band), K-means clustering, SHAP. |
| **Data** | 3,000 synthetic sales across 8 fictional areas, 13 features. No personal data. |
| **Test performance** | MAPE {gb['MAPE (%)']:.2f}%, R² {gb['R²']:.3f} |
| **Known limits** | Synthetic data; no time trend; ignores condition and interior quality; extrapolates poorly for unusual homes. |
| **Human oversight** | Every valuation shows a range and SHAP reasons, so users can challenge it. |
""")

st.subheader("Environmental cost")
kwh = 45 * t.seconds / 3_600_000
st.markdown(f"Training every model took **{t.seconds:.0f} s** on a laptop CPU: about **{kwh * 1000:.2f} Wh**, "
            f"or **{kwh * 0.15 * 1000:.2f} g CO₂e** (assuming 45 W and 0.15 kg CO₂e/kWh). Small tabular models "
            "trained on a CPU use a tiny fraction of the energy of large neural networks or LLM calls.")
