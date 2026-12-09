import altair as alt
import pandas as pd
import streamlit as st

from core import config
from ui import get_trained, global_importance

t = get_trained()
st.caption("Every model uses the same 60/20/20 split and is scored once on the same 600 unseen test homes.")

st.subheader("1. Regression: predicting price")
st.dataframe(t.reg_scores.style.format({"MAE (£)": "£{:,.0f}", "MAPE (%)": "{:.2f}", "R²": "{:.3f}",
                                        "train_s": "{:.1f}s"}),
             alt="Regression model comparison on the test set")
st.markdown("Gradient boosting is used in production: it is as accurate as the best model, captures "
            "non-linear effects, and SHAP can explain it exactly. The random forest does worst because "
            "averaging trees cannot extrapolate to the cheapest and most expensive homes.")

st.subheader("2. Classification: price band")
names = list(t.clf_scores)
pick = st.segmented_control("Classifier", names, default=names[0], required=True, key="clf_pick")
s = t.clf_scores[pick]
c1, c2 = st.columns([1, 2])
c1.metric("Accuracy", f"{s['accuracy']:.1%}", border=True)
c1.metric("Macro F1", f"{s['macro F1']:.3f}", border=True)
cm = pd.DataFrame(s["confusion"], index=config.PRICE_BANDS, columns=config.PRICE_BANDS)
cm_long = cm.reset_index(names="actual").melt("actual", var_name="predicted", value_name="homes")
heat = alt.Chart(cm_long).encode(x=alt.X("predicted:N", sort=config.PRICE_BANDS),
                                 y=alt.Y("actual:N", sort=config.PRICE_BANDS))
c2.altair_chart(heat.mark_rect().encode(color=alt.Color("homes:Q", legend=None))
                + heat.mark_text(fontSize=16).encode(text="homes:Q"),
                alt="Confusion matrix: errors are only between neighbouring bands")
st.caption("Errors fall between neighbouring bands only: no Budget home is called Premium.")

st.subheader("4. Explainable AI: what drives prices overall")
imp = global_importance().reset_index()
imp.columns = ["feature", "mean |SHAP|"]
st.altair_chart(alt.Chart(imp).mark_bar().encode(
    x=alt.X("mean |SHAP|:Q", title="Average impact on log price"), y=alt.Y("feature:N", sort="-x", title=None)),
    alt="Global SHAP importance: floor area and area matter most")
st.caption("Floor area, area and property type matter most, matching how the data was generated. "
           "This is evidence the model learned real structure rather than noise.")
