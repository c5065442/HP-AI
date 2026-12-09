"""Property Price Predictor - Streamlit entry point.

Run:  streamlit run app.py
"""

import streamlit as st

st.set_page_config(page_title="Property Price Predictor", page_icon=":material/home_work:", layout="wide")

page = st.navigation(
    [
        st.Page("app_pages/overview.py", title="Overview", icon=":material/dashboard:", default=True,
                help="The data set, a map of sales and the four AI techniques used."),
        st.Page("app_pages/valuation.py", title="Valuation", icon=":material/calculate:",
                help="Value one property: price, range, price band and a SHAP explanation."),
        st.Page("app_pages/model_lab.py", title="Model lab", icon=":material/science:",
                help="Compare regression and classification models on unseen test homes."),
        st.Page("app_pages/segments.py", title="Market segments", icon=":material/bubble_chart:",
                help="K-means clustering of homes into market segments."),
        st.Page("app_pages/responsible.py", title="Responsible AI", icon=":material/balance:",
                help="Fairness audit, range coverage, model card and energy use."),
    ],
    position="top",
)

st.title(page.title, icon=page.icon)
page.run()

st.caption("Demonstration tool built on synthetic data. Not a formal valuation (RICS Red Book) "
           "and not financial advice.")
