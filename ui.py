"""Cached loaders and the shared property form for the Streamlit pages."""

import pandas as pd
import streamlit as st

from core import config, data, ml
from core.explain import Explainer


@st.cache_data
def get_data() -> pd.DataFrame:
    return data.load()


@st.cache_resource(show_spinner="Training models (first run only, about 15 seconds)...")
def get_trained() -> ml.Trained:
    """Load the saved models, or train and save them if none exist."""
    if config.MODEL_PATH.exists():
        return ml.load_trained()
    t = ml.train(get_data(), log=lambda *_: None)
    ml.save(t)
    return t


@st.cache_resource
def get_explainer() -> Explainer:
    df, t = get_data(), get_trained()
    return Explainer(t.model, df[config.FEATURES].iloc[t.split["train"]])


@st.cache_data(show_spinner="Clustering...")
def get_segments(k: int) -> dict:
    return ml.segment(get_data(), k)


@st.cache_data
def global_importance() -> pd.Series:
    df, t = get_data(), get_trained()
    return get_explainer().importance(df[config.FEATURES].iloc[t.split["test"]].head(300))


def home_form(key: str) -> pd.DataFrame:
    """Inputs describing one property, batched in a form."""
    with st.form(key, border=True):
        c1, c2, c3 = st.columns(3)
        area = c1.selectbox("Area", list(config.AREAS), index=2)
        ptype = c2.selectbox("Property type", config.PROPERTY_TYPES, index=1)
        epc = c3.selectbox("EPC rating", config.EPC_RATINGS, index=3)
        beds = c1.number_input("Bedrooms", 1, 8, 3)
        baths = c2.number_input("Bathrooms", 1, 5, 1)
        sqm = c3.number_input("Floor area (m²)", 25.0, 400.0, 95.0, step=5.0)
        age = c1.number_input("Age (years)", 0, 200, 40)
        centre = c2.number_input("Distance to centre (km)", 0.1, 15.0, 3.0, step=0.5)
        station = c3.number_input("Distance to station (km)", 0.1, 10.0, 1.0, step=0.5)
        schools = c1.slider("Local school rating", 1, 5, 3)
        crime = c2.slider("Crime index (0-100)", 0, 100, 40)
        with c3:
            garden = st.checkbox("Garden", True)
            parking = st.checkbox("Off-road parking", True)
        st.form_submit_button("Value this property", type="primary", icon=":material/calculate:")
    return data.one_home(area=area, property_type=ptype, bedrooms=int(beds), bathrooms=int(baths),
                         floor_area_sqm=float(sqm), age_years=int(age), epc_rating=epc,
                         distance_to_centre_km=float(centre), distance_to_station_km=float(station),
                         school_rating=int(schools), crime_index=float(crime), has_garden=int(garden),
                         has_parking=int(parking))


def money(x: float) -> str:
    return f"£{x:,.0f}"
