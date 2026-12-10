import altair as alt
import pandas as pd
import streamlit as st

from ui import get_data, get_segments

df = get_data()
st.caption("3. Clustering: K-means groups homes by size, age, location and amenities (price is not used). "
           "Marketing teams can target each segment differently.")

k = st.slider("Number of segments (k)", 2, 8, 4, key="k")
seg = get_segments(k)

c1, c2 = st.columns([1, 2])
with c1, st.container(border=True):
    st.markdown("**Silhouette score by k**")
    sil = pd.DataFrame({"k": list(seg["silhouette"]), "silhouette": list(seg["silhouette"].values())})
    st.altair_chart(alt.Chart(sil).mark_line(point=True).encode(
        x="k:O", y=alt.Y("silhouette:Q", scale=alt.Scale(zero=False))),
        alt="Silhouette score falls slowly as k grows, peaking at k=2")
    st.caption("All scores are low because housing is a continuum, not distinct clumps. k=2 scores best but "
               "only separates flats from houses; k=4 gives segments that are easier to act on.")
with c2, st.container(border=True):
    st.markdown("**Segments projected onto two principal components**")
    plot = seg["pca"].assign(segment=seg["labels"], price=df["price"].to_numpy())
    st.altair_chart(alt.Chart(plot).mark_circle(size=18, opacity=0.6).encode(
        x="PC1:Q", y="PC2:Q", color=alt.Color("segment:N", title=None, legend=alt.Legend(orient="bottom")),
        tooltip=["segment", alt.Tooltip("price:Q", format=",.0f")]),
        alt="PCA scatter of homes coloured by K-means segment")

st.subheader("Segment profiles")
st.dataframe(seg["profiles"].style.format({"avg_price": "£{:,.0f}", "floor_area": "{:.0f} m²", "bedrooms": "{:.1f}",
                                           "age": "{:.0f} yrs", "km_to_centre": "{:.1f}", "flats": "{:.0f}%",
                                           "garden": "{:.0%}"}),
             alt="Average characteristics of each segment")
