"""CEMT Coringa dashboard (Streamlit + Folium + Plotly).

MOCK DATA ONLY: every number below is generated in-file with a fixed seed.
Replace mock_data() with real transect and mangrove loaders before any use.
Run: streamlit run dashboard/app.py
"""
import branca.colormap as cm
import folium
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_folium import st_folium

CENTER = (16.8, 82.3)  # Coringa Islands, approx.
YEARS = list(range(2018, 2026))


@st.cache_data
def mock_data():
    """MOCK: random transects (erosion m/yr) and mangrove area (ha)."""
    rng = np.random.default_rng(42)
    rows = []
    for t in range(40):
        lat0 = CENTER[0] + rng.uniform(-0.05, 0.05)
        lon0 = CENTER[1] + rng.uniform(-0.05, 0.05)
        ang = rng.uniform(0, np.pi)
        lat1 = lat0 + 0.004 * np.sin(ang)
        lon1 = lon0 + 0.004 * np.cos(ang)
        base = rng.normal(-0.5, 1.2)
        for y in YEARS:
            rows.append(dict(transect=t, year=y, lat0=lat0, lon0=lon0,
                             lat1=lat1, lon1=lon1,
                             rate_m_yr=round(base + rng.normal(0, 0.5), 2)))
    transects = pd.DataFrame(rows)
    area = 4000 + 60 * np.arange(len(YEARS)) + rng.normal(0, 80, len(YEARS))
    mangrove = pd.DataFrame({"year": YEARS, "area_ha": area.round(1)})
    return transects, mangrove


def main():
    st.set_page_config(page_title="CEMT Coringa (MOCK)", layout="wide")
    st.title("CEMT Coringa: erosion and mangroves")
    st.warning("MOCK DATA: generated in-file with random numbers. Not real measurements.")

    tr, mg = mock_data()
    year = st.sidebar.slider("Year", 2018, 2025, 2025)
    col_b, col_a = st.sidebar.columns(2)
    before = col_b.selectbox("Before", YEARS, index=0)
    after = col_a.selectbox("After", YEARS, index=len(YEARS) - 1)

    # Erosion map: transects coloured by rate (red = erosion, green = accretion).
    scale = cm.LinearColormap(["red", "yellow", "green"], vmin=-3, vmax=3,
                              caption="Erosion rate (m/yr, MOCK)")
    fmap = folium.Map(location=CENTER, zoom_start=12, tiles="Esri.WorldImagery")
    for r in tr[tr.year == year].itertuples():
        folium.PolyLine([(r.lat0, r.lon0), (r.lat1, r.lon1)],
                        color=scale(r.rate_m_yr), weight=4,
                        tooltip=f"T{r.transect}: {r.rate_m_yr:.2f} m/yr").add_to(fmap)
    scale.add_to(fmap)
    st_folium(fmap, height=500, width='stretch')

    # Mangrove area chart and before/after comparison.
    st.plotly_chart(px.bar(mg, x="year", y="area_ha",
                           title="Mangrove area per year (ha, MOCK)"),
                    width='stretch')
    a_before = mg.loc[mg.year == before, "area_ha"].item()
    a_after = mg.loc[mg.year == after, "area_ha"].item()
    m1, m2, m3 = st.columns(3)
    m1.metric(f"Area {before}", f"{a_before:.0f} ha")
    m2.metric(f"Area {after}", f"{a_after:.0f} ha")
    m3.metric("Change", f"{a_after - a_before:+.0f} ha")

    st.download_button("Export transects CSV (MOCK)",
                       tr.to_csv(index=False).encode(),
                       "cemt_coringa_mock.csv", "text/csv")


main()
