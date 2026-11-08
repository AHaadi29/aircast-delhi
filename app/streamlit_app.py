"""
AirCast Delhi dashboard (guide Section 13.1).

    .venv\Scripts\streamlit run app/streamlit_app.py

Where this sits in the architecture: box 7, DASHBOARD. It only reads files that are in
the repository: forecasts/forecasts.db (updated every morning by the daily job), the
test-year backtest in app/data/, and the charts in docs/figures/. The pages are in
app/views.py: Forecast, Accuracy, Insights, About.
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import views  # noqa: E402

st.set_page_config(page_title="AirCast Delhi", page_icon="🌫️", layout="wide")

nav = st.navigation([
    st.Page(views.page_forecast, title="Forecast", icon="🌫️", default=True),
    st.Page(views.page_accuracy, title="Accuracy", icon="🎯", url_path="accuracy"),
    st.Page(views.page_insights, title="Insights", icon="🔎", url_path="insights"),
    st.Page(views.page_about, title="About", icon="ℹ️", url_path="about"),
])
nav.run()
