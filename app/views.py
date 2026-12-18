"""
The four dashboard pages: Forecast, Accuracy, Insights, About (guide Section 13.1).
app/streamlit_app.py puts them in the menu; each page is a plain function, so the tests
can run them one by one.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.dashboard import queries as q  # noqa: E402
from src.pipeline import store  # noqa: E402
from src.utils.aqi import AQI_CATEGORIES, aqi_category, aqi_colour  # noqa: E402

FIG = ROOT / "docs" / "figures"
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#8a8984"     # colour-blind-checked pair + context grey
HORIZON_LABEL = {1: "Tomorrow (D+1)", 2: "Day after (D+2)", 3: "Day 3 (D+3)"}

# ---------------------------------------------------------------- data

def _db_version() -> float:
    return store.DB_PATH.stat().st_mtime if store.DB_PATH.exists() else 0.0


@st.cache_data(ttl=600)
def load_live(version: float):
    """Latest run, its forecasts, and every verified forecast. `version` busts the cache
    when the daily job writes a new database."""
    if not store.DB_PATH.exists():
        return None, pd.DataFrame(), pd.DataFrame()
    conn = sqlite3.connect(f"file:{store.DB_PATH.as_posix()}?mode=ro", uri=True)
    try:
        run = q.latest_run(conn)
        f = q.forecasts_for(conn, run["issue_date"]) if run is not None else pd.DataFrame()
        v = q.live_verification(conn)
    finally:
        conn.close()
    return run, f, v


@st.cache_data
def load_backtest() -> pd.DataFrame:
    return q.load_backtest()


def badge(aqi: int | None) -> str:
    """Category with its official CPCB colour as a swatch (the text stays in normal ink)."""
    if aqi is None:
        return "no data"
    colour = aqi_colour(aqi)
    return (f"<span style='display:inline-block;width:0.8em;height:0.8em;border-radius:2px;"
            f"background:{colour};margin-right:0.35em;vertical-align:-0.05em'></span>{aqi_category(aqi)}")


def style_fig(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridwidth=1, zeroline=False)
    return fig


# ---------------------------------------------------------------- pages

def pick_city(cities, key: str) -> str:
    """Delhi / Mumbai switch (hidden while only one city has forecasts)."""
    names = q.city_names(cities)
    if len(names) <= 1:
        return next(iter(names), "delhi")
    return st.segmented_control("City", list(names), format_func=names.get, default=list(names)[0], key=key) \
        or list(names)[0]


def page_forecast() -> None:
    run, f, _ = load_live(_db_version())
    if run is None or f.empty:
        st.title("Air-quality forecast")
        st.info("No forecasts yet. They appear after the first daily run.")
        return
    city = pick_city(f["city"].unique(), key="city")
    f = f[f["city"] == city]
    st.title(f"{q.CITIES[city]['name']} air-quality forecast")
    st.caption(f"Issued {pd.Timestamp(run['issue_date']):%A %d %B %Y}, 6 AM IST · model {run['model_version']}"
               + (" · ⚠️ " + "; ".join(run["notes"]) if run["notes"] else ""))

    horizon = st.segmented_control("Day", [1, 2, 3], format_func=lambda h: HORIZON_LABEL[h],
                                   default=1, key="horizon") or 1
    day = f[f["horizon"] == horizon]
    target = day["target_date"].iloc[0]

    # 1. one station, three days
    names = day.sort_values("aqi", ascending=False)["name"].tolist()
    name = st.selectbox("Station", names, index=0)
    mine = f[f["name"] == name].sort_values("horizon")
    for col, r in zip(st.columns(3), mine.itertuples()):
        with col.container(border=True):
            st.caption(f"{HORIZON_LABEL[r.horizon]} · {r.target_date:%a %d %b}")
            st.markdown(f"### AQI {r.aqi}")
            st.markdown(badge(r.aqi), unsafe_allow_html=True)
            st.caption(f"PM2.5 {r.pm25:.0f} µg/m³ · likely {r.low:.0f}-{r.high:.0f}")

    # 2. the map, and why
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader(f"{target:%A %d %B}, all stations")
        fig = go.Figure(go.Scattermap(
            lat=day["lat"], lon=day["lon"], mode="markers+text",
            marker=dict(size=28, color=day["colour"], opacity=0.9),
            text=day["aqi"].astype(str), textfont=dict(color="#0b0b0b", size=12),
            customdata=day[["name", "pm25", "low", "high", "category"]],
            hovertemplate="<b>%{customdata[0]}</b><br>AQI %{text} · %{customdata[4]}<br>"
                          "PM2.5 %{customdata[1]:.0f} µg/m³ (likely %{customdata[2]:.0f}-%{customdata[3]:.0f})"
                          "<extra></extra>"))
        fig.update_layout(map=dict(style="carto-positron", center=dict(zip(("lat", "lon"), q.city_centre(city))),
                                    zoom=9.6 if city == "delhi" else 9.9),
                          height=430, margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig, width="stretch")
        st.caption("Circle colour = AQI category (CPCB scale); the number is the forecast AQI.")
    with right:
        sel = mine[mine["horizon"] == horizon].iloc[0]
        st.subheader(f"Why {name}, {sel['target_date']:%A}")
        for line in sel["reasons"]:
            st.markdown(f"- {line}")
        st.caption("Each line is how much one group of clues moved the forecast from the model's "
                   "average day (SHAP). \"Likely\" is an 80% range.")

    st.subheader("All stations")
    table = (f.assign(day=f["horizon"].map(HORIZON_LABEL))
             .pivot_table(index="name", columns="day", values="aqi", aggfunc="first")
             [[HORIZON_LABEL[h] for h in (1, 2, 3)]].sort_values(HORIZON_LABEL[1], ascending=False)
             .rename_axis("Station (AQI)"))
    st.dataframe(table, width="stretch")


def page_accuracy() -> None:
    _, _, v = load_live(_db_version())
    st.title("How accurate is it?")
    st.write("Every forecast is saved before the day happens; once the day is over, the real average is "
             "added and the miss is measured. The simple forecast to beat is "
             "\"same as the last 24 hours\" (persistence).")

    st.header("Live forecasts")
    if not v.empty:
        city = pick_city(v["city"].unique(), key="acc_city")
        v = v[v["city"] == city]
    if v.empty:
        st.info("No live forecast has been checked yet: the first ones are scored the morning after their "
                "target day. Until then, see the test-year results below.")
    else:
        s = q.accuracy_summary(v)
        cols = st.columns(len(s))
        for col, r in zip(cols, s.itertuples()):
            col.metric(f"D+{r.horizon} average miss", f"{r.mae:.0f} µg/m³",
                       f"{r.mae - r.persistence_mae:+.0f} vs simple forecast", delta_color="inverse",
                       help=f"{r.n} forecasts checked; AQI category right {100 * r.category_right:.0f}%")
        inside = v["inside_range"].mean()
        st.caption(f"{len(v)} forecasts checked so far · the real value was inside the 80% range "
                   f"{100 * inside:.0f}% of the time.")
        _station_chart(v, key="live", band=True)

    st.header("Test year (Oct 2025 - Oct 2026), Delhi")
    st.write("Before going live, the model was trained on data up to Sep 2025 and scored once on the "
             "following year, which it had never seen.")
    b = load_backtest()
    s = q.accuracy_summary(b)
    show = s.assign(**{
        "Day": s["horizon"].map(lambda h: f"D+{h}"),
        "Forecasts": s["n"],
        "Model average miss (µg/m³)": s["mae"].round(1),
        "Simple forecast miss (µg/m³)": s["persistence_mae"].round(1),
        "AQI category right": (100 * s["category_right"]).round(0).astype(int).astype(str) + "%",
    }).drop(columns=s.columns)
    st.dataframe(show, hide_index=True, width="stretch")

    h = st.segmented_control("Day ahead", [1, 2, 3], format_func=lambda x: f"D+{x}", default=1, key="bt_h") or 1
    roll = q.rolling_mae(b, h, window=14)
    fig = go.Figure([
        go.Scatter(x=roll["target_date"], y=roll["model"], name="AirCast model", line=dict(color=BLUE, width=2)),
        go.Scatter(x=roll["target_date"], y=roll["persistence"], name="Simple forecast",
                   line=dict(color=ORANGE, width=2)),
    ])
    fig.update_yaxes(title_text="average miss, µg/m³ (14-day mean)", rangemode="tozero")
    st.plotly_chart(style_fig(fig, 320), width="stretch")
    _station_chart(b, key="bt", horizon=h)


def _station_chart(v: pd.DataFrame, key: str, horizon: int = 1, band: bool = False) -> None:
    names = sorted(v["station"].map(q.STATION_NAMES).fillna(v["station"]).unique())
    name = st.selectbox("Station", names, key=f"{key}_station")
    g = v[(v["station"].map(q.STATION_NAMES).fillna(v["station"]) == name) & (v["horizon"] == horizon)]
    g = g.sort_values("target_date").set_index("target_date")
    if not g.empty:   # missing days stay as gaps instead of being bridged by a straight line
        g = g.reindex(pd.date_range(g.index.min(), g.index.max(), name="target_date"))
    g = g.reset_index()
    traces = []
    if band and {"low", "high"} <= set(g.columns):
        traces += [go.Scatter(x=g["target_date"], y=g["high"], line=dict(width=0), showlegend=False,
                              hoverinfo="skip"),
                   go.Scatter(x=g["target_date"], y=g["low"], fill="tonexty", line=dict(width=0),
                              fillcolor="rgba(42,120,214,0.15)", name="80% range", hoverinfo="skip")]
    traces += [go.Scatter(x=g["target_date"], y=g["actual"], name="Real", line=dict(color=GREY, width=2)),
               go.Scatter(x=g["target_date"], y=g["forecast"], name=f"Forecast D+{horizon}",
                          line=dict(color=BLUE, width=2))]
    fig = go.Figure(traces)
    fig.update_yaxes(title_text="daily PM2.5, µg/m³", rangemode="tozero")
    st.plotly_chart(style_fig(fig), width="stretch")


def page_insights() -> None:
    st.title("What makes Delhi's air bad")
    pairs = [
        ("shap_importance.png", "What moves the forecast. Time of year carries the seasonal story (winter "
         "inversions, crop-fire season, monsoon rain); then the last 24 hours and temperature."),
        ("pm25_by_month_delhi.png", "PM2.5 by month: winter is several times worse than the monsoon."),
        ("fires_vs_pm25_2024.png", "Crop fires in Punjab and Haryana vs Delhi's PM2.5, 2024."),
        ("pm25_by_fires_and_wind.png", "Fires matter most when the wind blows from the north-west."),
        ("pm25_by_wind_speed_delhi.png", "Calm days trap pollution; wind clears it."),
        ("pm25_around_diwali_delhi.png", "The night after Diwali: the hardest day to forecast."),
        ("pm25_by_station_delhi.png", "Stations differ: busy junctions run higher than green areas."),
    ]
    for i in range(0, len(pairs), 2):
        cols = st.columns(2, gap="large")
        for col, (file, caption) in zip(cols, pairs[i:i + 2]):
            if (FIG / file).exists():
                col.image(str(FIG / file), width="stretch")
                col.caption(caption)
    st.subheader("Where the model fails")
    st.write("The 20 worst next-day misses of the test year were almost all forecasts that came in too "
             "low on a few city-wide days: the day after Diwali 2025 (forecast 90-150, real 250-450) and "
             "the 13-14 December 2025 smog (calm wind, 400-500 forecast as 250-330). Only 1.9% of "
             "next-day forecasts missed by more than 100 µg/m³.")


def page_about() -> None:
    st.title("About AirCast")
    st.markdown("""
AirCast forecasts the **daily average PM2.5** at 8 Delhi and 8 Mumbai monitoring stations for the next three days,
converts it to India's **AQI** (CPCB scale), explains each forecast, and checks itself publicly.

**How it works.** Every morning at 6 AM IST a job collects the last days of PM2.5, the weather forecast,
crop-fire counts and the CAMS physics forecast; builds about 30 clues per station; and runs one LightGBM
model per day ahead, shared by both cities (crop-fire clues are used for Delhi only: the smoke doesn't
reach Mumbai). Two more models give an 80% range, calibrated per city. SHAP explains each forecast.

**How good is it.** On a year it had never seen (Oct 2025 - Oct 2026) the average miss was
20 / 21 / 21 µg/m³ for D+1 / D+2 / D+3 in Delhi, against 30 / 31 / 31 for the best simple forecast.
Mumbai's air is much cleaner (about 34 µg/m³ on average): the shared model missed by 10.5 / 11.3 / 11.7
against 11.3 / 12.9 / 14.0 for "same as the last 24 hours".

**Limits.** Training used the real weather; live forecasts use weather *forecasts*, so live accuracy is a
little lower (the Accuracy page shows it). Extreme days (Diwali night, severe smog) are under-forecast.
Mumbai has no PM2.5 history from Nov 2022 to Jan 2025 (the public archives
have none), so it learned from fewer days than Delhi. This is a student project, not an official warning service: follow CPCB/SAFAR advisories.

**Data and credits**
- PM2.5: CPCB / DPCC monitoring stations, via [OpenAQ](https://openaq.org) and
  [OpenCity](https://opencity.in) (CPCB station files)
- Weather and CAMS air-quality forecasts: [Open-Meteo](https://open-meteo.com) (CC BY 4.0), CAMS by
  the Copernicus Atmosphere Monitoring Service
- Fire hotspots: [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov) (VIIRS, Suomi-NPP and NOAA-20)

**AQI scale (CPCB, PM2.5 24-hour average)**
""")
    st.markdown("<br>".join(f"{badge(upper)} up to AQI {upper}" for upper, _, _ in AQI_CATEGORIES),
                unsafe_allow_html=True)
