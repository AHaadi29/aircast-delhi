"""
What the dashboard shows, as plain functions (so they can be tested without Streamlit).

Where this sits in the architecture: box 7, DASHBOARD. It only READS: forecasts.db
(written by the daily job) and the committed test-year backtest.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import ACTIVE_CITIES, CITIES, CITY_OF, ROOT, STATIONS
from src.models.baselines import category_of
from src.pipeline import store
from src.utils.aqi import AQI_CATEGORIES, aqi_colour, pm25_to_aqi

BACKTEST_PATH = ROOT / "app" / "data" / "backtest_test_year.csv"
STATION_NAMES = {s["key"]: s["name"] for s in STATIONS}
CATEGORY_ORDER = [name for _, name, _ in AQI_CATEGORIES]


def station_table() -> pd.DataFrame:
    return pd.DataFrame([{"station": s["key"], "name": s["name"], "lat": s["lat"], "lon": s["lon"]}
                         for s in STATIONS])


def latest_run(conn) -> dict | None:
    runs = store.read(conn, "SELECT * FROM runs ORDER BY issue_date DESC LIMIT 1")
    if runs.empty:
        return None
    run = runs.iloc[0].to_dict()
    run["notes"] = json.loads(run["notes"] or "[]")
    return run


def forecasts_for(conn, issue_date: str) -> pd.DataFrame:
    """Every forecast of one run, with station names, colours and parsed reasons."""
    f = store.read(conn, "SELECT * FROM forecasts WHERE issue_date = ? ORDER BY station, horizon", (issue_date,))
    if f.empty:
        return f
    f["reasons"] = f["reasons"].map(lambda r: json.loads(r or "[]"))
    f["name"] = f["station"].map(STATION_NAMES).fillna(f["station"])
    f["city"] = f["station"].map(CITY_OF).fillna(ACTIVE_CITIES[0])
    f["colour"] = f["aqi"].map(aqi_colour)
    f["target_date"] = pd.to_datetime(f["target_date"])
    return f.merge(station_table()[["station", "lat", "lon"]], on="station", how="left")


def live_verification(conn) -> pd.DataFrame:
    v = store.verification(conn)
    v["city"] = v["station"].map(CITY_OF).fillna(ACTIVE_CITIES[0])
    return v


def city_names(cities) -> dict[str, str]:
    """City key -> display name, in the order of active_cities."""
    return {c: CITIES[c]["name"] for c in ACTIVE_CITIES if c in set(cities)}


def city_centre(city: str) -> tuple[float, float]:
    return CITIES[city]["lat"], CITIES[city]["lon"]


def accuracy_summary(v: pd.DataFrame, forecast_col: str = "forecast", actual_col: str = "actual",
                     persistence_col: str = "persistence") -> pd.DataFrame:
    """Per horizon: how many forecasts were scored, average miss (MAE) for the model and
    for the simple "same as the last 24 hours" forecast, and AQI category hit rate."""
    if v.empty:
        return pd.DataFrame(columns=["horizon", "n", "mae", "persistence_mae", "category_right"])
    rows = []
    for h, g in v.groupby("horizon"):
        g = g.dropna(subset=[forecast_col, actual_col])
        rows.append({
            "horizon": int(h), "n": len(g),
            "mae": (g[forecast_col] - g[actual_col]).abs().mean(),
            "persistence_mae": (g[persistence_col] - g[actual_col]).abs().mean(),
            "category_right": (category_of(g[forecast_col]) == category_of(g[actual_col])).mean(),
        })
    return pd.DataFrame(rows)


def rolling_mae(v: pd.DataFrame, horizon: int, window: int = 7, forecast_col: str = "forecast",
                actual_col: str = "actual", persistence_col: str = "persistence") -> pd.DataFrame:
    """Daily MAE over all stations, smoothed over `window` days, for the model and persistence."""
    g = v[v["horizon"] == horizon].dropna(subset=[forecast_col, actual_col])
    if g.empty:
        return pd.DataFrame(columns=["target_date", "model", "persistence"])
    daily = g.groupby("target_date").apply(lambda d: pd.Series({
        "model": (d[forecast_col] - d[actual_col]).abs().mean(),
        "persistence": (d[persistence_col] - d[actual_col]).abs().mean(),
    }))
    return daily.rolling(window, min_periods=max(1, window // 2)).mean().reset_index()


def load_backtest(path=BACKTEST_PATH) -> pd.DataFrame:
    b = pd.read_csv(path, parse_dates=["issue_date", "target_date"])
    b["name"] = b["station"].map(STATION_NAMES).fillna(b["station"])
    return b


def aqi_of(pm25: float) -> int | None:
    return None if pm25 is None or np.isnan(pm25) else pm25_to_aqi(float(pm25))
