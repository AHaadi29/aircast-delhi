"""
Turn one morning's data into forecasts (guide Section 7, steps 4-6).

Where this sits in the architecture: boxes 3-4-6 (FEATURES -> MODEL -> EXPLAIN), live.
The feature code is the SAME function used for training (build_features), so the live
rows are built exactly like the rows the model learned from.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ACTIVE_CITIES, CITY_OF, SETTINGS
from src.features.build import build_features
from src.models import explain
from src.models import quantile as qm
from src.models.baselines import persistence
from src.models.train import predict_lightgbm
from src.utils.aqi import aqi_category, pm25_to_aqi

P = SETTINGS["pipeline"]


def feature_rows(issue_date, data: dict) -> pd.DataFrame:
    """One row per station x horizon for forecasts issued at 6 AM on `issue_date`."""
    issue = pd.Timestamp(issue_date)
    daily = data["daily"]
    if daily.empty and data["hourly"].empty:      # no PM2.5 came in at all: nothing to forecast from
        return pd.DataFrame(columns=["station", "issue_date", "horizon"])
    stations = sorted(set(daily["station"]) | set(data["hourly"]["station"]))
    # An empty row for the issue date itself makes the date grid reach today, so
    # "yesterday" is always yesterday even if yesterday's mean is missing everywhere.
    pad = pd.DataFrame({"station": stations, "date": issue, "pm25": np.nan, "valid_hours": 0})
    daily = pd.concat([daily[daily["date"] < issue], pad], ignore_index=True)
    rows = build_features(data["hourly"], daily, data["weather_daily"], data["fires"],
                          data["cams"], data["festivals"], data["periods"])
    return rows[rows["issue_date"] == issue].reset_index(drop=True)


def calibration_margin(verified: pd.DataFrame | None, horizon: int, issue_date, fallback: float) -> tuple[float, str]:
    """Margin for the 80% range: from live misses of the last 90 days once there are enough
    (columns horizon, target_date, actual, lo_log, hi_log), else the retrain-time margin."""
    if verified is not None and not verified.empty:
        v = verified[verified["horizon"] == horizon].rename(columns={"actual": "target"})
        issue = pd.Timestamp(issue_date)
        window = v[(v["target_date"] < issue) & (v["target_date"] >= issue - pd.Timedelta(
            days=qm.Q["calibration_window_days"])) & v["lo_log"].notna()]
        if len(window) >= P["calibration_min_verified"]:
            return qm.calibration_margin(window["lo_log"].to_numpy(), window["hi_log"].to_numpy(),
                                         window["target"]), f"live ({len(window)} verified)"
    return fallback, "retrain-time"


def starting_margin(meta: dict, horizon: int, city: str) -> float:
    """Retrain-time margin for one city (older live_meta files have one number for all)."""
    m = meta["horizons"][f"d{horizon}"]["margin_log"]
    return float(m.get(city, 0.0)) if isinstance(m, dict) else float(m)


def make_forecasts(issue_date, data: dict, models: dict[int, dict], meta: dict,
                   verified: pd.DataFrame | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Forecast, 80% range, AQI, category and reasons for every station and horizon."""
    rows = feature_rows(issue_date, data)
    notes, out = [], []
    for h in SETTINGS["horizons"]:
        r = rows[rows["horizon"] == h]
        if r.empty:
            continue
        m = models[h]
        # the range margin is set per city, from that city's own recent misses
        city = r["station"].map(CITY_OF).fillna(ACTIVE_CITIES[0])
        margin = pd.Series(0.0, index=r.index)
        for c in city.unique():
            v = None if verified is None or verified.empty else verified[
                verified["station"].map(CITY_OF).fillna(ACTIVE_CITIES[0]) == c]
            margin[city == c], source = calibration_margin(v, h, issue_date, starting_margin(meta, h, c))
            notes.append(f"D+{h} {c} range margin {margin[city == c].iloc[0]:+.3f} ({source})")
        lo, hi = qm.raw_interval(m["low"], m["high"], r)
        rng = qm.interval(lo, hi, margin.to_numpy(), r.index)
        pm25 = predict_lightgbm(m["lightgbm"], r)
        why = explain.explain(m["lightgbm"], r)
        out.append(pd.DataFrame({
            "issue_date": r["issue_date"], "station": r["station"], "horizon": h,
            "target_date": r["target_date"], "pm25": pm25.round(1),
            # the range always contains the forecast itself
            "low": np.minimum(rng["low"], pm25).round(1), "high": np.maximum(rng["high"], pm25).round(1),
            "lo_log": lo, "hi_log": hi, "margin_log": margin,
            "aqi": pm25.map(pm25_to_aqi).round().astype(int),
            "category": pm25.map(lambda v: aqi_category(pm25_to_aqi(v))),
            "persistence": persistence(r).round(1),
            "reasons": why["reasons"],
            "model_version": meta["model_version"],
        }))
    if not out:
        return pd.DataFrame(), notes
    return pd.concat(out, ignore_index=True), notes
