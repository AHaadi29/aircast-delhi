"""
Baselines: simple forecasts every real model must beat (guide Section 9, models 0-2).

    0. Persistence  : tomorrow = the last 24 hours before 6 AM today
    1. Climatology  : the usual PM2.5 for this station in this week of the year
    2. CAMS         : the physics model's value for the target day (optimistic, see CAMS run notes)

Without these numbers, "our model's error is 40 µg/m³" means nothing. With them, it
becomes "40, when guessing 'same as today' gets 60".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.aqi import aqi_category, pm25_to_aqi

MODELS = ["persistence", "climatology", "cams"]


def persistence(rows: pd.DataFrame) -> pd.Series:
    """Tomorrow (and D+2, D+3) = the last 24 hours. Falls back to yesterday's mean."""
    return rows["pm25_last24h"].fillna(rows["pm25_yesterday"])


def _week(dates: pd.Series) -> pd.Series:
    return dates.dt.isocalendar().week.clip(upper=52).astype(int)  # week 53 joins week 52


def fit_climatology(history: pd.DataFrame) -> dict:
    """Average target per (station, week of year), learned only from `history`.
    Each target day appears once per horizon, so we keep one row per station and day."""
    h = (history.drop_duplicates(["station", "target_date"])
         .assign(week=lambda d: _week(d["target_date"])))
    return {
        "station_week": h.groupby(["station", "week"])["target"].mean(),
        "week": h.groupby("week")["target"].mean(),          # if a station never saw that week
        "station": h.groupby("station")["target"].mean(),     # last resort
    }


def climatology(model: dict, rows: pd.DataFrame) -> pd.Series:
    week = _week(rows["target_date"])
    keys = pd.MultiIndex.from_arrays([rows["station"], week])
    pred = pd.Series(model["station_week"].reindex(keys).to_numpy(), index=rows.index)
    pred = pred.fillna(pd.Series(model["week"].reindex(week).to_numpy(), index=rows.index))
    return pred.fillna(rows["station"].map(model["station"]))


def cams(rows: pd.DataFrame) -> pd.Series:
    return rows["cams_pm25"]


# ---------------------------------------------------------------- scoring

def category_of(pm25: pd.Series) -> pd.Series:
    return pm25.map(lambda v: aqi_category(pm25_to_aqi(v)))


def score(actual: pd.Series, pred: pd.Series) -> dict:
    """MAE (average miss in µg/m³), RMSE (punishes big misses more), bias (+ = too high),
    and how often the AQI category (Good ... Severe) is right."""
    err = pred - actual
    return {
        "n": len(actual),
        "MAE": err.abs().mean(),
        "RMSE": float(np.sqrt((err ** 2).mean())),
        "bias": err.mean(),
        "category_acc": (category_of(actual) == category_of(pred)).mean(),
    }


def predict_all(features: pd.DataFrame, split: str) -> pd.DataFrame:
    """All three baselines for one split. Climatology only learns from days BEFORE the
    split starts (train for validation; train + validation for test): no peeking."""
    rows = features[features["split"] == split].copy()
    history = features[features["target_date"] < rows["target_date"].min()]
    clim = fit_climatology(history)
    rows["persistence"] = persistence(rows)
    rows["climatology"] = climatology(clim, rows)
    rows["cams"] = cams(rows)
    return rows


def score_split(rows: pd.DataFrame, group: str = "horizon", models: list[str] = MODELS) -> pd.DataFrame:
    """Score every model on the SAME rows (where all of them have a value), so the
    comparison is fair."""
    common = rows.dropna(subset=models + ["target"])
    out = []
    for key, g in common.groupby(group):
        for m in models:
            out.append({group: key, "model": m, **score(g["target"], g[m])})
    return pd.DataFrame(out)


def season_of(dates: pd.Series) -> pd.Series:
    m = dates.dt.month
    return pd.Series(np.select([m.isin([11, 12, 1, 2]), m.isin([3, 4, 5, 6]), m.isin([7, 8, 9])],
                               ["winter", "summer", "monsoon"], default="post-monsoon"), index=dates.index)
