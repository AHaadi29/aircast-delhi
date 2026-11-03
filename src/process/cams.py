"""
Turn hourly CAMS values into daily means per station (IST days).

Where this sits in the architecture: box 2, PROCESSING. Our target is daily PM2.5,
so CAMS has to be daily too before it can be a baseline or a feature.

    history   -> data/processed/cams_daily.parquet            (date, station, cams_pm25, ...)
    snapshots -> data/processed/cams_issued_daily.parquet     (+ issued_date, lead_days)
"""

from __future__ import annotations

import pandas as pd

from src.config import PROCESSED_DIR, RAW_DIR, SETTINGS

MIN_HOURS = SETTINGS["cams"]["min_hours_per_day"]
RENAME = {"pm2_5": "cams_pm25", "pm10": "cams_pm10"}


def daily_means(hourly: pd.DataFrame, keys: list[str] | None = None,
                min_hours: int = MIN_HOURS) -> pd.DataFrame:
    """Average each IST day per station (and any extra `keys`, e.g. issued_date).
    A day with fewer than `min_hours` PM2.5 values gets NaN instead of a misleading mean."""
    keys = (keys or []) + ["station"]
    df = hourly.assign(date=hourly["time_ist"].dt.normalize())
    value_cols = [c for c in RENAME if c in df.columns]

    grouped = df.groupby(keys + ["date"])
    daily = grouped[value_cols].mean()
    daily["hours"] = grouped["pm2_5"].count()
    daily.loc[daily["hours"] < min_hours, value_cols] = float("nan")
    return daily.rename(columns=RENAME).reset_index()


def add_lead_days(daily: pd.DataFrame) -> pd.DataFrame:
    """How many days ahead each forecast was made: 0 = same day, 1 = D+1, ..."""
    out = daily.copy()
    out["lead_days"] = (out["date"] - out["issued_date"]).dt.days
    return out


def build_daily_cams(city: str = "delhi") -> pd.DataFrame:
    """Read every raw CAMS history file for a city and save the daily table."""
    files = sorted((RAW_DIR / "cams" / city).glob("history_*.parquet"))
    if not files:
        raise FileNotFoundError("No CAMS history yet. Run scripts/download_cams.py first.")
    hourly = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    daily = daily_means(hourly)
    daily.insert(0, "city", city)
    daily.to_parquet(PROCESSED_DIR / "cams_daily.parquet", index=False)
    return daily


def build_issued_daily(city: str = "delhi") -> pd.DataFrame | None:
    """Same for the saved live forecasts, keeping when each one was issued."""
    files = sorted((RAW_DIR / "cams" / city / "issued").glob("*.parquet"))
    if not files:
        return None
    hourly = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    daily = add_lead_days(daily_means(hourly, keys=["issued_date"]))
    daily.insert(0, "city", city)
    daily.to_parquet(PROCESSED_DIR / "cams_issued_daily.parquet", index=False)
    return daily
