"""
Fetch what the daily forecast needs, fresh from the APIs (guide Section 7, steps 2-3).

Where this sits in the architecture: box 1 + 2 (INGESTION + CLEANING), live version.
Only recent data is fetched, so the daily job needs none of the big history files:
  - PM2.5, last ~10 days     OpenAQ API          -> lags, rolling mean, last 24 h, actuals
  - weather, next 3 days     Open-Meteo forecast -> target-day weather
  - fires, last ~5 days      NASA FIRMS (NRT)    -> fires yesterday / last 3 days
  - CAMS, next 3 days        Open-Meteo CAMS     -> cams_pm25 feature
Every source goes through the same cleaning as the training data.

If a source fails, its table comes back empty and a note says so: the model can still
forecast (LightGBM handles missing values), and the run is marked "degraded".
"""

from __future__ import annotations

from datetime import timedelta

import pandas as pd

from src.config import ACTIVE_CITIES, CALENDAR_DIR, SETTINGS, STATIONS
from src.features.build import ISSUE_HOUR, daily_weather
from src.ingest import cams as cams_ingest
from src.ingest import firms, openaq, weather
from src.process.cams import daily_means
from src.process.clean import clean_hourly, daily_average
from src.process.fires import daily_fire_counts

TZ = SETTINGS["timezone"]
P = SETTINGS["pipeline"]


def issue_moment(issue_date) -> pd.Timestamp:
    """6 AM IST on the issue date: nothing after this may enter the history features."""
    return pd.Timestamp(issue_date).tz_localize(TZ) + pd.Timedelta(hours=ISSUE_HOUR)


def clean_recent(readings: dict[str, pd.DataFrame], issue_date) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Raw readings per station -> (hourly, daily) exactly like the training tables.
    Hours from 6 AM on the issue date onward are dropped (no leakage if run late)."""
    cutoff = issue_moment(issue_date)
    hourly_parts, daily_parts = [], []
    for station, raw in readings.items():
        if raw.empty:
            continue
        hourly = clean_hourly(raw)
        if hourly.empty:
            continue
        hourly = hourly[hourly.index < cutoff]
        daily = daily_average(hourly)
        hourly_parts.append(hourly.reset_index().assign(station=station))
        daily_parts.append(daily.reset_index().assign(station=station))
    if not hourly_parts:
        return (pd.DataFrame(columns=["station", "datetime", "pm25", "filled"]),
                pd.DataFrame(columns=["station", "date", "pm25", "valid_hours"]))
    hourly = pd.concat(hourly_parts, ignore_index=True)[["station", "datetime", "pm25", "filled"]]
    daily = pd.concat(daily_parts, ignore_index=True)[["station", "date", "pm25", "valid_hours"]]
    # Partial days are not real daily means: today (midnight to 6 AM) and the first day
    # of the fetch window (it starts at 6 AM, and 18 hours would pass the 16-hour rule)
    first_full = pd.Timestamp(issue_date) - pd.Timedelta(days=P["pm25_history_days"] - 1)
    daily = daily[(daily["date"] < pd.Timestamp(issue_date)) & (daily["date"] >= first_full)]
    daily = daily.reset_index(drop=True)
    return hourly, daily


def fetch_pm25(issue_date, notes: list[str]) -> dict[str, pd.DataFrame]:
    end = issue_moment(issue_date)
    start = end - pd.Timedelta(days=P["pm25_history_days"])
    out = {}
    for s in STATIONS:
        try:
            out[s["key"]] = openaq.fetch_recent_readings(s["openaq_id"], start, end)
        except Exception as error:  # one station failing must not stop the others
            notes.append(f"PM2.5 {s['key']}: {type(error).__name__}")
            out[s["key"]] = pd.DataFrame(columns=["datetime", "parameter", "value"])
    return out


def fetch_weather(notes: list[str], cities=None) -> pd.DataFrame:
    """Daily weather forecast for each city (one row per city and day)."""
    parts = []
    for city in cities or ACTIVE_CITIES:
        try:
            hourly = weather.fetch_weather_forecast(city, days=max(SETTINGS["horizons"]) + 1)
            parts.append(daily_weather(hourly.assign(city=city)))
        except Exception as error:
            notes.append(f"weather forecast {city}: {type(error).__name__}")
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["city", "date"])


def fetch_fires(issue_date, notes: list[str]) -> pd.DataFrame:
    """Hotspots from both satellites' near-real-time feeds, counted per IST day."""
    first = (pd.Timestamp(issue_date) - pd.Timedelta(days=P["fire_days"] - 1)).date()
    parts = []
    for name, (_, nrt) in firms.SATELLITES.items():
        try:
            parts.append(firms.fetch_hotspots(nrt, first, P["fire_days"]).assign(satellite=name))
        except Exception as error:
            notes.append(f"fires {name}: {type(error).__name__}")
    if not parts:
        return pd.DataFrame(columns=["date", "fires"])
    counts = daily_fire_counts(pd.concat(parts, ignore_index=True)).reset_index()
    # only whole days before the issue date are used by the features anyway
    return counts[counts["date"] < pd.Timestamp(issue_date)]


def fetch_cams(notes: list[str], cities=None) -> pd.DataFrame:
    """CAMS forecast per station, for every city."""
    parts = []
    for city in cities or ACTIVE_CITIES:
        try:
            hourly = cams_ingest._all_stations(city, cams_ingest.fetch_forecast)
            parts.append(daily_means(hourly)[["station", "date", "cams_pm25"]])
        except Exception as error:
            notes.append(f"CAMS forecast {city}: {type(error).__name__}")
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["station", "date", "cams_pm25"])


def calendar() -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_csv(CALENDAR_DIR / "festivals.csv"), pd.read_csv(CALENDAR_DIR / "special_periods.csv")


def calendar_covers(festivals: pd.DataFrame, target_dates) -> bool:
    """festivals.csv lists dates year by year; warn when it runs out."""
    return pd.to_datetime(festivals["date"]).max() >= max(pd.Timestamp(d) for d in target_dates)


def fetch_all(issue_date) -> dict:
    """Everything for one morning. Returns the tables plus `notes` (problems found)."""
    notes: list[str] = []
    readings = fetch_pm25(issue_date, notes)
    hourly, daily = clean_recent(readings, issue_date)
    missing = sorted({s["key"] for s in STATIONS} - set(hourly["station"]))
    if missing:
        notes.append(f"no recent PM2.5 for: {', '.join(missing)}")
    festivals, periods = calendar()
    last_target = pd.Timestamp(issue_date) + timedelta(days=max(SETTINGS["horizons"]))
    if not calendar_covers(festivals, [last_target]):
        notes.append("festivals.csv ends before the target dates: add next year's festivals")
    return {
        "hourly": hourly, "daily": daily,
        "weather_daily": fetch_weather(notes),
        "fires": fetch_fires(issue_date, notes),
        "cams": fetch_cams(notes),
        "festivals": festivals, "periods": periods,
        "notes": notes,
    }
