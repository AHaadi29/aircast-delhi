"""
Keep the training history up to date, so the weekly retrain learns from the newest days.

Where this sits in the architecture: box 1 + 2 (INGESTION + CLEANING), weekly version.
The history lives in five small tables (about 2.5 MB together):
  pm25_hourly, pm25_daily   cleaned PM2.5 per station (the answers + history features)
  weather_daily             actual daily weather per city (target-day features)
  fires_daily               crop-fire hotspots per IST day (history features)
  cams_daily                CAMS PM2.5 per station and day (target-day feature)
They are git-ignored. On GitHub they live as a download on the repo's Releases page
(tag in settings: weekly_retrain.release_tag); the weekly job fetches them, tops
them up with the days since, and uploads them again.

Topping up = fetch from a few days before each table's last day up to yesterday, clean it
exactly like the training data, and replace the overlap (the last days of a table can be
incomplete, e.g. a sensor's last day with 1 hour).
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from src.config import ACTIVE_CITIES, PROCESSED_DIR, RAW_DIR, SETTINGS, STATIONS
from src.features.build import daily_weather
from src.ingest import cams as cams_ingest
from src.ingest import firms, openaq, weather
from src.process.cams import daily_means
from src.process.clean import clean_hourly, daily_average
from src.process.fires import daily_fire_counts

TZ = SETTINGS["timezone"]
W = SETTINGS["weekly_retrain"]
TABLES = ["pm25_hourly", "pm25_daily", "weather_daily", "fires_daily", "cams_daily"]


# ---------------------------------------------------------------- files

def weather_from_raw(cities=None) -> pd.DataFrame:
    """Daily weather per city from the raw hourly files (on the laptop)."""
    parts = []
    for city in cities or ACTIVE_CITIES:
        files = sorted((RAW_DIR / "weather" / city).glob("weather_*.parquet"))
        parts += [pd.read_parquet(f).assign(city=city) for f in files]
    return complete_weather_days(pd.concat(parts, ignore_index=True))


def load_tables(folder: Path = PROCESSED_DIR) -> dict[str, pd.DataFrame]:
    """The five history tables. weather_daily is made from the raw weather files the
    first time (on the laptop); after that it is its own table like the others."""
    tables = {}
    for name in TABLES:
        path = folder / f"{name}.parquet"
        if name == "weather_daily" and not path.exists():
            tables[name] = weather_from_raw()
            continue
        tables[name] = pd.read_parquet(path)
    if "city" not in tables["weather_daily"].columns:   # tables saved before Mumbai: Delhi only
        tables["weather_daily"] = tables["weather_daily"].assign(city="delhi")
    return tables


def save_tables(tables: dict[str, pd.DataFrame], folder: Path = PROCESSED_DIR) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in TABLES:
        path = folder / f"{name}.parquet"
        tables[name].to_parquet(path, index=False)
        paths.append(path)
    return paths


# ---------------------------------------------------------------- helpers

def replace_tail(old: pd.DataFrame, new: pd.DataFrame, time_col: str, by: str | None = None) -> pd.DataFrame:
    """Old rows up to where `new` starts, then `new` (per `by` group, e.g. station).
    Groups that `new` doesn't cover keep all their old rows."""
    if new.empty:
        return old
    if by is None:
        kept = old[old[time_col] < new[time_col].min()]
    else:
        starts = new.groupby(by)[time_col].min()
        start = old[by].map(starts)
        kept = old[start.isna() | (old[time_col] < start)]
    out = pd.concat([kept, new.astype({c: t for c, t in old.dtypes.items() if c in new})], ignore_index=True)
    return out.sort_values([c for c in (by, time_col) if c]).reset_index(drop=True)


def complete_weather_days(hourly: pd.DataFrame) -> pd.DataFrame:
    """Hourly weather -> daily weather, keeping only days with all 24 hours of every
    variable. The archive lags a few days behind, and a half-filled day would look calm
    (rain adds up to too little)."""
    variables = SETTINGS["weather_variables"]
    if "city" not in hourly.columns:
        hourly = hourly.assign(city="delhi")
    day = hourly["time_ist"].dt.normalize()
    hours = hourly[variables].notna().all(axis=1).groupby([hourly["city"], day]).sum()
    full = set(hours[hours == 24].index)
    keep = [(c, d) in full for c, d in zip(hourly["city"], day)]
    return daily_weather(hourly[keep])


def start_from(last: pd.Timestamp) -> pd.Timestamp:
    """Refetch a few days before a table's last day: its tail may be incomplete."""
    return pd.Timestamp(last).normalize() - pd.Timedelta(days=W["overlap_days"])


# ---------------------------------------------------------------- one source each

def refresh_pm25(hourly: pd.DataFrame, daily: pd.DataFrame, today: date,
                 notes: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """New hourly + daily PM2.5 per station, up to midnight IST this morning."""
    end = pd.Timestamp(today).tz_localize(TZ)
    new_hourly, new_daily = [], []
    for s in STATIONS:
        last = hourly.loc[hourly["station"] == s["key"], "datetime"].max()
        if pd.isna(last):
            notes.append(f"PM2.5 {s['key']}: no history to extend")
            continue
        start = start_from(last.tz_localize(None)).tz_localize(TZ)
        try:
            raw = openaq.fetch_recent_readings(s["openaq_id"], start, end)
        except Exception as error:  # one station failing must not stop the others
            notes.append(f"PM2.5 {s['key']}: {type(error).__name__}")
            continue
        clean = clean_hourly(raw)
        if clean.empty:
            notes.append(f"PM2.5 {s['key']}: nothing new")
            continue
        clean = clean[(clean.index >= start) & (clean.index < end)]
        day = daily_average(clean)
        new_hourly.append(clean.reset_index().assign(station=s["key"]))
        new_daily.append(day.reset_index().assign(station=s["key"]))
    if not new_hourly:
        return hourly, daily
    nh = pd.concat(new_hourly, ignore_index=True)[hourly.columns]
    nd = pd.concat(new_daily, ignore_index=True)[daily.columns]
    nd = nd.assign(date=nd["date"].astype(daily["date"].dtype))
    return replace_tail(hourly, nh, "datetime", by="station"), replace_tail(daily, nd, "date", by="station")


def refresh_weather(weather_daily: pd.DataFrame, today: date, notes: list[str]) -> pd.DataFrame:
    """Top up each active city's weather."""
    new_parts = []
    for city in ACTIVE_CITIES:
        last = weather_daily.loc[weather_daily["city"] == city, "date"].max()
        if pd.isna(last):
            notes.append(f"weather {city}: no history to extend")
            continue
        start = start_from(last)
        try:
            hourly = weather.fetch_weather_history(f"{start:%Y-%m-%d}", f"{today - timedelta(days=1)}", city=city)
        except Exception as error:
            notes.append(f"weather {city}: {type(error).__name__}")
            continue
        new_parts.append(complete_weather_days(hourly.assign(city=city)))
    if not new_parts:
        return weather_daily
    new = pd.concat(new_parts, ignore_index=True)
    return replace_tail(weather_daily, new.astype({"date": weather_daily["date"].dtype}), "date", by="city")


def refresh_fires(fires: pd.DataFrame, today: date, notes: list[str]) -> pd.DataFrame:
    """Both satellites, archive where it exists and near-real-time after (as in Phase 1)."""
    first, last = start_from(fires["date"].max()).date(), today - timedelta(days=1)
    parts = []
    for name, sources in firms.SATELLITES.items():
        try:
            archive_end = firms.archive_end_date(sources[0])
            for source, day, days in firms.request_windows(first, last, archive_end, sources):
                parts.append(firms.fetch_hotspots(source, day, days).assign(satellite=name))
        except Exception as error:
            notes.append(f"fires {name}: {type(error).__name__}")
            return fires  # half the satellites would undercount: keep the old table
    counts = daily_fire_counts(pd.concat(parts, ignore_index=True)).reset_index()
    counts = counts[(counts["date"] >= pd.Timestamp(first)) & (counts["date"] <= pd.Timestamp(last))]
    return replace_tail(fires, counts.reindex(columns=fires.columns, fill_value=0), "date")


def refresh_cams(cams: pd.DataFrame, today: date, notes: list[str]) -> pd.DataFrame:
    """Top up each active city's CAMS values."""
    end = today - timedelta(days=1)
    new_parts = []
    for city in ACTIVE_CITIES:
        last = cams.loc[cams["city"] == city, "date"].max()
        if pd.isna(last):
            notes.append(f"CAMS {city}: no history to extend")
            continue
        start = start_from(last).date()
        try:
            hourly = cams_ingest._all_stations(city, lambda lat, lon: cams_ingest.fetch_history(lat, lon, start, end))
        except Exception as error:
            notes.append(f"CAMS {city}: {type(error).__name__}")
            continue
        new_parts.append(daily_means(hourly).assign(city=city))
    if not new_parts:
        return cams
    new = pd.concat(new_parts, ignore_index=True)
    return replace_tail(cams, new[cams.columns], "date", by="station")


def refresh_all(tables: dict[str, pd.DataFrame], today: date | None = None) -> tuple[dict, list[str]]:
    """Top up every table to yesterday. Returns (tables, notes about problems)."""
    today = today or pd.Timestamp.now(tz=TZ).date()
    notes: list[str] = []
    out = dict(tables)
    out["pm25_hourly"], out["pm25_daily"] = refresh_pm25(tables["pm25_hourly"], tables["pm25_daily"], today, notes)
    out["weather_daily"] = refresh_weather(tables["weather_daily"], today, notes)
    out["fires_daily"] = refresh_fires(tables["fires_daily"], today, notes)
    out["cams_daily"] = refresh_cams(tables["cams_daily"], today, notes)
    return out, notes


def last_days(tables: dict[str, pd.DataFrame]) -> dict[str, str]:
    """The newest day in each table (for the log)."""
    cols = {"pm25_hourly": "datetime", "pm25_daily": "date", "weather_daily": "date",
            "fires_daily": "date", "cams_daily": "date"}
    out = {}
    for name, col in cols.items():
        t = tables[name]
        if name == "pm25_daily":
            t = t.dropna(subset=["pm25"])
        out[name] = f"{pd.Timestamp(t[col].max()):%Y-%m-%d}"
    return out
