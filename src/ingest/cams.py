"""
Download CAMS pollution forecasts from Open-Meteo (free, no API key).

Where this sits in the architecture: box 1, INGESTION.
CAMS is the European Copernicus physics model of the atmosphere. We use it twice:
  1. as a BASELINE to beat (guide Section 9, model #2), and
  2. as a FEATURE (`cams_pm25_forecast`): the physics model's opinion as one more clue.

Two kinds of data, kept apart on purpose:
  - history  : Open-Meteo's past CAMS values, from August 2022. Open-Meteo builds this
               by stitching together the newest model run for each hour, so for a past
               day it is roughly the "D+0" forecast. That is better than what CAMS really
               knew 1-3 days ahead, which makes it an OPTIMISTIC baseline.
               -> data/raw/cams/<city>/history_<year>.parquet
  - snapshots: the live forecast as it looks when we save it, with the date we saved it
               (`issued_date`). Saved every day from now on, this becomes an honest archive
               of what CAMS forecast for D+1, D+2, D+3.
               -> data/raw/cams/<city>/issued/<issued_date>.parquet

CAMS's grid is coarse (about 45 km), but Delhi's stations still fall in two different
grid cells, so we ask for each station's own location.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import requests

from src.config import ACTIVE_CITIES, RAW_DIR, SETTINGS, get_city

AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
CAMS = SETTINGS["cams"]


def _params(lat: float, lon: float) -> dict:
    return {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(CAMS["variables"]),
        "domains": CAMS["domain"],
        "timezone": SETTINGS["timezone"],  # ask for IST directly
    }


def _to_dataframe(payload: dict) -> pd.DataFrame:
    """Open-Meteo returns {"hourly": {"time": [...], "pm2_5": [...]}}: one row per hour."""
    df = pd.DataFrame(payload["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    return df.rename(columns={"time": "time_ist"})


def _get(params: dict) -> pd.DataFrame:
    response = requests.get(AIR_QUALITY_URL, params=params, timeout=60)
    response.raise_for_status()  # turns HTTP errors into Python errors
    return _to_dataframe(response.json())


def year_windows(start: date, end: date) -> list[tuple[int, date, date]]:
    """Split [start, end] into one (year, first day, last day) window per calendar year."""
    return [
        (year, max(start, date(year, 1, 1)), min(end, date(year, 12, 31)))
        for year in range(start.year, end.year + 1)
    ]


def fetch_history(lat: float, lon: float, start: date, end: date) -> pd.DataFrame:
    """Hourly past CAMS values (IST) at one location between two dates."""
    return _get({**_params(lat, lon), "start_date": start.isoformat(), "end_date": end.isoformat()})


def fetch_forecast(lat: float, lon: float, days: int = CAMS["forecast_days"]) -> pd.DataFrame:
    """Hourly CAMS forecast (IST) at one location, from today 00:00 for `days` days."""
    return _get({**_params(lat, lon), "forecast_days": days})


def _all_stations(city: str, fetch) -> pd.DataFrame:
    """Call `fetch(lat, lon)` for every station of a city and stack the results."""
    parts = []
    for station in get_city(city)["stations"]:
        df = fetch(station["lat"], station["lon"])
        df.insert(0, "station", station["key"])
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def download_history(start: str | None = None, force: bool = False) -> None:
    """Download CAMS history up to yesterday, one file per city and year.
    Finished years are skipped unless `force`; the current year is always refreshed."""
    first = max(date.fromisoformat(start or CAMS["start"]), date.fromisoformat(CAMS["start"]))
    yesterday = date.today() - timedelta(days=1)

    for city in ACTIVE_CITIES:
        out_dir = RAW_DIR / "cams" / city
        out_dir.mkdir(parents=True, exist_ok=True)
        for year, y_start, y_end in year_windows(first, yesterday):
            path = out_dir / f"history_{year}.parquet"
            if path.exists() and year < date.today().year and not force:
                print(f"[{city}] CAMS {year}: already downloaded, skipping")
                continue
            print(f"[{city}] downloading CAMS {y_start} -> {y_end} ...", flush=True)
            df = _all_stations(city, lambda lat, lon: fetch_history(lat, lon, y_start, y_end))
            df.to_parquet(path, index=False)
            print(f"  saved {len(df):,} hourly rows")


def save_forecast_snapshot(issued: date | None = None) -> list:
    """Save today's live CAMS forecast for every active city, tagged with `issued_date`.
    Run this once a day (at forecast time) to build an honest D+1..D+3 archive."""
    issued = issued or date.today()
    paths = []
    for city in ACTIVE_CITIES:
        out_dir = RAW_DIR / "cams" / city / "issued"
        out_dir.mkdir(parents=True, exist_ok=True)
        df = _all_stations(city, fetch_forecast)
        df.insert(0, "issued_date", pd.Timestamp(issued))
        path = out_dir / f"{issued.isoformat()}.parquet"
        df.to_parquet(path, index=False)
        paths.append(path)
        print(f"[{city}] saved CAMS forecast issued {issued}: {len(df):,} hourly rows")
    return paths


if __name__ == "__main__":
    # Quick test:  python -m src.ingest.cams
    c = get_city("delhi")
    sample = fetch_history(c["lat"], c["lon"], date(2024, 11, 1), date(2024, 11, 2))
    print(sample.head(10))
    print(f"\n{len(sample)} rows, columns: {list(sample.columns)}")
