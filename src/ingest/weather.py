"""
Download hourly weather for each active city from Open-Meteo (free, no API key).

Where this sits in the architecture: box 1, INGESTION.
It fetches raw data and saves it untouched, so cleaning can be re-run
any time without downloading again.

Two endpoints:
  - archive  : past weather (ERA5 reanalysis), used for TRAINING.
               The newest few days arrive with a delay of a few days.
  - forecast : the next days' weather, used for DAILY FORECASTING.
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import requests

from src.config import ACTIVE_CITIES, RAW_DIR, SETTINGS, get_city

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


def _to_dataframe(payload: dict) -> pd.DataFrame:
    """Open-Meteo returns {"hourly": {"time": [...], "temperature_2m": [...]}}.
    Turn that into a table with one row per hour."""
    df = pd.DataFrame(payload["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    return df.rename(columns={"time": "time_ist"})


def fetch_weather_history(start: str, end: str, city: str = "delhi") -> pd.DataFrame:
    """Hourly past weather for one city between two dates ("YYYY-MM-DD"), in IST.

    We use the city centre: weather barely changes across one city, while
    pollution does (that's why pollution is per station, weather per city).
    """
    c = get_city(city)
    params = {
        "latitude": c["lat"],
        "longitude": c["lon"],
        "start_date": start,
        "end_date": end,
        "hourly": ",".join(SETTINGS["weather_variables"]),
        "timezone": SETTINGS["timezone"],  # ask for IST directly
    }
    response = requests.get(ARCHIVE_URL, params=params, timeout=60)
    response.raise_for_status()  # turns HTTP errors into Python errors
    return _to_dataframe(response.json())


def fetch_weather_forecast(city: str = "delhi", days: int = 4) -> pd.DataFrame:
    """Hourly weather forecast for one city for the next `days` days, in IST."""
    c = get_city(city)
    params = {
        "latitude": c["lat"],
        "longitude": c["lon"],
        "hourly": ",".join(SETTINGS["weather_variables"]),
        "forecast_days": days,
        "timezone": SETTINGS["timezone"],
    }
    response = requests.get(FORECAST_URL, params=params, timeout=60)
    response.raise_for_status()
    return _to_dataframe(response.json())


def download_history_to_parquet(start: str, end: str | None = None) -> None:
    """For every active city, download history one year at a time (smaller,
    safer requests) and save data/raw/weather/<city>/weather_<year>.parquet."""
    end = end or date.today().isoformat()

    for city in ACTIVE_CITIES:
        out_dir = RAW_DIR / "weather" / city
        out_dir.mkdir(parents=True, exist_ok=True)

        for year in range(int(start[:4]), int(end[:4]) + 1):
            path = out_dir / f"weather_{year}.parquet"
            if path.exists() and year < date.today().year:
                print(f"[{city}] weather {year}: already downloaded, skipping")
                continue  # past years never change, so don't download them twice
            y_start = max(start, f"{year}-01-01")
            y_end = min(end, f"{year}-12-31")
            print(f"[{city}] downloading weather {y_start} -> {y_end} ...")
            df = fetch_weather_history(y_start, y_end, city=city)
            df["city"] = city
            df.to_parquet(path, index=False)
            print(f"  saved {len(df):,} hourly rows")


if __name__ == "__main__":
    # Quick test:  python -m src.ingest.weather
    sample = fetch_weather_history("2024-11-01", "2024-11-03", city="delhi")
    print(sample.head(10))
    print(f"\n{len(sample)} rows, columns: {list(sample.columns)}")
