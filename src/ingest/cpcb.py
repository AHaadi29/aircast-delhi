"""
CPCB files from OpenCity: the second source of PM2.5 history.

Where this sits in the architecture: box 1, INGESTION.

Why we need it: OpenAQ has no Indian government data from Nov 2022 to
Feb 2025. OpenCity (data.opencity.in) republishes CPCB's own station files,
one CSV per station covering 2024 and 2025 at 15-minute steps.

This module turns those CSVs into exactly the same table layout as
src/ingest/openaq.py, so later steps don't care which source a reading
came from. That's called "schema alignment".
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

from src.config import RAW_DIR, SETTINGS

CKAN_API = "https://data.opencity.in/api/3/action/package_show"
CPCB_DIR = RAW_DIR / "cpcb"

# Column prefix in the CSV -> our parameter name (same names OpenAQ uses).
# We match on the prefix because the full header is "PM2.5 (µg/m³)".
PARAMETER_COLUMNS = {"PM2.5": "pm25", "PM10": "pm10"}


def read_cpcb_file(path: Path | str) -> pd.DataFrame:
    """One CPCB station CSV -> long table: location, datetime, parameter, unit, value.

    The trap in these files: `Timestamp` reads like
    "2024-01-01T00:15:00.000000+0000", which claims to be UTC. It isn't:
    the clock time is already IST. (Checked against OpenAQ: read as IST the
    two sources agree reading for reading; read as UTC they are 5.5 hours
    apart.) So we throw away the "+0000" and label the time as IST.
    """
    df = pd.read_csv(path)
    clock = pd.to_datetime(df["Timestamp"].str.slice(0, 19))      # drop the false "+0000"
    when = clock.dt.tz_localize(SETTINGS["timezone"]).astype(f"datetime64[us, {SETTINGS['timezone']}]")

    frames = []
    for column in df.columns:
        prefix = column.split(" ")[0]
        if prefix not in PARAMETER_COLUMNS:
            continue
        frames.append(pd.DataFrame({
            "location": df["Station Name"],
            "datetime": when,
            "parameter": PARAMETER_COLUMNS[prefix],
            "unit": "µg/m³",
            "value": pd.to_numeric(df[column], errors="coerce"),
        }))
    out = pd.concat(frames, ignore_index=True).dropna(subset=["value"])
    return out.sort_values(["datetime", "parameter"]).reset_index(drop=True)


def csv_path(station_key: str) -> Path:
    return CPCB_DIR / "csv" / f"{station_key}_2024-25.csv"


def resource_urls(dataset: str) -> dict[str, str]:
    """Ask OpenCity's catalogue for the dataset's files: {resource id: download link}."""
    response = requests.get(CKAN_API, params={"id": dataset}, timeout=60)
    response.raise_for_status()
    return {r["id"]: r["url"] for r in response.json()["result"]["resources"]}


def download_csv(station_key: str, url: str, force: bool = False) -> Path:
    """Save one station's CSV untouched (about 10 MB). Skipped if already there."""
    path = csv_path(station_key)
    if path.exists() and not force:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=300)
    response.raise_for_status()
    path.write_bytes(response.content)
    return path


def convert_station_history(station_key: str) -> dict[int, int]:
    """CSV -> data/raw/cpcb/<station_key>/<year>.parquet, the same layout
    OpenAQ uses. Returns {year: number of PM2.5 readings saved}."""
    df = read_cpcb_file(csv_path(station_key))
    out_dir = CPCB_DIR / station_key
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = {}
    for year, part in df.groupby(df["datetime"].dt.year):
        part.to_parquet(out_dir / f"{year}.parquet", index=False)
        saved[int(year)] = int((part["parameter"] == "pm25").sum())
    return saved
