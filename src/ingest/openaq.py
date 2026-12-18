"""
OpenAQ: our "ground truth" pollution data (real PM2.5 measured by CPCB/DPCC stations).

Where this sits in the architecture: box 1, INGESTION.

Two ways we talk to OpenAQ:

1. The API (needs OPENAQ_API_KEY): small, fast questions like
   "which monitoring stations are within 25 km of Delhi's centre?"

2. The AWS S3 archive (no key, no AWS account): bulk history. OpenAQ stores
   one small gzip CSV per station per day:
       s3://openaq-data-archive/records/csv.gz/locationid=<ID>/year=<YYYY>/month=<MM>/
   Files appear about 72 hours after each day ends, so the archive is perfect
   for training history; the most recent days come from the API later (Phase 5).
"""

from __future__ import annotations

import io
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd
import requests

from src.config import RAW_DIR, SETTINGS, get_key

API_URL = "https://api.openaq.org/v3"
ARCHIVE_BUCKET = "openaq-data-archive"
PM25_PARAMETER_ID = 2          # OpenAQ's internal id for "pm25"
PARAMETERS_TO_KEEP = {"pm25", "pm10"}


# --------------------------------------------------------------------------
# Part 1: finding stations through the API
# --------------------------------------------------------------------------

def fetch_locations_near(lat: float, lon: float, radius_m: int = 25_000) -> pd.DataFrame:
    """Every PM2.5 monitoring location within `radius_m` metres (API max: 25,000).

    Returns one row per location with its id, name, coordinates, which
    organisation runs it, and the first/last time it reported data.
    """
    params = {
        "coordinates": f"{lat:.4f},{lon:.4f}",   # OpenAQ wants "latitude,longitude"
        "radius": radius_m,
        "parameters_id": PM25_PARAMETER_ID,
        "limit": 1000,
    }
    headers = {"X-API-Key": get_key("OPENAQ_API_KEY")}
    response = requests.get(f"{API_URL}/locations", params=params, headers=headers, timeout=60)
    response.raise_for_status()

    rows = []
    for loc in response.json()["results"]:
        rows.append({
            "openaq_id": loc["id"],
            "name": loc.get("name"),
            "lat": loc["coordinates"]["latitude"],
            "lon": loc["coordinates"]["longitude"],
            "provider": (loc.get("provider") or {}).get("name"),
            "is_monitor": loc.get("isMonitor"),
            "first_utc": (loc.get("datetimeFirst") or {}).get("utc"),
            "last_utc": (loc.get("datetimeLast") or {}).get("utc"),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["first_utc"] = pd.to_datetime(df["first_utc"], utc=True)
        df["last_utc"] = pd.to_datetime(df["last_utc"], utc=True)
    return df


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distance between two points on Earth in km (the 'great-circle' distance).

    We can't just subtract coordinates: the Earth is round, so we use the
    haversine formula, which is standard for GPS distances.
    """
    r = 6371.0  # Earth's radius in km
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _name_matches(station_name: str, location_name: str | None) -> bool:
    """True if every word of our station name appears in OpenAQ's name.
    'Anand Vihar' matches 'Anand Vihar, New Delhi - DPCC'."""
    if not location_name:
        return False

    def words(text: str) -> set[str]:
        # "R.K. Puram - DPCC" -> {"rk", "puram", "dpcc"}
        return set(re.findall(r"[a-z0-9]+", text.lower().replace(".", "")))

    ours, theirs = words(station_name), words(location_name)
    if ours <= theirs:          # <= means "is a subset of": every word appears
        return True
    # Multi-word names can be spaced differently: "RK Puram" vs "R K Puram".
    # Compare with all spaces removed, but only for multi-word names, so a
    # short name like "ITO" can't match inside "mONITOring".
    def compact(text: str) -> str:
        return "".join(re.findall(r"[a-z0-9]+", text.lower()))

    return len(ours) > 1 and compact(station_name) in compact(location_name)


def match_station(station: dict, candidates: pd.DataFrame, max_km: float = 2.0,
                  active_within_days: int = 30) -> pd.Series | None:
    """Pick the best OpenAQ location for one of our configured stations.

    Rules, in order:
      1. It must be within `max_km` of the station's approximate coordinates.
      2. Prefer locations whose name matches ours.
      3. Prefer locations that are still reporting. OpenAQ sometimes lists the
         same station twice: a dead entry with a few weeks of old data and the
         live one. "Still reporting" means its last reading is within
         `active_within_days` of the newest reading in the whole list.
      4. Then prefer the longest data history (earliest first reading).
      5. Then the most recent last reading, then the closest.
    Returns None if nothing is close enough, so we never guess wildly.
    """
    if candidates.empty:
        return None
    c = candidates.copy()
    # Measured against the newest reading in the list (not today's date), so
    # the result doesn't change depending on when the CSV was fetched.
    cutoff = c["last_utc"].max() - pd.Timedelta(days=active_within_days)
    c["distance_km"] = [
        haversine_km(station["lat"], station["lon"], la, lo) for la, lo in zip(c["lat"], c["lon"])
    ]
    c = c[c["distance_km"] <= max_km]
    if c.empty:
        return None
    c["name_match"] = [_name_matches(station["name"], n) for n in c["name"]]
    c["is_active"] = c["last_utc"] >= cutoff
    c = c.sort_values(
        ["name_match", "is_active", "first_utc", "last_utc", "distance_km"],
        ascending=[False, False, True, False, True],
    )
    return c.iloc[0]


# --------------------------------------------------------------------------
# Part 2: downloading history from the public S3 archive
# --------------------------------------------------------------------------

def _s3_client():
    """An S3 client that doesn't need AWS credentials ("unsigned" requests),
    because the OpenAQ bucket is public."""
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config
    return boto3.client("s3", region_name="us-east-1",
                        config=Config(signature_version=UNSIGNED, max_pool_connections=32))


def _list_files(s3, location_id: int, year: int) -> list[str]:
    """All daily files for one location and year. S3 returns at most 1,000
    names per request, so we follow the 'paginator' through every page."""
    prefix = f"records/csv.gz/locationid={location_id}/year={year}/"
    keys = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=ARCHIVE_BUCKET, Prefix=prefix):
        keys += [obj["Key"] for obj in page.get("Contents", [])]
    return keys


def _read_file(s3, key: str) -> pd.DataFrame:
    body = s3.get_object(Bucket=ARCHIVE_BUCKET, Key=key)["Body"].read()
    df = pd.read_csv(io.BytesIO(body), compression="gzip")
    # OpenAQ's files aren't 100% consistent in column naming; normalise them.
    return df.rename(columns={"sensors_id": "sensor_id", "units": "unit"})


def download_location_year(location_id: int, year: int, workers: int = 16) -> pd.DataFrame:
    """Download and combine one year of readings for one location
    (usually one every 15 minutes; see `hourly_mean`).

    One file per day means ~365 small downloads; we fetch 16 at a time in
    parallel threads, which is much faster than one by one.
    """
    s3 = _s3_client()
    keys = _list_files(s3, location_id, year)
    if not keys:
        return pd.DataFrame()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        frames = list(pool.map(lambda k: _read_file(s3, k), keys))

    df = pd.concat(frames, ignore_index=True)
    df = df[df["parameter"].isin(PARAMETERS_TO_KEEP)]

    # Timestamps arrive with offsets (e.g. +05:30). Parse as UTC, then convert
    # to IST, so every source in our project lines up on the same clock.
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_convert(SETTINGS["timezone"])
    keep = ["location_id", "sensor_id", "location", "datetime", "parameter", "unit", "value"]
    return df[[c for c in keep if c in df.columns]].sort_values("datetime").reset_index(drop=True)


def hourly_mean(readings: pd.DataFrame) -> pd.Series:
    """Average readings into one value per clock hour (hours with no data are dropped).

    The archive is NOT hourly: most stations report every 15 minutes, some
    years every 30 or 60. Averaging to hours puts every station and year on
    the same grid, and lets us count "valid hours per day" honestly.
    """
    return readings.set_index("datetime")["value"].resample("h").mean().dropna()


def download_station_history(station_key: str, location_id: int, start_year: int,
                             end_year: int | None = None, force: bool = False) -> None:
    """Save each year to data/raw/openaq/<station_key>/<year>.parquet.

    Already-downloaded past years are skipped (so you can stop and resume),
    but the current year is always refreshed because it keeps growing.
    """
    end_year = end_year or date.today().year
    out_dir = RAW_DIR / "openaq" / station_key
    out_dir.mkdir(parents=True, exist_ok=True)

    for year in range(start_year, end_year + 1):
        path = out_dir / f"{year}.parquet"
        if path.exists() and year < date.today().year and not force:
            print(f"  {station_key} {year}: already downloaded, skipping")
            continue
        df = download_location_year(location_id, year)
        if df.empty:
            print(f"  {station_key} {year}: no files in archive")
            continue
        df.to_parquet(path, index=False)
        n_pm25 = (df["parameter"] == "pm25").sum()
        print(f"  {station_key} {year}: {n_pm25:,} PM2.5 readings saved")


# --------------------------------------------------------------------------
# Part 3: the latest days through the API (daily pipeline, Phase 5)
# --------------------------------------------------------------------------

def _api_get(path: str, **params) -> dict:
    """One API call. On "too many requests" (HTTP 429) wait and try again: the free key
    allows about 60 calls a minute, and two cities' stations can go past that."""
    headers = {"X-API-Key": get_key("OPENAQ_API_KEY")}
    tries, wait = SETTINGS["pipeline"]["openaq_retries"], SETTINGS["pipeline"]["openaq_retry_wait_s"]
    for attempt in range(tries):
        response = requests.get(f"{API_URL}/{path}", params=params, headers=headers, timeout=60)
        if response.status_code != 429 or attempt == tries - 1:
            break
        retry_after = response.headers.get("Retry-After", "")
        time.sleep(float(retry_after) if retry_after.isdigit() else wait)
    response.raise_for_status()
    return response.json()


def latest_pm25_sensor(location_id: int) -> int:
    """A location can have several PM2.5 sensors over the years (old ones stop
    reporting). Pick the one that reported most recently."""
    sensors = [s for s in _api_get(f"locations/{location_id}/sensors")["results"]
               if s["parameter"]["name"] == "pm25" and s.get("datetimeLast")]
    if not sensors:
        raise RuntimeError(f"location {location_id} has no PM2.5 sensor")
    return max(sensors, key=lambda s: s["datetimeLast"]["utc"])["id"]


def measurements_to_frame(results: list[dict]) -> pd.DataFrame:
    """API measurements -> the same columns as the archive (datetime in IST, parameter, value).

    The archive stamps each reading with the END of its 15-minute period
    (checked: 99% of values match on period end, 76% on period start), so we use
    `datetimeTo` too. History and live data then fall into the same hours."""
    if not results:
        return pd.DataFrame(columns=["datetime", "parameter", "value"])
    return pd.DataFrame({
        "datetime": pd.to_datetime([r["period"]["datetimeTo"]["utc"] for r in results], utc=True)
                      .tz_convert(SETTINGS["timezone"]),
        "parameter": [r["parameter"]["name"] for r in results],
        "value": [r["value"] for r in results],
    })


def fetch_recent_readings(location_id: int, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Raw PM2.5 readings between two moments (any time zone), newest sensor only."""
    sensor = latest_pm25_sensor(location_id)
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    results, page = [], 1
    while True:
        js = _api_get(f"sensors/{sensor}/measurements", limit=1000, page=page,
                      datetime_from=start.tz_convert("UTC").strftime(fmt),
                      datetime_to=end.tz_convert("UTC").strftime(fmt))
        results += js["results"]
        if len(js["results"]) < 1000:
            break
        page += 1
    return measurements_to_frame(results).sort_values("datetime").reset_index(drop=True)
