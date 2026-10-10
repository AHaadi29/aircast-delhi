"""
NASA FIRMS: crop-fire hotspots seen by satellite.

Where this sits in the architecture: box 1, INGESTION.

Why we need it: every October and November farmers in Punjab and Haryana
burn crop stubble, and north-westerly winds carry the smoke to Delhi. The
VIIRS instrument flies on several NASA/NOAA satellites; each passes over
twice a day and reports every pixel that looks like a fire (a "hotspot").

We download TWO satellites (Suomi-NPP and NOAA-20). One satellite alone is
not safe: Suomi-NPP has no data at all from 28 Apr to 2 Jun 2026, right in
the wheat-burning season, and a satellite that is switched off looks exactly
like a day with no fires. With two, an outage on one is covered by the other.

We download every hotspot inside the box in settings.yaml -> fire_bbox and
save them untouched. Counting fires per day happens in src/process/fires.py.

FIRMS has two versions of the same data:
  - "SP"  (standard processing): the quality-checked archive, a few months behind
  - "NRT" (near real time):      the latest days, available within hours
We use SP wherever it exists and NRT for the newest days after it.
"""

from __future__ import annotations

import io
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pandas as pd
import requests

from src.config import RAW_DIR, SETTINGS, get_key

API_URL = "https://firms.modaps.eosdis.nasa.gov/api"
# Our short name for each satellite -> (archive source, recent source) in FIRMS
SATELLITES = {
    "snpp": ("VIIRS_SNPP_SP", "VIIRS_SNPP_NRT"),
    "noaa20": ("VIIRS_NOAA20_SP", "VIIRS_NOAA20_NRT"),
}
MAX_DAYS_PER_REQUEST = 5          # FIRMS allows 1-5 days per request
STATUS_URL = "https://firms.modaps.eosdis.nasa.gov/mapserver/mapkey_status/"
QUOTA_SAFETY_MARGIN = 50          # below this many transactions left, treat a refusal as "quota used up"
QUOTA_WAIT_SECONDS = 60
QUOTA_WAITS = 15                  # the quota window is 10 minutes, so 15 waits is plenty
FIRMS_DIR = RAW_DIR / "firms"
# What the rest of the project needs from each hotspot
HOTSPOT_COLUMNS = ["latitude", "longitude", "acq_date", "acq_time", "confidence", "frp", "daynight"]


def _request(url: str, **params) -> requests.Response:
    """One HTTP call. The MAP_KEY travels in the URL, so a failure is
    reported without the URL: the key must never reach the screen or a log."""
    try:
        return requests.get(url, params=params or None, timeout=120)
    except requests.RequestException as error:
        raise RuntimeError(f"FIRMS request failed ({type(error).__name__})") from None


def quota_left() -> int:
    """How many "transactions" the key has left in the current 10 minutes.

    FIRMS allows 5,000 per 10 minutes, and one request over a big box costs
    several of them, so downloading years of history does run out.
    """
    status = _request(STATUS_URL, MAP_KEY=get_key("FIRMS_MAP_KEY")).json()
    return int(status["transaction_limit"]) - int(status["current_transactions"])


def _get(path: str) -> str:
    """Call the FIRMS API, waiting for the quota to refill if it has run out."""
    url = f"{API_URL}/{path.format(key=get_key('FIRMS_MAP_KEY'))}"
    for _ in range(QUOTA_WAITS):
        response = _request(url)
        if response.ok:
            return response.text
        # A refused request is either the quota (wait and retry) or a real
        # mistake in the request (stop now, waiting won't help).
        if quota_left() > QUOTA_SAFETY_MARGIN:
            raise RuntimeError(f"FIRMS answered HTTP {response.status_code}")
        time.sleep(QUOTA_WAIT_SECONDS)
    raise RuntimeError("FIRMS quota did not refill in time; run the script again later")


def archive_end_date(archive_source: str) -> date:
    """The last day the quality-checked archive covers. Later days come from NRT."""
    table = pd.read_csv(io.StringIO(_get("data_availability/csv/{key}/" + archive_source)))
    return date.fromisoformat(table.loc[table["data_id"] == archive_source, "max_date"].iloc[0])


def request_windows(start: date, end: date, archive_end: date,
                    sources: tuple[str, str] = SATELLITES["snpp"]) -> list[tuple[str, date, int]]:
    """Split start..end into requests of at most 5 days: (source, first day, number of days).

    A request never mixes the two sources, so the window is cut where the
    archive ends and NRT takes over.
    """
    archive_source, recent_source = sources
    windows = []
    day = start
    while day <= end:
        if day <= archive_end:
            source, last = archive_source, min(end, archive_end)
        else:
            source, last = recent_source, end
        days = min(MAX_DAYS_PER_REQUEST, (last - day).days + 1)
        windows.append((source, day, days))
        day += timedelta(days=days)
    return windows


def fetch_hotspots(source: str, first_day: date, days: int) -> pd.DataFrame:
    """Every hotspot in the fire box for `days` days starting at `first_day`."""
    west, south, east, north = SETTINGS["fire_bbox"]
    text = _get(f"area/csv/{{key}}/{source}/{west},{south},{east},{north}/{days}/{first_day}")
    if not text.startswith("latitude"):
        # On a problem FIRMS sends a plain sentence instead of a CSV
        raise RuntimeError(f"FIRMS did not return data for {first_day}: {text[:80]!r}")
    # Read these as text: the archive writes version as 2 but NRT as "2.0NRT",
    # and a column that is a number in some rows and text in others can't be saved.
    df = pd.read_csv(io.StringIO(text), dtype={"acq_time": str, "confidence": str, "version": str})
    return df.assign(source=source)


def download_year(satellite: str, year: int, archive_end: date, workers: int = 2) -> pd.DataFrame:
    """One satellite's hotspots for one calendar year (up to yesterday for the current year)."""
    start = date(year, 1, 1)
    end = min(date(year, 12, 31), date.today() - timedelta(days=1))
    windows = request_windows(start, end, archive_end, SATELLITES[satellite])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        frames = list(pool.map(lambda w: fetch_hotspots(*w), windows))
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def download_history(start_year: int, force: bool = False) -> None:
    """Save each satellite and year to data/raw/firms/<satellite>/<year>.parquet.

    Finished past years are skipped (stop and resume any time); the current
    year is always refreshed because it keeps growing. When the quota runs
    out the download pauses by itself and carries on.
    """
    for satellite, (archive_source, _) in SATELLITES.items():
        out_dir = FIRMS_DIR / satellite
        out_dir.mkdir(parents=True, exist_ok=True)
        archive_end = archive_end_date(archive_source)
        for year in range(start_year, date.today().year + 1):
            path = out_dir / f"{year}.parquet"
            if path.exists() and year < date.today().year and not force:
                print(f"  {satellite} {year}: already downloaded, skipping", flush=True)
                continue
            df = download_year(satellite, year, archive_end)
            if df.empty:
                print(f"  {satellite} {year}: nothing returned", flush=True)
                continue
            df.to_parquet(path, index=False)
            print(f"  {satellite} {year}: {len(df):,} hotspots saved", flush=True)


def load_hotspots() -> pd.DataFrame:
    """Every hotspot we have downloaded, all years and both satellites,
    with a `satellite` column saying which one saw it."""
    frames = []
    for satellite in SATELLITES:
        for path in sorted((FIRMS_DIR / satellite).glob("*.parquet")):
            frames.append(pd.read_parquet(path, columns=HOTSPOT_COLUMNS).assign(satellite=satellite))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)
