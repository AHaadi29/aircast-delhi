"""
One station, one continuous series: join the OpenAQ and CPCB history.

Where this sits in the architecture: the hand-off from box 1 (INGESTION)
to box 2 (CLEANING). Everything after this point calls
`load_station_readings` and never has to know there were two sources.
"""

from __future__ import annotations

import pandas as pd

from src.config import RAW_DIR

# Listed in order of preference. Where two sources have a reading for the
# same moment we keep the first one. OpenAQ comes first because it is also
# what the daily pipeline uses, so history and live data stay consistent.
SOURCES = ["openaq", "cpcb"]


def load_station_readings(station_key: str) -> pd.DataFrame:
    """Every raw reading we have for one station, from all sources.

    Columns: datetime (IST), parameter, value, source. The sources overlap
    (both have 2025), so duplicates of the same moment are dropped;
    otherwise that period would count twice in every average.
    """
    frames = []
    for source in SOURCES:
        for path in sorted((RAW_DIR / source / station_key).glob("*.parquet")):
            df = pd.read_parquet(path, columns=["datetime", "parameter", "value"])
            frames.append(df.assign(source=source))
    if not frames:
        return pd.DataFrame(columns=["datetime", "parameter", "value", "source"])

    # concat keeps SOURCES order, so keep="first" keeps the preferred source
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["datetime", "parameter"], keep="first")
    return df.sort_values(["datetime", "parameter"]).reset_index(drop=True)
