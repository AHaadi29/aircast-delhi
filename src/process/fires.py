"""
Fires: turn the list of satellite hotspots into one number per day.

Where this sits in the architecture: box 2, CLEANING.

Each row from FIRMS is one fire pixel with the date and time the satellite
saw it. The model needs something simpler: "how many fires were burning in
Punjab and Haryana on this day?"
"""

from __future__ import annotations

import pandas as pd

from src.config import PROCESSED_DIR, SETTINGS
from src.ingest.firms import load_hotspots

# VIIRS marks each hotspot l(ow), n(ominal) or h(igh) confidence. "Low" is
# often sun glint or a hot roof, so we don't count it.
TRUSTED_CONFIDENCE = {"n", "h"}


def hotspot_time_ist(hotspots: pd.DataFrame) -> pd.Series:
    """When each hotspot was seen, in IST.

    FIRMS gives the date and time in UTC (acq_date "2024-11-01",
    acq_time "2015" meaning 20:15). The satellite's night pass over Punjab
    is around 20:00 UTC, which is 01:30 the NEXT morning in India, so
    using the UTC date would put those fires on the wrong day.
    """
    clock = hotspots["acq_time"].astype(str).str.zfill(4)
    utc = pd.to_datetime(hotspots["acq_date"].astype(str) + " " + clock, format="%Y-%m-%d %H%M", utc=True)
    return utc.dt.tz_convert(SETTINGS["timezone"])


def daily_fire_counts(hotspots: pd.DataFrame) -> pd.DataFrame:
    """One row per IST calendar day.

    Columns:
      fires         : trusted hotspots that day (the higher of the satellites)
      frp           : "fire radiative power" in megawatts, added up over the day,
                      a measure of how intensely the fires burned (same rule)
      fires_<name>  : each satellite's own count, kept so we can check them

    Why the higher of the two: a satellite that is switched off reports
    nothing, which looks exactly like a day without fires (Suomi-NPP did
    this on 32 busy fire days). On a normal day the two broadly agree, and
    on an outage day the higher count saves us from recording a false zero.
    The higher of two counts runs a little above either one alone, but it
    does so in every year alike, so years stay comparable.
    Days with no fires on either are kept as 0, because "no fires" is information.
    """
    # Some FIRMS products spell it out ("nominal"); the first letter is enough.
    confidence = hotspots["confidence"].astype(str).str[0].str.lower()
    day = hotspot_time_ist(hotspots).dt.tz_localize(None).dt.normalize()
    table = pd.DataFrame({
        "date": day,
        "satellite": hotspots["satellite"] if "satellite" in hotspots else "snpp",
        "frp": hotspots["frp"],
    })
    # First to last day the DOWNLOAD covers (not just the days with a trusted
    # fire), so quiet days at either end still appear as 0.
    all_days = pd.date_range(day.min(), day.max(), freq="D", name="date")

    trusted = table[confidence.isin(TRUSTED_CONFIDENCE)]
    per_satellite = trusted.groupby(["date", "satellite"])["frp"].agg(["size", "sum"])
    counts = per_satellite["size"].unstack("satellite").reindex(all_days).fillna(0).astype(int)
    power = per_satellite["sum"].unstack("satellite").reindex(all_days).fillna(0.0)

    daily = pd.DataFrame({"fires": counts.max(axis=1), "frp": power.max(axis=1)})
    for satellite in table["satellite"].unique():
        daily[f"fires_{satellite}"] = counts[satellite] if satellite in counts else 0
    return daily


def build_daily_fires() -> pd.DataFrame:
    """Count fires per day and save data/processed/fires_daily.parquet."""
    daily = daily_fire_counts(load_hotspots())
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    daily.reset_index().to_parquet(PROCESSED_DIR / "fires_daily.parquet", index=False)
    return daily
