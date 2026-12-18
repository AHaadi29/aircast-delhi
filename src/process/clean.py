"""
Cleaning: turn raw sensor readings into PM2.5 values we can trust.

Where this sits in the architecture: box 2, CLEANING, between the raw
downloads (box 1) and the features (box 3).

Raw data is messy: sensors report impossible numbers, freeze on one value,
or go silent for hours. The daily average this module produces is what the
model learns to predict, so these rules decide what counts as "the truth".

The steps, in order (rules come from config/settings.yaml -> cleaning):
  1. drop impossible values                        (pm25_min, pm25_max, drop_zero_readings)
  2. average the 15-minute readings to hours
  3. remove a "stuck" sensor's repeated value      (stuck_sensor_hours)
  4. fill short gaps with a straight line          (max_gap_hours_to_fill)
  5. average each day, if it has enough hours      (min_valid_hours_per_day)
"""

from __future__ import annotations

import pandas as pd

from src.config import PROCESSED_DIR, SETTINGS, STATIONS
from src.ingest.openaq import hourly_mean
from src.ingest.readings import load_station_readings

RULES: dict = SETTINGS["cleaning"]


def remove_stuck_values(hourly: pd.Series, min_hours: int) -> pd.Series:
    """Blank out runs where the value is exactly the same for `min_hours`+ hours.

    Real air never holds perfectly still for half a day; a frozen sensor
    does. Left in, it would teach the model that pollution can sit at one
    number regardless of wind or time of day.
    """
    # Give each run of equal neighbours its own number: the counter goes up
    # by one every time the value changes.
    run_id = (hourly != hourly.shift()).cumsum()
    run_length = hourly.groupby(run_id).transform("size")
    stuck = hourly.notna() & (run_length >= min_hours)
    return hourly.mask(stuck)


def fill_short_gaps(hourly: pd.Series, max_gap_hours: int) -> pd.Series:
    """Fill gaps of up to `max_gap_hours` by interpolation (a straight line
    between the readings on either side). Longer gaps stay empty.

    A 2-hour gap between 80 and 86 is safely "about 82 and 84". A 2-day gap
    could hide anything, so we don't invent data for it.
    """
    missing = hourly.isna()
    gap_id = (missing != missing.shift()).cumsum()
    gap_length = missing.groupby(gap_id).transform("size")
    short_gap = missing & (gap_length <= max_gap_hours)
    # limit_area="inside" never fills before the first or after the last
    # real reading: there is no second neighbour to draw the line to.
    filled = hourly.interpolate(method="linear", limit_area="inside")
    return hourly.where(~short_gap, filled)


def clean_hourly(readings: pd.DataFrame, rules: dict = RULES) -> pd.DataFrame:
    """Raw readings for one station -> one row per clock hour, with no holes
    in the timeline (missing hours are present but empty).

    Columns: pm25 (cleaned and gap-filled), filled (True where we interpolated).
    `attrs` on the result carries the counts for the cleaning report.
    """
    pm25 = readings[readings["parameter"] == "pm25"]
    in_range = pm25["value"].between(rules["pm25_min"], rules["pm25_max"])
    # Instrument error codes (settings: cleaning.error_values), e.g. 985 = the sensor's ceiling
    error = pm25["value"].isin(rules.get("error_values", []))
    if rules.get("drop_zero_readings"):
        # Faulty sensors report exactly 0. Delhi's air is never that clean
        # (the cleanest 1% of real hours are still around 7 µg/m³).
        error |= pm25["value"] == 0
    in_range &= ~error
    if rules.get("drop_tainted_hours") and error.any():
        # A sensor that sent an error code during an hour can't be trusted for that hour
        hour = pd.to_datetime(pm25["datetime"]).dt.floor("h")
        in_range &= ~hour.isin(hour[error])
    if not in_range.any():
        return pd.DataFrame(columns=["pm25", "filled"])

    hourly = hourly_mean(pm25[in_range])
    # Put back every hour between the first and last reading, so a gap is a
    # visible empty row instead of a silently missing one.
    hourly = hourly.asfreq("h")

    measured = hourly.notna().sum()
    unstuck = remove_stuck_values(hourly, rules["stuck_sensor_hours"])
    filled = fill_short_gaps(unstuck, rules["max_gap_hours_to_fill"])

    out = pd.DataFrame({"pm25": filled, "filled": unstuck.isna() & filled.notna()})
    out.index.name = "datetime"
    out.attrs = {
        "readings_out_of_range": int((~in_range).sum()),
        "hours_measured": int(measured),
        "hours_stuck_removed": int(measured - unstuck.notna().sum()),
        "hours_filled": int(out["filled"].sum()),
    }
    return out


def daily_average(hourly: pd.DataFrame, rules: dict = RULES) -> pd.DataFrame:
    """Hourly table -> one row per calendar day (midnight to midnight, IST).

    A day's average is kept only if it has at least `min_valid_hours_per_day`
    hours (filled hours count). A day built from 5 afternoon readings would
    miss the night-time peak and look far cleaner than it was.

    Columns: pm25 (empty if the day isn't trusted), valid_hours.
    """
    by_day = hourly["pm25"].groupby(hourly.index.date)
    daily = pd.DataFrame({"pm25": by_day.mean(), "valid_hours": by_day.count()})
    daily.index = pd.to_datetime(daily.index)
    daily.index.name = "date"
    daily["pm25"] = daily["pm25"].where(daily["valid_hours"] >= rules["min_valid_hours_per_day"])
    return daily


def clean_station(station_key: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load one station's raw readings and return (hourly, daily) cleaned tables."""
    hourly = clean_hourly(load_station_readings(station_key))
    return hourly, daily_average(hourly)


def clean_all() -> pd.DataFrame:
    """Clean every active station and save two files to data/processed/:

      pm25_hourly.parquet : station, datetime, pm25, filled
      pm25_daily.parquet  : station, date, pm25, valid_hours

    Returns the cleaning report (one row per station).
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    hourly_frames, daily_frames, report = [], [], []
    for s in STATIONS:
        hourly, daily = clean_station(s["key"])
        if hourly.empty:
            continue
        hourly_frames.append(hourly.reset_index().assign(station=s["key"]))
        daily_frames.append(daily.reset_index().assign(station=s["key"]))
        report.append({
            "station": s["name"],
            **hourly.attrs,
            "good_days": int(daily["pm25"].notna().sum()),
            "days_too_few_hours": int(daily["pm25"].isna().sum()),
            "first_day": daily.index.min().date(),
            "last_day": daily.index.max().date(),
        })

    columns = ["station", "datetime", "pm25", "filled"]
    pd.concat(hourly_frames, ignore_index=True)[columns].to_parquet(
        PROCESSED_DIR / "pm25_hourly.parquet", index=False)
    columns = ["station", "date", "pm25", "valid_hours"]
    pd.concat(daily_frames, ignore_index=True)[columns].to_parquet(
        PROCESSED_DIR / "pm25_daily.parquet", index=False)
    return pd.DataFrame(report)
