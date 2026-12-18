"""
Build the feature table: one row per (station, issue date, horizon).

Where this sits in the architecture: box 3, FEATURES (guide Section 8).
Each row is "a forecast issued at 6 AM IST on `issue_date`, for `target_date` =
issue_date + horizon days, at one station". The model reads the feature columns
and tries to guess `target` (the target day's average PM2.5).

THE RULE (guide 8.1): a feature may only use what is known at 6 AM on issue_date.
  - pollution history and fires: only data from before 6 AM on issue_date
  - weather, calendar, CAMS: about the TARGET day. In real use these come from
    forecasts that exist at 6 AM. In training we use the actual weather and
    Open-Meteo's CAMS history, which are a bit better than real forecasts
    (guide 10.5 and the CAMS run notes). Live accuracy will be slightly lower.
tests/test_features.py checks the rule by changing the future and confirming
the history features don't move.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ACTIVE_CITIES, CALENDAR_DIR, CITY_OF, FEATURES_DIR, FIRE_CITIES, PROCESSED_DIR, RAW_DIR, SETTINGS

ISSUE_HOUR = SETTINGS["issue_hour"]
HORIZONS = SETTINGS["horizons"]
FEAT = SETTINGS["features"]

# Columns that are allowed to describe the target day (they come from forecasts)
TARGET_DAY_COLUMNS = [
    "wind_speed_mean", "wind_speed_min", "wind_u", "wind_v", "nw_wind",
    "temp_mean", "temp_range", "humidity_mean", "rain_total",
    "day_of_week", "is_weekend", "month_sin", "month_cos", "doy_sin", "doy_cos",
    "is_diwali_window", "is_festival", "is_lockdown", "cams_pm25",
]
# Columns that must only use the past (before 6 AM on issue_date)
HISTORY_COLUMNS = [
    "pm25_last24h", "pm25_max_last24h", "pm25_yesterday", "pm25_lag2", "pm25_lag3",
    "pm25_roll7", "pm25_trend", "fires_last1d", "fires_last3d",
]


# ---------------------------------------------------------------- A. pollution history

def last24h_features(hourly: pd.DataFrame, min_hours: int = FEAT["min_hours_last24h"]) -> pd.DataFrame:
    """Mean and max of the 24 hourly values before 6 AM on each issue date.

    Trick: shift every timestamp back 6 hours. Then "06:00 yesterday to 05:59 today"
    becomes one calendar day (yesterday), so a plain group-by-day gives the window.
    An hour labelled 05:00 covers 05:00-05:59, so it's known by 6 AM.
    """
    df = hourly.dropna(subset=["pm25"])
    times = df["datetime"].dt.tz_localize(None) if df["datetime"].dt.tz else df["datetime"]
    window_day = (times - pd.Timedelta(hours=ISSUE_HOUR)).dt.normalize()
    grouped = df.groupby([df["station"], window_day.rename("window_day")])["pm25"]
    out = grouped.agg(pm25_last24h="mean", pm25_max_last24h="max", hours="count").reset_index()
    out.loc[out["hours"] < min_hours, ["pm25_last24h", "pm25_max_last24h"]] = np.nan
    out["issue_date"] = out["window_day"] + pd.Timedelta(days=1)
    return out[["station", "issue_date", "pm25_last24h", "pm25_max_last24h"]]


def daily_lag_features(daily: pd.DataFrame, min_days: int = FEAT["min_days_roll7"]) -> pd.DataFrame:
    """Yesterday, 2 and 3 days ago, the 7-day average and the trend, per issue date.

    Uses a complete date grid per station, so "shift by 1" always means "1 day
    earlier" even when some days are missing.
    """
    wide = daily.pivot(index="date", columns="station", values="pm25")
    wide = wide.reindex(pd.date_range(wide.index.min(), wide.index.max() + pd.Timedelta(days=1)))
    parts = {
        "pm25_yesterday": wide.shift(1),
        "pm25_lag2": wide.shift(2),
        "pm25_lag3": wide.shift(3),
        "pm25_roll7": wide.shift(1).rolling(7, min_periods=min_days).mean(),
    }
    long = pd.concat({name: frame.stack(future_stack=True) for name, frame in parts.items()}, axis=1)
    long.index.names = ["issue_date", "station"]
    long = long.reset_index()
    long["pm25_trend"] = long["pm25_yesterday"] - long["pm25_lag2"]
    return long


def target_table(daily: pd.DataFrame) -> pd.DataFrame:
    return daily[["station", "date", "pm25"]].rename(columns={"date": "target_date", "pm25": "target"})


# ---------------------------------------------------------------- B. weather (target day)

def daily_weather(weather: pd.DataFrame) -> pd.DataFrame:
    """Hourly city weather -> one row per day (per city, if there is a `city` column).

    Wind direction is an angle (359 and 1 are both "from the north"), so we turn
    speed + direction into u (east-west push) and v (north-south push) per hour
    and then average those (guide 8.4).
    """
    w = weather.copy()
    rad = np.deg2rad(w["wind_direction_10m"])
    w["u"] = -w["wind_speed_10m"] * np.sin(rad)
    w["v"] = -w["wind_speed_10m"] * np.cos(rad)
    keys = [w["time_ist"].dt.normalize().rename("date")]
    if "city" in w.columns:
        keys = [w["city"]] + keys
    g = w.groupby(keys)
    out = pd.DataFrame({
        "wind_speed_mean": g["wind_speed_10m"].mean(),
        "wind_speed_min": g["wind_speed_10m"].min(),
        "wind_u": g["u"].mean(),
        "wind_v": g["v"].mean(),
        "temp_mean": g["temperature_2m"].mean(),
        "temp_range": g["temperature_2m"].max() - g["temperature_2m"].min(),
        "humidity_mean": g["relative_humidity_2m"].mean(),
        "rain_total": g["precipitation"].sum(),
    })
    # How strongly the wind blows FROM the north-west (towards the south-east): the
    # direction that carries Punjab/Haryana smoke to Delhi. 0 if it blows the other way.
    out["nw_wind"] = ((out["wind_u"] - out["wind_v"]) / np.sqrt(2)).clip(lower=0)
    return out.reset_index()


# ---------------------------------------------------------------- C. fires (history)

def fire_features(fires: pd.DataFrame) -> pd.DataFrame:
    """Fire counts known at 6 AM: yesterday, and the 3 days before today.
    Today's own fires are not used: at 6 AM the day has barely started."""
    s = fires.set_index("date")["fires"].astype(float)
    s = s.reindex(pd.date_range(s.index.min(), s.index.max() + pd.Timedelta(days=1)))
    out = pd.DataFrame({
        "fires_last1d": s.shift(1),
        "fires_last3d": s.shift(1).rolling(3, min_periods=3).sum(),
    })
    out.index.name = "issue_date"
    return out.reset_index()


# ---------------------------------------------------------------- D. calendar (target day)

def calendar_features(dates: pd.Series, festivals: pd.DataFrame, periods: pd.DataFrame) -> pd.DataFrame:
    """Calendar clues for each target date. Month and day-of-year go on a circle
    (sin/cos) so December sits next to January (guide 8.4)."""
    d = pd.DatetimeIndex(dates)
    out = pd.DataFrame({"target_date": d})
    out["day_of_week"] = d.dayofweek
    out["is_weekend"] = (d.dayofweek >= 5).astype(int)
    out["month_sin"] = np.sin(2 * np.pi * d.month / 12)
    out["month_cos"] = np.cos(2 * np.pi * d.month / 12)
    out["doy_sin"] = np.sin(2 * np.pi * d.dayofyear / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * d.dayofyear / 365.25)

    def in_windows(rows: pd.DataFrame) -> np.ndarray:
        hit = np.zeros(len(d), dtype=bool)
        for r in rows.itertuples():
            day = pd.Timestamp(r.date)
            hit |= (d >= day - pd.Timedelta(days=r.window_before)) & (d <= day + pd.Timedelta(days=r.window_after))
        return hit.astype(int)

    out["is_diwali_window"] = in_windows(festivals[festivals["event"] == "diwali"])
    out["is_festival"] = in_windows(festivals[festivals["event"] != "diwali"])
    lockdown = np.zeros(len(d), dtype=bool)
    for r in periods.itertuples():
        lockdown |= (d >= pd.Timestamp(r.start)) & (d <= pd.Timestamp(r.end))
    out["is_lockdown"] = lockdown.astype(int)
    return out


# ---------------------------------------------------------------- putting it together

def split_of(target_dates: pd.Series) -> pd.Series:
    """train / validation / test by target date (guide 10.1). Never random."""
    s = SETTINGS["splits"]
    return pd.Series(
        np.select(
            [target_dates <= pd.Timestamp(s["train_end"]), target_dates <= pd.Timestamp(s["validation_end"])],
            ["train", "validation"], default="test"),
        index=target_dates.index)


def build_features(hourly, daily, weather_daily, fires, cams, festivals, periods) -> pd.DataFrame:
    """Join every source into the long feature table. Pure function: no files touched,
    so tests can feed it small hand-made tables."""
    daily = daily.assign(date=pd.to_datetime(daily["date"]).astype("datetime64[ns]"),
                         station=daily["station"].astype(str))
    hourly = hourly.assign(station=hourly["station"].astype(str))

    base = daily_lag_features(daily).merge(last24h_features(hourly), on=["station", "issue_date"], how="outer")
    rows = pd.concat([base.assign(horizon=h) for h in HORIZONS], ignore_index=True)
    rows["target_date"] = rows["issue_date"] + pd.to_timedelta(rows["horizon"], unit="D")

    rows = rows.merge(target_table(daily), on=["station", "target_date"], how="left")
    rows = rows.merge(fire_features(fires.assign(date=pd.to_datetime(fires["date"]).astype("datetime64[ns]"))),
                      on="issue_date", how="left")
    rows["issue_date"] = rows["issue_date"].astype("datetime64[ns]")
    rows["target_date"] = rows["target_date"].astype("datetime64[ns]")
    rows["city"] = rows["station"].map(CITY_OF).fillna(ACTIVE_CITIES[0])
    # Crop-fire smoke only reaches some cities (stations.yaml: crop_fire_smoke). Elsewhere
    # the fire counts are left empty rather than teaching the model to ignore them.
    no_smoke = ~rows["city"].isin(FIRE_CITIES)
    rows.loc[no_smoke, ["fires_last1d", "fires_last3d"]] = np.nan
    wd = weather_daily.assign(date=weather_daily["date"].astype("datetime64[ns]")).rename(columns={"date": "target_date"})
    weather_keys = ["city", "target_date"] if "city" in wd.columns else ["target_date"]
    rows = rows.merge(wd, on=weather_keys, how="left")
    rows["fires_x_nw_wind"] = rows["fires_last1d"] * rows["nw_wind"]

    cal = calendar_features(rows["target_date"].drop_duplicates(), festivals, periods)
    rows = rows.merge(cal, on="target_date", how="left")
    c = cams[["station", "date", "cams_pm25"]].assign(
        date=pd.to_datetime(cams["date"]).astype("datetime64[ns]"), station=cams["station"].astype(str))
    rows = rows.merge(c.rename(columns={"date": "target_date"}), on=["station", "target_date"], how="left")

    rows["split"] = split_of(rows["target_date"])
    first = ["city", "station", "issue_date", "horizon", "target_date", "split", "target"]
    return rows[first + [c for c in rows.columns if c not in first]].sort_values(
        ["horizon", "station", "issue_date"]).reset_index(drop=True)


def load_weather_daily(cities=None) -> pd.DataFrame:
    """Daily weather for each city (default: the active ones), with a `city` column."""
    parts = []
    for city in cities or ACTIVE_CITIES:
        files = sorted((RAW_DIR / "weather" / city).glob("weather_*.parquet"))
        parts += [pd.read_parquet(f).assign(city=city) for f in files]
    return daily_weather(pd.concat(parts, ignore_index=True))


def build_feature_table() -> pd.DataFrame:
    """Load every processed table, build features, keep rows that have a target,
    and save data/features/features.parquet."""
    table = build_features(
        hourly=pd.read_parquet(PROCESSED_DIR / "pm25_hourly.parquet"),
        daily=pd.read_parquet(PROCESSED_DIR / "pm25_daily.parquet"),
        weather_daily=load_weather_daily(),
        fires=pd.read_parquet(PROCESSED_DIR / "fires_daily.parquet"),
        cams=pd.read_parquet(PROCESSED_DIR / "cams_daily.parquet"),
        festivals=pd.read_csv(CALENDAR_DIR / "festivals.csv"),
        periods=pd.read_csv(CALENDAR_DIR / "special_periods.csv"),
    )
    table = table.dropna(subset=["target"]).reset_index(drop=True)  # can't learn without the answer
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_parquet(FEATURES_DIR / "features.parquet", index=False)
    return table
