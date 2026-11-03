"""Offline tests for the CAMS download plan and daily means. No internet needed."""

from datetime import date

import pandas as pd

from src.ingest.cams import year_windows
from src.process.cams import add_lead_days, daily_means


def test_year_windows_cover_every_day_once():
    windows = year_windows(date(2022, 8, 1), date(2024, 3, 5))
    assert windows == [
        (2022, date(2022, 8, 1), date(2022, 12, 31)),
        (2023, date(2023, 1, 1), date(2023, 12, 31)),
        (2024, date(2024, 1, 1), date(2024, 3, 5)),
    ]


def _hours(station, day, values):
    times = pd.date_range(day, periods=len(values), freq="h")
    return pd.DataFrame({"station": station, "time_ist": times, "pm2_5": values,
                         "pm10": [v * 2 if v is not None else None for v in values]})


def test_daily_mean_is_per_station_and_per_ist_day():
    hourly = pd.concat([
        _hours("ito", "2024-11-01", [100.0] * 24),
        _hours("ito", "2024-11-02", [200.0] * 24),
        _hours("dwarka", "2024-11-01", [50.0] * 24),
    ])
    daily = daily_means(hourly, min_hours=18).set_index(["station", "date"])
    assert daily.loc[("ito", pd.Timestamp("2024-11-01")), "cams_pm25"] == 100.0
    assert daily.loc[("ito", pd.Timestamp("2024-11-02")), "cams_pm25"] == 200.0
    assert daily.loc[("dwarka", pd.Timestamp("2024-11-01")), "cams_pm10"] == 100.0
    assert daily["hours"].eq(24).all()


def test_day_with_too_few_hours_becomes_nan():
    hourly = _hours("ito", "2024-11-01", [80.0] * 10 + [None] * 14)
    daily = daily_means(hourly, min_hours=18)
    assert daily["hours"].iloc[0] == 10
    assert pd.isna(daily["cams_pm25"].iloc[0])


def test_lead_days_count_days_after_issue():
    hourly = pd.concat([_hours("ito", d, [90.0] * 24)
                        for d in ["2026-11-04", "2026-11-05", "2026-11-07"]])
    hourly.insert(0, "issued_date", pd.Timestamp("2026-11-04"))
    daily = add_lead_days(daily_means(hourly, keys=["issued_date"], min_hours=18))
    assert daily["lead_days"].tolist() == [0, 1, 3]
