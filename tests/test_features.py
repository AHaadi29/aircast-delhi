"""Tests for the feature table, most importantly the no-leakage rule (guide 8.1).
All offline, on small hand-made tables."""

import numpy as np
import pandas as pd
import pytest

from src.features.build import (
    HISTORY_COLUMNS, build_features, calendar_features, daily_lag_features,
    daily_weather, fire_features, last24h_features, split_of,
)

DAYS = pd.date_range("2024-11-01", periods=20)
STATIONS = ["ito", "dwarka"]
FESTIVALS = pd.DataFrame({"date": ["2024-11-10"], "event": ["diwali"], "window_before": [2], "window_after": [2]})
PERIODS = pd.DataFrame({"start": ["2020-03-25"], "end": ["2020-05-31"], "event": ["covid_lockdown"]})


def _world(seed=0):
    """A small fake world: hourly + daily PM2.5, weather, fires and CAMS for 20 days."""
    rng = np.random.default_rng(seed)
    times = pd.date_range(DAYS[0], DAYS[-1] + pd.Timedelta(hours=23), freq="h", tz="Asia/Kolkata")
    hourly = pd.concat([pd.DataFrame({"station": s, "datetime": times,
                                      "pm25": rng.uniform(50, 300, len(times))}) for s in STATIONS])
    day = hourly["datetime"].dt.tz_localize(None).dt.normalize()
    daily = hourly.groupby(["station", day.rename("date")])["pm25"].mean().reset_index()
    weather = pd.DataFrame({"time_ist": times.tz_localize(None), "temperature_2m": rng.uniform(10, 25, len(times)),
                            "relative_humidity_2m": rng.uniform(40, 90, len(times)),
                            "precipitation": 0.0, "wind_speed_10m": rng.uniform(0, 15, len(times)),
                            "wind_direction_10m": rng.uniform(0, 360, len(times))})
    fires = pd.DataFrame({"date": DAYS, "fires": rng.integers(0, 2000, len(DAYS))})
    cams = pd.DataFrame([(s, d, rng.uniform(50, 200)) for s in STATIONS for d in DAYS],
                        columns=["station", "date", "cams_pm25"])
    return hourly, daily, weather, fires, cams


def _build(hourly, daily, weather, fires, cams):
    return build_features(hourly, daily, daily_weather(weather), fires, cams, FESTIVALS, PERIODS)


def test_no_leakage_changing_the_future_does_not_change_history_features():
    """The key test. Pick an issue date, then wreck every value from 6 AM that day
    onward. Features for that issue date (and earlier) must not change at all."""
    hourly, daily, weather, fires, cams = _world()
    issue = DAYS[10]
    before = _build(hourly, daily, weather, fires, cams)

    cutoff = pd.Timestamp(issue).tz_localize("Asia/Kolkata") + pd.Timedelta(hours=6)
    h2 = hourly.copy()
    h2.loc[h2["datetime"] >= cutoff, "pm25"] = 999.0
    d2 = daily.copy()
    d2.loc[d2["date"] >= issue, "pm25"] = 999.0      # today's daily mean isn't known at 6 AM either
    f2 = fires.copy()
    f2.loc[f2["date"] >= issue, "fires"] = 99_999
    after = _build(h2, d2, weather, f2, cams)

    key = ["station", "issue_date", "horizon"]
    a = before[before["issue_date"] <= issue].set_index(key)[HISTORY_COLUMNS]
    b = after[after["issue_date"] <= issue].set_index(key)[HISTORY_COLUMNS]
    pd.testing.assert_frame_equal(a.sort_index(), b.sort_index())

    # ...and the test has teeth: the target (the future) did change
    t_before = before.set_index(key).loc[("ito", issue, 1), "target"]
    t_after = after.set_index(key).loc[("ito", issue, 1), "target"]
    assert t_before != t_after


def test_last24h_window_is_6am_yesterday_to_6am_today():
    times = pd.date_range("2024-11-01 00:00", "2024-11-02 23:00", freq="h", tz="Asia/Kolkata")
    pm = np.where(times < pd.Timestamp("2024-11-01 06:00", tz="Asia/Kolkata"), 1000.0, 100.0)
    pm[times == pd.Timestamp("2024-11-02 05:00", tz="Asia/Kolkata")] = 200.0  # last hour known at 6 AM
    pm[times >= pd.Timestamp("2024-11-02 06:00", tz="Asia/Kolkata")] = 5000.0  # after 6 AM: unknown
    out = last24h_features(pd.DataFrame({"station": "ito", "datetime": times, "pm25": pm}), min_hours=16)
    row = out.set_index("issue_date").loc[pd.Timestamp("2024-11-02")]
    assert row["pm25_last24h"] == pytest.approx((23 * 100 + 200) / 24)
    assert row["pm25_max_last24h"] == 200.0


def test_too_few_hours_in_last24h_gives_nan():
    times = pd.date_range("2024-11-01 06:00", periods=10, freq="h", tz="Asia/Kolkata")
    out = last24h_features(pd.DataFrame({"station": "ito", "datetime": times, "pm25": 100.0}), min_hours=16)
    assert out["pm25_last24h"].isna().all()


def test_lags_count_calendar_days_even_when_a_day_is_missing():
    daily = pd.DataFrame({"station": "ito", "date": pd.to_datetime(["2024-11-01", "2024-11-03"]),
                          "pm25": [100.0, 300.0]})          # 2 Nov is missing
    out = daily_lag_features(daily, min_days=1).set_index("issue_date")
    assert out.loc["2024-11-04", "pm25_yesterday"] == 300.0
    assert pd.isna(out.loc["2024-11-04", "pm25_lag2"])       # 2 Nov: missing, not 1 Nov
    assert out.loc["2024-11-04", "pm25_lag3"] == 100.0


def test_fires_use_yesterday_not_today():
    fires = pd.DataFrame({"date": pd.date_range("2024-11-01", periods=4), "fires": [10, 20, 30, 40]})
    out = fire_features(fires).set_index("issue_date")
    assert out.loc["2024-11-04", "fires_last1d"] == 30       # 3 Nov, not 4 Nov
    assert out.loc["2024-11-04", "fires_last3d"] == 10 + 20 + 30


def test_wind_components_and_north_west_strength():
    def one_day(direction):
        return pd.DataFrame({"time_ist": pd.date_range("2024-11-01", periods=24, freq="h"),
                             "temperature_2m": 20.0, "relative_humidity_2m": 50, "precipitation": 0.0,
                             "wind_speed_10m": 10.0, "wind_direction_10m": direction})
    north = daily_weather(one_day(0)).iloc[0]                 # from the north: pushes south
    assert north["wind_u"] == pytest.approx(0, abs=1e-9)
    assert north["wind_v"] == pytest.approx(-10)
    assert daily_weather(one_day(315)).iloc[0]["nw_wind"] == pytest.approx(10)   # straight from NW
    assert daily_weather(one_day(135)).iloc[0]["nw_wind"] == 0                   # from SE: no smoke


def test_calendar_diwali_window_and_circular_months():
    dates = pd.Series(pd.to_datetime(["2024-11-07", "2024-11-08", "2024-11-12", "2024-11-13",
                                      "2024-12-31", "2025-01-01"]))
    cal = calendar_features(dates, FESTIVALS, PERIODS)
    assert cal["is_diwali_window"].tolist() == [0, 1, 1, 0, 0, 0]
    dec, jan = cal.iloc[4], cal.iloc[5]
    assert abs(dec["month_sin"] - jan["month_sin"]) < 0.6     # neighbours on the circle


def test_split_is_by_date_with_fixed_boundaries():
    dates = pd.Series(pd.to_datetime(["2024-09-30", "2024-10-01", "2025-09-30", "2025-10-01"]))
    assert split_of(dates).tolist() == ["train", "validation", "validation", "test"]


def test_target_is_the_daily_mean_horizon_days_later():
    hourly, daily, weather, fires, cams = _world()
    table = _build(hourly, daily, weather, fires, cams)
    row = table[(table["station"] == "ito") & (table["issue_date"] == DAYS[5]) & (table["horizon"] == 3)].iloc[0]
    expected = daily[(daily["station"] == "ito") & (daily["date"] == DAYS[8])]["pm25"].iloc[0]
    assert row["target_date"] == DAYS[8]
    assert row["target"] == pytest.approx(expected)
