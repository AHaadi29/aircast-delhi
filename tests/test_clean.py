"""Tests for the cleaning rules in src/process/clean.py.
No files or internet needed: each test builds a tiny series by hand."""

import numpy as np
import pandas as pd
import pytest

from src.process.clean import clean_hourly, daily_average, fill_short_gaps, remove_stuck_values

IST = "Asia/Kolkata"
RULES = {"pm25_min": 0, "pm25_max": 1000, "max_gap_hours_to_fill": 3,
         "min_valid_hours_per_day": 16, "stuck_sensor_hours": 12}


def _hours(values, start="2025-01-01 00:00"):
    index = pd.date_range(start, periods=len(values), freq="h", tz=IST)
    return pd.Series(values, index=index, dtype="float64")


def _readings(series):
    return pd.DataFrame({"datetime": series.index, "parameter": "pm25", "value": series.values})


def test_stuck_run_of_12_is_removed_but_11_is_kept():
    values = [50.0] * 12 + [60.0] + [70.0] * 11 + [80.0]
    cleaned = remove_stuck_values(_hours(values), min_hours=12)
    assert cleaned.iloc[:12].isna().all()           # 12 identical hours: frozen sensor
    assert cleaned.iloc[12:].notna().all()          # 11 identical hours: still believable


def test_missing_hours_are_not_treated_as_a_stuck_run():
    cleaned = remove_stuck_values(_hours([np.nan] * 20 + [50.0]), min_hours=12)
    assert cleaned.iloc[-1] == 50.0


def test_gap_of_3_hours_is_filled_with_a_straight_line():
    filled = fill_short_gaps(_hours([80, np.nan, np.nan, np.nan, 120]), max_gap_hours=3)
    assert filled.tolist() == [80, 90, 100, 110, 120]


def test_gap_of_4_hours_is_left_completely_empty():
    filled = fill_short_gaps(_hours([80, np.nan, np.nan, np.nan, np.nan, 130]), max_gap_hours=3)
    assert filled.isna().sum() == 4                 # not even partly filled


def test_gaps_at_the_edges_are_not_filled():
    filled = fill_short_gaps(_hours([np.nan, 80, 90, np.nan]), max_gap_hours=3)
    assert np.isnan(filled.iloc[0]) and np.isnan(filled.iloc[-1])


def test_clean_hourly_drops_impossible_values_and_averages_to_hours():
    index = pd.date_range("2025-01-01 00:00", periods=8, freq="15min", tz=IST)
    raw = pd.Series([100, 110, -5, 2000, 40, 60, 40, 60], index=index, dtype="float64")
    hourly = clean_hourly(_readings(raw), RULES)
    assert hourly["pm25"].tolist() == [105.0, 50.0]   # -5 and 2000 ignored
    assert hourly.attrs["readings_out_of_range"] == 2


def test_clean_hourly_keeps_a_row_for_every_hour_and_flags_filled_ones():
    raw = _hours([10, 20, np.nan, 40] + [np.nan] * 6 + [50]).dropna()
    hourly = clean_hourly(_readings(raw), RULES)
    assert len(hourly) == 11                          # no hole in the timeline
    assert hourly["pm25"].iloc[2] == 30 and bool(hourly["filled"].iloc[2])
    assert hourly["pm25"].iloc[4:10].isna().all()     # the 6-hour gap stays empty
    assert hourly.attrs["hours_filled"] == 1


def test_clean_hourly_ignores_other_pollutants():
    raw = _readings(_hours([10, 20]))
    pm10 = raw.assign(parameter="pm10", value=500.0)
    hourly = clean_hourly(pd.concat([raw, pm10]), RULES)
    assert hourly["pm25"].tolist() == [10, 20]


def test_day_needs_16_valid_hours_to_get_an_average():
    values = list(range(1, 17)) + [np.nan] * 8        # day 1: 16 hours -> trusted
    values += list(range(1, 16)) + [np.nan] * 9       # day 2: 15 hours -> not trusted
    daily = daily_average(pd.DataFrame({"pm25": _hours(values)}), RULES)
    assert daily["pm25"].iloc[0] == 8.5
    assert np.isnan(daily["pm25"].iloc[1])
    assert daily["valid_hours"].tolist() == [16, 15]


def test_days_run_midnight_to_midnight_in_ist():
    # 24 hours starting 18:30 UTC = exactly one IST calendar day (00:00-23:00)
    index = pd.date_range("2024-12-31 18:30", periods=24, freq="h", tz="UTC").tz_convert(IST)
    daily = daily_average(pd.DataFrame({"pm25": pd.Series(100.0, index=index)}), RULES)
    assert len(daily) == 1 and daily.index[0] == pd.Timestamp("2025-01-01")


def test_exact_zero_is_treated_as_a_sensor_fault_when_the_rule_is_on():
    raw = _readings(_hours([0, 40, 0, 60]))
    on = clean_hourly(raw, {**RULES, "drop_zero_readings": True})
    assert on["pm25"].tolist() == [40.0, 50.0, 60.0]  # leading 0 gone, middle 0 filled
    off = clean_hourly(raw, RULES)
    assert off["pm25"].tolist() == [0, 40, 0, 60]


def test_error_codes_and_tainted_hours_are_dropped():
    """Mumbai's sensors send 985 (their ceiling) when faulty, often flipping 0 <-> 985
    within one hour. Every reading in such an hour is dropped, not only the codes."""
    t = pd.date_range("2025-10-01 00:00", periods=12, freq="15min", tz="Asia/Kolkata")
    values = [40.0, 42.0, 41.0, 43.0,      # 00:00 hour: fine
              985.0, 0.0, 650.0, 985.0,    # 01:00 hour: flapping, 650 is not real either
              44.0, 999.99, 45.0, 46.0]    # 02:00 hour: one error code taints the hour
    readings = pd.DataFrame({"datetime": t, "parameter": "pm25", "value": values})
    rules = {**RULES, "error_values": [985, 999.99], "drop_zero_readings": True,
             "drop_tainted_hours": True, "max_gap_hours_to_fill": 0}
    out = clean_hourly(readings, rules)
    assert out.loc[t[0], "pm25"] == pytest.approx(41.5)
    assert out["pm25"].dropna().size == 1
