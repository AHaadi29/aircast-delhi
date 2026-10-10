"""Offline tests for the fire download plan and the daily fire counts.
No internet or API key needed."""

from datetime import date

import pandas as pd

from src.ingest.firms import SATELLITES, request_windows
from src.process.fires import daily_fire_counts, hotspot_time_ist

ARCHIVE_SOURCE, RECENT_SOURCE = SATELLITES["snpp"]


def test_windows_cover_every_day_once_in_chunks_of_at_most_5():
    windows = request_windows(date(2024, 1, 1), date(2024, 1, 12), archive_end=date(2026, 6, 30))
    assert windows == [
        (ARCHIVE_SOURCE, date(2024, 1, 1), 5),
        (ARCHIVE_SOURCE, date(2024, 1, 6), 5),
        (ARCHIVE_SOURCE, date(2024, 1, 11), 2),
    ]


def test_windows_switch_to_recent_source_where_the_archive_ends():
    windows = request_windows(date(2026, 6, 28), date(2026, 7, 4), archive_end=date(2026, 6, 30))
    assert windows == [
        (ARCHIVE_SOURCE, date(2026, 6, 28), 3),     # cut short at the archive's last day
        (RECENT_SOURCE, date(2026, 7, 1), 4),
    ]
    assert sum(days for _, _, days in windows) == 7


def _hotspots(rows):
    return pd.DataFrame(rows, columns=["acq_date", "acq_time", "confidence", "frp"])


def test_night_pass_belongs_to_the_next_day_in_india():
    # 20:15 UTC on 1 Nov is 01:45 IST on 2 Nov
    when = hotspot_time_ist(_hotspots([("2024-11-01", "2015", "n", 5.0)]))
    assert when.iloc[0] == pd.Timestamp("2024-11-02 01:45", tz="Asia/Kolkata")


def test_acq_time_without_leading_zeros_is_still_read_correctly():
    # FIRMS writes 00:42 UTC as "42"
    when = hotspot_time_ist(_hotspots([("2024-11-01", "42", "n", 5.0)]))
    assert when.iloc[0] == pd.Timestamp("2024-11-01 06:12", tz="Asia/Kolkata")


def test_daily_counts_skip_low_confidence_and_include_quiet_days_as_zero():
    daily = daily_fire_counts(_hotspots([
        ("2024-11-01", "0800", "n", 10.0),
        ("2024-11-01", "0800", "h", 30.0),
        ("2024-11-01", "0800", "l", 99.0),      # low confidence: not counted
        ("2024-11-03", "0800", "l", 1.0),       # only a low one: the day counts as 0
        ("2024-11-04", "0800", "n", 2.0),
    ]))
    assert daily["fires"].tolist() == [2, 0, 0, 1]      # 1, 2, 3, 4 Nov
    assert daily["frp"].tolist() == [40.0, 0.0, 0.0, 2.0]
    assert daily.index[0] == pd.Timestamp("2024-11-01")


def test_windows_use_the_sources_of_the_satellite_asked_for():
    windows = request_windows(date(2026, 6, 30), date(2026, 7, 1), date(2026, 6, 30), SATELLITES["noaa20"])
    assert [source for source, _, _ in windows] == ["VIIRS_NOAA20_SP", "VIIRS_NOAA20_NRT"]


def test_an_outage_on_one_satellite_does_not_become_a_day_with_no_fires():
    hotspots = _hotspots([
        ("2026-05-01", "0800", "n", 10.0),      # both satellites working
        ("2026-05-01", "0800", "n", 10.0),
        ("2026-05-02", "0800", "n", 10.0),      # day 2: only noaa20 reports
        ("2026-05-02", "0800", "n", 10.0),
        ("2026-05-02", "0800", "n", 10.0),
    ]).assign(satellite=["snpp", "noaa20", "noaa20", "noaa20", "noaa20"])
    daily = daily_fire_counts(hotspots)
    assert daily["fires"].tolist() == [1, 3]            # not [1, 0] and not the sum
    assert daily["fires_snpp"].tolist() == [1, 0]
    assert daily["fires_noaa20"].tolist() == [1, 3]
    assert daily["frp"].tolist() == [10.0, 30.0]
