"""Offline tests for the station-matching logic in src/ingest/openaq.py.
No internet needed: we build a fake list of OpenAQ locations."""

import pandas as pd
import pytest

from src.ingest.openaq import _name_matches, haversine_km, hourly_mean, match_station
from scripts.find_openaq_stations import set_openaq_id


def test_haversine_known_distance():
    # Delhi centre to Anand Vihar is roughly 11 km
    assert haversine_km(28.61, 77.21, 28.647, 77.316) == pytest.approx(11.1, abs=0.5)
    assert haversine_km(28.61, 77.21, 28.61, 77.21) == 0


@pytest.mark.parametrize("ours, theirs, expected", [
    ("Anand Vihar", "Anand Vihar, New Delhi - DPCC", True),
    ("R.K. Puram", "R K Puram, New Delhi - DPCC", True),    # different spacing
    ("R.K. Puram", "RK Puram, Delhi - DPCC", True),
    ("ITO", "Monitoring station Delhi", False),              # no substring false-positives
    ("ITO", "ITO, New Delhi - CPCB", True),
    ("Lodhi Road", None, False),
])
def test_name_matching(ours, theirs, expected):
    assert _name_matches(ours, theirs) is expected


def _candidates():
    return pd.DataFrame({
        "openaq_id": [1, 2, 3, 4],
        "name": ["Anand Vihar - DPCC", "Anand Vihar (old)", "Some Other Place", "Far Away Anand Vihar"],
        "lat": [28.6470, 28.6475, 28.6460, 28.9000],
        "lon": [77.3160, 77.3165, 77.3150, 77.6000],
        "first_utc": pd.to_datetime(["2017-01-01", "2015-01-01", "2010-01-01", "2010-01-01"], utc=True),
        "last_utc": pd.to_datetime(["2026-10-01", "2018-01-01", "2026-10-01", "2026-10-01"], utc=True),
    })


def test_match_prefers_live_station_over_dead_duplicate_and_ignores_far_ones():
    station = {"name": "Anand Vihar", "lat": 28.647, "lon": 77.316}
    best = match_station(station, _candidates())
    # ids 1 and 2 match by name; 2 started earlier but stopped reporting in 2018
    # (the real "Okhla Phase-2" case); id 4 is >30 km away
    assert best["openaq_id"] == 1


def test_match_prefers_longest_history_among_live_stations():
    c = _candidates()
    c.loc[c["openaq_id"] == 2, "last_utc"] = pd.Timestamp("2026-09-28", tz="UTC")
    station = {"name": "Anand Vihar", "lat": 28.647, "lon": 77.316}
    # now both are still reporting, so the one that started earlier wins
    assert match_station(station, c)["openaq_id"] == 2


def test_match_falls_back_to_dead_station_if_it_is_the_only_one():
    c = _candidates()[lambda d: d["openaq_id"] != 1]
    station = {"name": "Anand Vihar", "lat": 28.647, "lon": 77.316}
    assert match_station(station, c)["openaq_id"] == 2


def test_no_match_when_nothing_is_close():
    station = {"name": "Dwarka", "lat": 28.571, "lon": 77.072}
    assert match_station(station, _candidates()) is None


def test_hourly_mean_averages_15_minute_readings_and_drops_empty_hours():
    times = pd.to_datetime(["2025-02-19 01:00", "2025-02-19 01:15", "2025-02-19 01:30", "2025-02-19 01:45",
                            "2025-02-19 03:00"]).tz_localize("Asia/Kolkata")
    readings = pd.DataFrame({"datetime": times, "value": [80, 90, 100, 110, 50]})
    hourly = hourly_mean(readings)
    # 4 readings in the 1 o'clock hour -> 1 value; nothing at 2 o'clock -> no row
    assert list(hourly.values) == [95, 50]
    assert [t.hour for t in hourly.index] == [1, 3]


def test_set_openaq_id_only_changes_one_station_and_keeps_comments():
    text = (
        "stations:\n"
        "  - key: a\n    name: A\n    openaq_id: null   # comment\n"
        "  - key: b\n    name: B\n    openaq_id: null\n"
    )
    new = set_openaq_id(text, "b", 42)
    assert "openaq_id: 42" in new
    assert new.count("openaq_id: null") == 1          # station a untouched
    assert "# comment" in new
