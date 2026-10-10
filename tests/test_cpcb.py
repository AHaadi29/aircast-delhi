"""Offline tests for the CPCB loader and for joining the two sources.
No internet needed: we write a tiny fake CSV into a temporary folder."""

import pandas as pd

from src.config import STATIONS, get_city
from src.ingest import readings
from src.ingest.cpcb import read_cpcb_file

IST = "Asia/Kolkata"

FAKE_CSV = """Station ID,State,City,Station Name,Timestamp,PM2.5 (µg/m³),PM10 (µg/m³),NO (µg/m³)
site_117,Delhi,Delhi,"ITO, Delhi - CPCB",2024-01-01T00:00:00.000000+0000,145.0,194.0,15.5
site_117,Delhi,Delhi,"ITO, Delhi - CPCB",2024-01-01T00:15:00.000000+0000,143.0,,14.7
site_117,Delhi,Delhi,"ITO, Delhi - CPCB",2024-01-01T00:30:00.000000+0000,,,
"""


def _fake_file(tmp_path):
    path = tmp_path / "ito_2024-25.csv"
    path.write_text(FAKE_CSV, encoding="utf-8")
    return path


def test_timestamp_is_read_as_ist_not_utc(tmp_path):
    df = read_cpcb_file(_fake_file(tmp_path))
    first = df["datetime"].min()
    # The file says "+0000" but midnight in the file means midnight in Delhi.
    assert first == pd.Timestamp("2024-01-01 00:00", tz=IST)
    assert str(df["datetime"].dt.tz) == IST


def test_keeps_only_pm_columns_and_drops_blanks(tmp_path):
    df = read_cpcb_file(_fake_file(tmp_path))
    assert set(df["parameter"]) == {"pm25", "pm10"}           # NO is ignored
    assert len(df) == 3                                       # 2 x PM2.5 + 1 x PM10
    assert df[df["parameter"] == "pm25"]["value"].tolist() == [145.0, 143.0]
    assert (df["location"] == "ITO, Delhi - CPCB").all()


def _save(root, source, year, times, values):
    folder = root / source / "ito"
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "datetime": pd.to_datetime(times).tz_localize(IST),
        "parameter": "pm25",
        "value": values,
    }).to_parquet(folder / f"{year}.parquet", index=False)


def test_join_drops_duplicate_moments_and_prefers_openaq(tmp_path, monkeypatch):
    monkeypatch.setattr(readings, "RAW_DIR", tmp_path)
    _save(tmp_path, "cpcb", 2024, ["2024-12-31 23:45"], [80.0])
    _save(tmp_path, "cpcb", 2025, ["2025-03-01 10:00", "2025-03-01 10:15"], [50.0, 60.0])
    _save(tmp_path, "openaq", 2025, ["2025-03-01 10:15", "2025-03-01 10:30"], [61.0, 70.0])

    df = readings.load_station_readings("ito")

    assert len(df) == 4                                       # 5 readings, 1 shared moment
    assert df["datetime"].is_monotonic_increasing
    shared = df[df["datetime"] == pd.Timestamp("2025-03-01 10:15", tz=IST)].iloc[0]
    assert (shared["value"], shared["source"]) == (61.0, "openaq")
    assert df["source"].tolist() == ["cpcb", "cpcb", "openaq", "openaq"]


def test_join_returns_empty_table_for_unknown_station(tmp_path, monkeypatch):
    monkeypatch.setattr(readings, "RAW_DIR", tmp_path)
    assert readings.load_station_readings("nowhere").empty


def test_stations_with_a_cpcb_file_belong_to_a_city_with_a_dataset():
    for s in STATIONS:
        if s.get("opencity_resource"):
            assert get_city(s["city"]).get("opencity_dataset"), s["key"]
