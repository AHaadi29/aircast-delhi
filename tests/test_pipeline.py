"""Offline tests for the daily pipeline: no API calls, small fake data and models."""

import numpy as np
import pandas as pd
import pytest

from src.features.build import HISTORY_COLUMNS, daily_weather
from src.ingest.openaq import measurements_to_frame
from src.models.train import FEATURES, fit_lightgbm_fixed
from src.models import quantile as qm
from src.pipeline import daily as daily_job
from src.pipeline import forecast, live_data, store

TZ = "Asia/Kolkata"
ISSUE = pd.Timestamp("2026-11-07")
STATIONS = ["ito", "dwarka"]
FESTIVALS = pd.DataFrame({"date": ["2026-11-08"], "event": ["diwali"], "window_before": [2], "window_after": [2]})
PERIODS = pd.DataFrame({"start": ["2020-03-25"], "end": ["2020-05-31"], "event": ["covid_lockdown"]})


def _raw(seed=0, spike_after_cutoff=False):
    """15-minute readings for 10 days before 6 AM on ISSUE (plus a few hours after)."""
    rng = np.random.default_rng(seed)
    end = live_data.issue_moment(ISSUE) + pd.Timedelta(hours=4)
    times = pd.date_range(end - pd.Timedelta(days=10), end, freq="15min")
    out = {}
    for s in STATIONS:
        v = rng.uniform(80, 250, len(times))
        if spike_after_cutoff:
            v = np.where(times >= live_data.issue_moment(ISSUE), 900.0, v)
        out[s] = pd.DataFrame({"datetime": times, "parameter": "pm25", "value": v})
    return out


def _data(raw=None):
    hourly, daily = live_data.clean_recent(raw or _raw(), ISSUE)
    times = pd.date_range(ISSUE, periods=4 * 24, freq="h")
    weather = pd.DataFrame({"time_ist": times, "temperature_2m": 18.0, "relative_humidity_2m": 60.0,
                            "precipitation": 0.0, "wind_speed_10m": 4.0, "wind_direction_10m": 315.0})
    fires = pd.DataFrame({"date": pd.date_range(ISSUE - pd.Timedelta(days=4), periods=4), "fires": [100, 200, 300, 400]})
    cams = pd.DataFrame([{"station": s, "date": ISSUE + pd.Timedelta(days=d), "cams_pm25": 120.0}
                         for s in STATIONS for d in range(4)])
    return {"hourly": hourly, "daily": daily, "weather_daily": daily_weather(weather), "fires": fires,
            "cams": cams, "festivals": FESTIVALS, "periods": PERIODS, "notes": []}


def _models():
    rng = np.random.default_rng(1)
    n = 400
    t = pd.DataFrame({c: rng.normal(size=n) for c in FEATURES if c != "station"})
    t["station"] = rng.choice(STATIONS, size=n)
    t["pm25_last24h"] = rng.uniform(20, 300, n)
    t["target"] = t["pm25_last24h"] * np.exp(rng.normal(0, 0.2, n))
    p = {"min_data_in_leaf": 10}
    m = {"lightgbm": fit_lightgbm_fixed(t, p, 30), "low": qm.fit_quantile_fixed(t, p, 0.1, 30),
         "high": qm.fit_quantile_fixed(t, p, 0.9, 30)}
    return {h: m for h in (1, 2, 3)}


META = {"model_version": "test", "horizons": {f"d{h}": {"margin_log": 0.1} for h in (1, 2, 3)}}


def test_api_readings_use_period_end_in_ist():
    r = [{"value": 50.0, "parameter": {"name": "pm25"},
          "period": {"datetimeFrom": {"utc": "2026-11-07T00:15:00Z"}, "datetimeTo": {"utc": "2026-11-07T00:30:00Z"}}}]
    df = measurements_to_frame(r)
    assert df["datetime"].iloc[0] == pd.Timestamp("2026-11-07 06:00", tz=TZ)
    assert measurements_to_frame([]).empty


def test_recent_cleaning_drops_hours_after_6am_and_partial_days():
    hourly, daily = live_data.clean_recent(_raw(), ISSUE)
    assert hourly["datetime"].max() < live_data.issue_moment(ISSUE)
    assert daily["date"].max() == ISSUE - pd.Timedelta(days=1)          # today is not a day yet
    assert daily["date"].min() == ISSUE - pd.Timedelta(days=9)          # first, partial day dropped
    assert daily["pm25"].notna().all()


def test_live_rows_ignore_readings_after_6am():
    a = forecast.feature_rows(ISSUE, _data(_raw()))
    b = forecast.feature_rows(ISSUE, _data(_raw(spike_after_cutoff=True)))
    assert len(a) == len(STATIONS) * 3
    assert set(a["horizon"]) == {1, 2, 3}
    assert (a["issue_date"] == ISSUE).all()
    pd.testing.assert_frame_equal(a[HISTORY_COLUMNS], b[HISTORY_COLUMNS])
    assert a[["pm25_last24h", "pm25_yesterday", "pm25_roll7", "fires_last1d", "cams_pm25"]].notna().all().all()
    assert (a.loc[a["horizon"] == 1, "is_diwali_window"] == 1).all()


def test_live_rows_exist_even_when_yesterday_is_missing_everywhere():
    d = _data()
    d["daily"] = d["daily"][d["daily"]["date"] < ISSUE - pd.Timedelta(days=1)]
    rows = forecast.feature_rows(ISSUE, d)
    assert len(rows) == len(STATIONS) * 3
    assert rows["pm25_yesterday"].isna().all()


def test_calibration_uses_live_misses_only_when_there_are_enough():
    assert forecast.calibration_margin(None, 1, ISSUE, 0.1) == (0.1, "retrain-time")
    rng = np.random.default_rng(0)
    dates = pd.date_range(ISSUE - pd.Timedelta(days=60), ISSUE - pd.Timedelta(days=1))
    actual = np.exp(rng.normal(5, 0.3, len(dates)))
    v = pd.DataFrame({"horizon": 1, "target_date": dates, "actual": actual,
                      "lo_log": np.log1p(actual) - 1, "hi_log": np.log1p(actual) + 1})   # far too wide
    margin, source = forecast.calibration_margin(v, 1, ISSUE, 0.1)
    assert margin < 0 and source.startswith("live")
    assert forecast.calibration_margin(v.head(5), 1, ISSUE, 0.1)[1] == "retrain-time"


def test_forecasts_have_ranges_aqi_and_reasons():
    table, notes = forecast.make_forecasts(ISSUE, _data(), _models(), META)
    assert len(table) == len(STATIONS) * 3
    assert (table["low"] <= table["pm25"]).all() and (table["pm25"] <= table["high"]).all()
    assert table["aqi"].between(0, 500).all() and table["category"].notna().all()
    assert all(isinstance(r, list) for r in table["reasons"])
    assert any("retrain-time" in n for n in notes)


def test_store_replaces_a_rerun_and_verifies_against_actuals(tmp_path):
    conn = store.connect(tmp_path / "f.db")
    table, _ = forecast.make_forecasts(ISSUE, _data(), _models(), META)
    store.save_forecasts(conn, table)
    store.save_forecasts(conn, table)                                   # same day again
    assert store.read(conn, "SELECT COUNT(*) n FROM forecasts")["n"].iloc[0] == len(table)
    d1 = table[table["horizon"] == 1]
    actual = pd.DataFrame({"station": d1["station"], "date": d1["target_date"], "pm25": d1["pm25"] + 10,
                           "valid_hours": 24})
    store.upsert_actuals(conn, actual)
    v = store.verification(conn)
    assert len(v) == len(STATIONS)
    assert np.allclose(v["error"], -10, atol=0.01)
    assert v["inside_range"].isin([0, 1]).all()


def test_daily_run_end_to_end_with_fake_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(daily_job.retrain, "load_meta", lambda: META)
    models = _models()
    monkeypatch.setattr(daily_job.final, "load_models", lambda h: models[h])
    db = tmp_path / "f.db"
    table = daily_job.run(ISSUE, db_path=db, fetch=lambda issue: _data())
    assert len(table) == len(STATIONS) * 3
    conn = store.connect(db)
    run = store.read(conn, "SELECT * FROM runs")
    assert run["issue_date"].tolist() == ["2026-11-07"]
    assert store.read(conn, "SELECT COUNT(*) n FROM actuals")["n"].iloc[0] > 0
    assert store.read(conn, "SELECT COUNT(*) n FROM cams")["n"].iloc[0] == len(STATIONS) * 3


def test_daily_run_refuses_to_start_before_6am(monkeypatch):
    future = pd.Timestamp.now(tz=TZ).normalize() + pd.Timedelta(days=1)
    with pytest.raises(SystemExit):
        daily_job.run(future.tz_localize(None), dry_run=True, fetch=lambda issue: _data())
