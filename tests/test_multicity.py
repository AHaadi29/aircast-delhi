"""Two cities in one feature table: each city gets its own weather, and crop-fire
features only go to cities the Punjab/Haryana smoke reaches (stations.yaml)."""

import numpy as np
import pandas as pd

from src.config import CITY_OF, FIRE_CITIES
from src.features.build import HISTORY_COLUMNS, build_features, daily_weather
from src.pipeline.history import complete_weather_days, replace_tail

DAYS = pd.date_range("2024-11-01", periods=12)
STATIONS = ["ito", "colaba"]           # one Delhi station, one Mumbai station
FESTIVALS = pd.DataFrame({"date": ["2024-11-01"], "event": ["diwali"], "window_before": [2], "window_after": [2]})
PERIODS = pd.DataFrame({"start": ["2020-03-25"], "end": ["2020-05-31"], "event": ["covid_lockdown"]})


def _weather(city, temp, times):
    return pd.DataFrame({"time_ist": times.tz_localize(None), "city": city, "temperature_2m": temp,
                         "relative_humidity_2m": 60.0, "precipitation": 0.0,
                         "wind_speed_10m": 5.0, "wind_direction_10m": 300.0})


def _world():
    rng = np.random.default_rng(1)
    times = pd.date_range(DAYS[0], DAYS[-1] + pd.Timedelta(hours=23), freq="h", tz="Asia/Kolkata")
    hourly = pd.concat([pd.DataFrame({"station": s, "datetime": times,
                                      "pm25": rng.uniform(30, 300, len(times))}) for s in STATIONS])
    day = hourly["datetime"].dt.tz_localize(None).dt.normalize()
    daily = hourly.groupby(["station", day.rename("date")])["pm25"].mean().reset_index()
    weather = pd.concat([_weather("delhi", 15.0, times), _weather("mumbai", 30.0, times)])
    fires = pd.DataFrame({"date": DAYS, "fires": 500})
    cams = pd.DataFrame([(s, d, 100.0) for s in STATIONS for d in DAYS], columns=["station", "date", "cams_pm25"])
    return build_features(hourly, daily, daily_weather(weather), fires, cams, FESTIVALS, PERIODS)


def test_stations_know_their_city():
    assert CITY_OF["ito"] == "delhi" and CITY_OF["colaba"] == "mumbai"
    assert "delhi" in FIRE_CITIES and "mumbai" not in FIRE_CITIES


def test_each_city_gets_its_own_weather():
    rows = _world().dropna(subset=["temp_mean"])
    by_city = rows.groupby("city")["temp_mean"].unique()
    assert list(by_city["delhi"]) == [15.0]
    assert list(by_city["mumbai"]) == [30.0]
    # one row per station x issue day x horizon: the weather join didn't duplicate rows
    assert not rows.duplicated(["station", "issue_date", "horizon"]).any()


def test_fire_features_only_where_the_smoke_goes():
    rows = _world()
    later = rows[(rows["issue_date"] >= DAYS[4]) & rows["nw_wind"].notna()]
    delhi, mumbai = later[later["city"] == "delhi"], later[later["city"] == "mumbai"]
    assert delhi["fires_last1d"].notna().all() and (delhi["fires_x_nw_wind"] > 0).all()
    assert mumbai[["fires_last1d", "fires_last3d", "fires_x_nw_wind"]].isna().all().all()
    # PM2.5 history is still there for Mumbai
    assert mumbai[[c for c in HISTORY_COLUMNS if c.startswith("pm25")]].notna().any().all()


def test_complete_weather_days_per_city():
    times = pd.date_range("2026-01-01", periods=48, freq="h", tz="Asia/Kolkata")
    delhi, mumbai = _weather("delhi", 15.0, times), _weather("mumbai", 30.0, times)
    mumbai.loc[30:, "precipitation"] = np.nan              # Mumbai's day 2 not finished yet
    out = complete_weather_days(pd.concat([delhi, mumbai], ignore_index=True))
    assert sorted(out.loc[out["city"] == "delhi", "date"].dt.day) == [1, 2]
    assert sorted(out.loc[out["city"] == "mumbai", "date"].dt.day) == [1]


def test_replace_tail_by_city_leaves_the_other_city_alone():
    old = pd.DataFrame({"city": ["delhi"] * 2 + ["mumbai"] * 2,
                        "date": pd.to_datetime(["2026-01-01", "2026-01-02"] * 2), "temp": [1.0, 2.0, 10.0, 20.0]})
    new = pd.DataFrame({"city": ["mumbai"], "date": pd.to_datetime(["2026-01-02"]), "temp": [25.0]})
    out = replace_tail(old, new, "date", by="city")
    assert list(out[out["city"] == "delhi"]["temp"]) == [1.0, 2.0]
    assert list(out[out["city"] == "mumbai"]["temp"]) == [10.0, 25.0]


def test_range_margin_per_city_with_old_meta_still_working():
    from src.pipeline.forecast import starting_margin
    new = {"horizons": {"d1": {"margin_log": {"delhi": 0.06, "mumbai": 0.15}}}}
    old = {"horizons": {"d1": {"margin_log": 0.07}}}
    assert starting_margin(new, 1, "mumbai") == 0.15
    assert starting_margin(old, 1, "mumbai") == 0.07


def test_openaq_waits_and_retries_on_too_many_requests(monkeypatch):
    from src.ingest import openaq

    class Reply:
        def __init__(self, code):
            self.status_code, self.headers = code, {"Retry-After": "0"}

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(self.status_code)

        def json(self):
            return {"results": []}

    replies = iter([Reply(429), Reply(429), Reply(200)])
    monkeypatch.setattr(openaq.requests, "get", lambda *a, **k: next(replies))
    monkeypatch.setattr(openaq, "get_key", lambda name: "test")
    assert openaq._api_get("sensors/1/measurements") == {"results": []}


def test_mumbai_reasons_never_mention_punjab_fires():
    import lightgbm as lgb
    from src.models import explain
    from src.models.train import _x
    rows = _world().dropna(subset=["target", "temp_mean"]).reset_index(drop=True)
    x = _x(rows)
    model = lgb.train({"objective": "regression", "verbose": -1, "min_data_in_leaf": 2},
                      lgb.Dataset(x, np.log1p(rows["target"])), num_boost_round=30)
    out = explain.explain(model, rows)
    mumbai = rows["city"] == "mumbai"
    assert not any("Punjab" in line for r in out.loc[mumbai, "reasons"] for line in r)
    # the forecast itself is unchanged by regrouping
    assert np.allclose(out["forecast"], np.expm1(model.predict(x)), rtol=1e-6)
