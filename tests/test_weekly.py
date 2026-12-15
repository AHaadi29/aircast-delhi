"""Weekly retrain: topping up history tables, and the champion vs challenger decision."""

import numpy as np
import pandas as pd
import pytest

from src.pipeline import history, weekly


def test_replace_tail_per_station_keeps_untouched_stations():
    old = pd.DataFrame({"station": ["a"] * 3 + ["b"] * 3,
                        "date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"] * 2),
                        "pm25": [1.0, 2.0, np.nan, 10.0, 20.0, 30.0]})
    new = pd.DataFrame({"station": ["a", "a", "a"],
                        "date": pd.to_datetime(["2026-01-03", "2026-01-04", "2026-01-05"]),
                        "pm25": [3.0, 4.0, 5.0]})
    out = history.replace_tail(old, new, "date", by="station")
    a = out[out["station"] == "a"]
    assert list(a["pm25"]) == [1.0, 2.0, 3.0, 4.0, 5.0]       # incomplete 3 Jan replaced
    assert list(out[out["station"] == "b"]["pm25"]) == [10.0, 20.0, 30.0]
    assert not out.duplicated(["station", "date"]).any()


def test_replace_tail_with_nothing_new_returns_old():
    old = pd.DataFrame({"date": pd.to_datetime(["2026-01-01"]), "fires": [5]})
    assert history.replace_tail(old, old.iloc[0:0], "date").equals(old)


def test_complete_weather_days_drops_part_days():
    hours = pd.date_range("2026-01-01", periods=48, freq="h")
    hourly = pd.DataFrame({"time_ist": hours, "temperature_2m": 10.0, "relative_humidity_2m": 50.0,
                           "precipitation": 1.0, "wind_speed_10m": 5.0, "wind_direction_10m": 300.0})
    hourly.loc[40:, "precipitation"] = np.nan                # day 2 not finished in the archive
    out = history.complete_weather_days(hourly)
    assert list(out["date"]) == [pd.Timestamp("2026-01-01")]
    assert out["rain_total"].iloc[0] == 24.0


def _toy_features(days=40, stations=("a", "b")):
    rows = []
    for h in (1, 2, 3):
        for s in stations:
            for d in pd.date_range("2026-01-01", periods=days):
                rows.append({"station": s, "horizon": h, "target_date": d, "target": 100.0,
                             "champ": 110.0, "chall": 104.0})
    return pd.DataFrame(rows)


@pytest.fixture
def fake_models(monkeypatch):
    """Models are stand-ins: a model is the name of the column holding its forecasts."""
    monkeypatch.setattr(weekly, "predict_lightgbm", lambda model, rows: rows[model])
    fits = []

    def fit(before, params, trees):
        fits.append(before["target_date"].max())
        return "chall"
    return {"fit": fit, "settings": lambda h: ({}, 1), "fits": fits}


def test_holdout_is_only_days_the_champion_never_saw(fake_models):
    f = _toy_features()
    until = {h: pd.Timestamp("2026-01-30") for h in (1, 2, 3)}
    res = weekly.compare(f, {h: "champ" for h in (1, 2, 3)}, until, fake_models["fit"], fake_models["settings"])
    assert res["horizons"][1]["holdout_from"] == "2026-01-31"
    assert res["horizons"][1]["holdout_rows"] == 10 * 2
    # the challenger learned only from days before the holdout
    assert all(d < pd.Timestamp("2026-01-31") for d in fake_models["fits"])


def test_holdout_capped_at_max_days(fake_models):
    f = _toy_features(days=60)
    until = {h: pd.Timestamp("2025-12-01") for h in (1, 2, 3)}
    res = weekly.compare(f, {h: "champ" for h in (1, 2, 3)}, until, fake_models["fit"], fake_models["settings"])
    assert res["horizons"][1]["holdout_rows"] == weekly.W["holdout_max_days"] * 2


def test_better_challenger_is_promoted(fake_models):
    f = _toy_features()
    until = {h: pd.Timestamp("2026-01-15") for h in (1, 2, 3)}
    res = weekly.compare(f, {h: "champ" for h in (1, 2, 3)}, until, fake_models["fit"], fake_models["settings"])
    assert res["decision"] == "promote challenger"
    assert res["champion_mae"] == 10.0 and res["challenger_mae"] == 4.0


def test_worse_challenger_keeps_champion(fake_models):
    f = _toy_features().assign(chall=120.0)
    until = {h: pd.Timestamp("2026-01-15") for h in (1, 2, 3)}
    res = weekly.compare(f, {h: "champ" for h in (1, 2, 3)}, until, fake_models["fit"], fake_models["settings"])
    assert res["decision"] == "keep champion"


def test_slightly_worse_challenger_within_tolerance_is_promoted(fake_models):
    tol = weekly.W["tolerance"]
    f = _toy_features().assign(chall=100.0 + 10.0 * (1 + tol / 2))
    until = {h: pd.Timestamp("2026-01-15") for h in (1, 2, 3)}
    res = weekly.compare(f, {h: "champ" for h in (1, 2, 3)}, until, fake_models["fit"], fake_models["settings"])
    assert res["decision"] == "promote challenger"


def test_too_few_new_rows_keeps_champion(fake_models):
    f = _toy_features()
    until = {h: pd.Timestamp("2026-02-08") for h in (1, 2, 3)}   # only 1 unseen day
    res = weekly.compare(f, {h: "champ" for h in (1, 2, 3)}, until, fake_models["fit"], fake_models["settings"])
    assert res["decision"] == "keep champion"
    assert "champion_mae" not in res["horizons"][1]


def test_log_row_has_every_horizon(fake_models, tmp_path):
    f = _toy_features()
    until = {h: pd.Timestamp("2026-01-15") for h in (1, 2, 3)}
    res = weekly.compare(f, {h: "champ" for h in (1, 2, 3)}, until, fake_models["fit"], fake_models["settings"])
    row = weekly.log_row("2026-02-10", "lgbm-old", res, {"pm25_daily": "2026-02-09", "weather_daily": "2026-02-09"},
                         "lgbm-new")
    path = tmp_path / "log.csv"
    weekly.append_log(row, path)
    weekly.append_log(row, path)
    log = pd.read_csv(path)
    assert len(log) == 2 and log["live_model"].iloc[0] == "lgbm-new"
    assert {"d1_champion", "d2_challenger", "d3_rows"} <= set(log.columns)
