"""Offline tests for the model training code, on a small fake feature table."""

import numpy as np
import pandas as pd
import pytest

from src.models.train import (
    FEATURES, fit_lightgbm, fit_linear, from_log, predict_lightgbm, predict_linear, to_log,
)


def _table(n=600, seed=0):
    """Fake rows where the answer depends on two features, plus some missing values."""
    rng = np.random.default_rng(seed)
    t = pd.DataFrame({c: rng.normal(size=n) for c in FEATURES if c != "station"})
    t["station"] = rng.choice(["ito", "dwarka"], size=n)
    t["pm25_last24h"] = rng.uniform(20, 300, n)
    t["temp_range"] = rng.uniform(2, 18, n)
    t["target"] = 0.8 * t["pm25_last24h"] + 5 * t["temp_range"] + rng.normal(0, 5, n)
    t.loc[t.sample(frac=0.1, random_state=1).index, "cams_pm25"] = np.nan
    return t


def test_log_and_back_is_the_same_number():
    values = np.array([0.0, 5.0, 120.0, 650.0])
    assert from_log(to_log(values)) == pytest.approx(values)


def test_features_never_include_the_answer_or_dates():
    for forbidden in ["target", "target_date", "issue_date", "split", "horizon"]:
        assert forbidden not in FEATURES


def test_linear_handles_missing_values_and_learns_the_pattern():
    t = _table()
    model = fit_linear(t.iloc[:500])
    pred = predict_linear(model, t.iloc[500:])
    assert pred.notna().all()
    mae = (pred - t["target"].iloc[500:]).abs().mean()
    assert mae < (t["target"].iloc[500:] - t["target"].iloc[:500].mean()).abs().mean()


def test_lightgbm_beats_guessing_the_average_and_never_predicts_negative():
    t = _table()
    train, valid = t.iloc[:400], t.iloc[400:500]
    booster = fit_lightgbm(train, valid, max_trees=300)
    test = t.iloc[500:]
    pred = predict_lightgbm(booster, test)
    mae = (pred - test["target"]).abs().mean()
    guess = (test["target"] - train["target"].mean()).abs().mean()
    assert mae < 0.6 * guess
    assert (pred >= 0).all()


def test_lightgbm_station_codes_match_even_if_new_rows_list_stations_differently():
    t = _table()
    booster = fit_lightgbm(t.iloc[:400], t.iloc[400:500], max_trees=50)
    rows = t.iloc[500:510].copy()
    one_station = rows.assign(station="dwarka")      # only one station present
    a = predict_lightgbm(booster, one_station)
    b = predict_lightgbm(booster, pd.concat([one_station, rows.assign(station="ito")]))
    assert a.to_numpy() == pytest.approx(b.iloc[:10].to_numpy())
