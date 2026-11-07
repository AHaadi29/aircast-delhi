"""Offline tests for the uncertainty-range (quantile) models."""

import numpy as np
import pandas as pd

import src.models.quantile as qm
from src.models.train import FEATURES, to_log


def _table(n=1200, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.DataFrame({c: rng.normal(size=n) for c in FEATURES if c != "station"})
    t["station"] = rng.choice(["ito", "dwarka"], size=n)
    t["pm25_last24h"] = rng.uniform(20, 300, n)
    t["target"] = t["pm25_last24h"] * np.exp(rng.normal(0, 0.3, n))
    return t


def test_lower_model_sits_below_upper_and_covers_roughly_80_percent():
    t = _table()
    train, stop, score = t.iloc[:800], t.iloc[800:1000], t.iloc[1000:]
    params = {"min_data_in_leaf": 20, "learning_rate": 0.05}
    lower = qm.fit_quantile(train, stop, params, 0.1)
    upper = qm.fit_quantile(train, stop, params, 0.9)
    lo, hi = qm.raw_interval(lower, upper, score)
    assert (lo <= hi).all()
    margin = qm.calibration_margin(*qm.raw_interval(lower, upper, stop), stop["target"])
    r = qm.interval(lo, hi, margin, score.index)
    cov = qm.interval_scores(score["target"], r["low"], r["high"])["coverage"]
    assert 0.65 <= cov <= 0.95


def test_calibration_margin_gives_the_requested_coverage():
    rng = np.random.default_rng(1)
    y = pd.Series(np.exp(rng.normal(4, 0.5, 2000)))
    mid = to_log(y.to_numpy()) + rng.normal(0, 0.2, 2000)
    lo, hi = mid - 0.05, mid + 0.05                       # far too narrow on purpose
    m = qm.calibration_margin(lo, hi, y, coverage=0.8)
    assert m > 0                                           # it must widen
    inside = (to_log(y.to_numpy()) >= lo - m) & (to_log(y.to_numpy()) <= hi + m)
    assert 0.79 <= inside.mean() <= 0.82
    # a range that is too wide gets narrowed
    assert qm.calibration_margin(mid - 3, mid + 3, y, coverage=0.8) < 0


def test_interval_never_negative_and_low_not_above_high():
    r = qm.interval(np.array([-5.0, 1.0]), np.array([0.5, 2.0]), -1.0, [0, 1])
    assert (r["low"] >= 0).all() and (r["low"] <= r["high"]).all()


def test_interval_scores_counts_inside_below_above():
    actual = pd.Series([10, 50, 100, 200])
    s = qm.interval_scores(actual, pd.Series([20, 40, 90, 150]), pd.Series([30, 60, 95, 250]))
    assert s["coverage"] == 0.5 and s["below"] == 0.25 and s["above"] == 0.25
    assert s["width_mean"] == (10 + 20 + 5 + 100) / 4


def test_saved_quantile_settings_load_back(tmp_path, monkeypatch):
    monkeypatch.setattr(qm, "QUANTILE_PATH", tmp_path / "q.yaml")
    qm.save_quantile({1: {"lower_trees": 100, "upper_trees": 120, "margin_log": 0.05}})
    assert qm.load_quantile(1)["upper_trees"] == 120


def test_rolling_margin_only_uses_answers_known_before_issue_and_inside_window():
    rng = np.random.default_rng(2)
    dates = pd.date_range("2025-01-01", "2025-06-30")
    y = pd.Series(np.exp(rng.normal(4, 0.5, len(dates))))
    past = pd.DataFrame({"target_date": dates, "target": y,
                         "lo": to_log(y.to_numpy()) - 0.1, "hi": to_log(y.to_numpy()) + 0.1})
    # every row inside its range -> negative margin (narrow it)
    assert qm.rolling_margin(past, pd.Timestamp("2025-05-01"), window_days=30) < 0
    # make the rows ON/AFTER the issue date wildly outside: they must be ignored
    later = past["target_date"] >= pd.Timestamp("2025-05-01")
    past.loc[later, "lo"] += 10
    past.loc[later, "hi"] += 10
    assert qm.rolling_margin(past, pd.Timestamp("2025-05-01"), window_days=30) < 0
    # and rows older than the window too
    old = past["target_date"] < pd.Timestamp("2025-04-01")
    past.loc[old, ["lo", "hi"]] -= 10
    assert qm.rolling_margin(past, pd.Timestamp("2025-05-01"), window_days=30) < 0
    assert qm.rolling_margin(past.iloc[:0], pd.Timestamp("2025-05-01")) == 0.0
