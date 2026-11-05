"""Offline tests for the Optuna tuning helpers."""

import numpy as np
import pandas as pd

import src.models.tune as tune
from src.models.baselines import season_of
from src.models.train import FEATURES


def _table(n=500, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.DataFrame({c: rng.normal(size=n) for c in FEATURES if c != "station"})
    t["station"] = rng.choice(["ito", "dwarka"], size=n)
    t["pm25_last24h"] = rng.uniform(20, 300, n)
    t["target"] = 0.8 * t["pm25_last24h"] + rng.normal(0, 5, n)
    t["target_date"] = pd.Timestamp("2024-10-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    return t


def test_validation_split_by_month_has_no_overlap_and_every_season_in_both_halves():
    valid = pd.DataFrame({"target_date": pd.date_range("2024-10-01", "2025-09-30")})
    stop, score = tune.split_validation(valid)
    assert set(stop.index).isdisjoint(score.index)
    assert len(stop) + len(score) == len(valid)
    for half in (stop, score):
        assert set(season_of(half["target_date"])) >= {"winter", "summer", "monsoon"}


def test_tuning_runs_and_records_trees_per_trial():
    t = _table()
    study = tune.tune_horizon(t.iloc[:300], t.iloc[300:], n_trials=3, max_trees=50)
    assert len(study.trials) == 3
    assert all(1 <= tr.user_attrs["trees"] <= 50 for tr in study.trials)
    assert study.best_value > 0


def test_saved_settings_load_back(tmp_path, monkeypatch):
    monkeypatch.setattr(tune, "TUNED_PATH", tmp_path / "tuned.yaml")
    tune.save_tuned({1: {"learning_rate": 0.05, "num_leaves": 15, "trees": 300}})
    assert tune.load_tuned(1) == {"learning_rate": 0.05, "num_leaves": 15, "trees": 300}
