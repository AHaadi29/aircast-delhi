"""Offline tests for walk-forward validation."""

import numpy as np
import pandas as pd

from src.models import walk_forward
from src.models.train import FEATURES


def _features(seed=0):
    """Fake feature table: 3 horizons, one station, daily issue dates over ~8 months."""
    rng = np.random.default_rng(seed)
    issue = pd.date_range("2024-06-01", "2025-01-31")
    parts = []
    for h in (1, 2, 3):
        t = pd.DataFrame({c: rng.normal(size=len(issue)) for c in FEATURES if c != "station"})
        t["station"] = "ito"
        t["horizon"] = h
        t["issue_date"] = issue
        t["target_date"] = issue + pd.Timedelta(days=h)
        t["pm25_last24h"] = rng.uniform(20, 300, len(issue))
        t["target"] = 0.8 * t["pm25_last24h"] + rng.normal(0, 5, len(issue))
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def test_training_never_contains_answers_unknown_at_issue_time():
    f = _features()
    for h in (1, 2, 3):
        train, test = walk_forward.fold(f, h, pd.Period("2024-12", "M"))
        assert (test["target_date"].dt.to_period("M") == pd.Period("2024-12", "M")).all()
        # every training answer was known before the first forecast in the month was issued
        assert train["target_date"].max() < test["issue_date"].min()
        assert (train["horizon"] == h).all()


def test_d3_gap_is_bigger_than_d1_gap():
    f = _features()
    month = pd.Period("2024-12", "M")
    last_d1 = walk_forward.fold(f, 1, month)[0]["target_date"].max()
    last_d3 = walk_forward.fold(f, 3, month)[0]["target_date"].max()
    # D+1 for 1 Dec is issued at 6 AM on 30 Nov: 30 Nov hasn't finished, so 29 Nov is the last answer
    assert last_d1 == pd.Timestamp("2024-11-29")
    # D+3 for 1 Dec is issued on 28 Nov: 27 Nov is the last answer
    assert last_d3 == pd.Timestamp("2024-11-27")


def test_run_scores_each_month_at_every_horizon():
    f = _features()
    months = [pd.Period("2024-12", "M"), pd.Period("2025-01", "M")]
    for h in (1, 2, 3):
        res = walk_forward.run(f, h, months, params={"min_data_in_leaf": 10}, trees=30)
        assert res["month"].tolist() == ["2024-12", "2025-01"]
        assert (res["rows"] > 0).all(), f"no scored rows at D+{h}"
        assert res["train_rows"].iloc[1] > res["train_rows"].iloc[0]   # the window grows


def test_walk_forward_ranges_are_calibrated_from_earlier_months_only():
    f = _features()
    months = [pd.Period(m, "M") for m in ("2024-10", "2024-11", "2024-12", "2025-01")]
    preds = walk_forward.interval_predictions(f, 1, months, {"min_data_in_leaf": 10}, 30, 30)
    assert set(preds["month"]) == {str(m) for m in months}
    assert (preds["lo"] <= preds["hi"]).all()
    scored = walk_forward.calibrate_monthly(preds, months[2:])
    assert set(scored["month"]) == {"2024-12", "2025-01"}
    assert (scored["low"] <= scored["high"]).all()
    # one margin per month, decided before the month starts
    assert scored.groupby("month")["margin"].nunique().eq(1).all()
