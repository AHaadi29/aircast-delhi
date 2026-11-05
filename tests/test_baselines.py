"""Offline tests for the three baselines and the scoring."""

import numpy as np
import pandas as pd
import pytest

from src.models.baselines import (
    climatology, fit_climatology, persistence, predict_all, score, score_split, season_of,
)


def _rows(**cols):
    n = len(next(iter(cols.values())))
    base = {"station": ["ito"] * n, "horizon": [1] * n}
    return pd.DataFrame({**base, **cols})


def test_persistence_uses_last24h_and_falls_back_to_yesterday():
    rows = _rows(pm25_last24h=[120.0, np.nan], pm25_yesterday=[100.0, 90.0])
    assert persistence(rows).tolist() == [120.0, 90.0]


def test_climatology_is_station_week_mean_with_fallbacks():
    history = pd.DataFrame({
        "station": ["ito", "ito", "dwarka"],
        "horizon": [1, 1, 1],
        "target_date": pd.to_datetime(["2023-11-06", "2024-11-04", "2024-07-01"]),  # weeks 45, 45, 27
        "target": [200.0, 300.0, 40.0],
    })
    model = fit_climatology(history)
    rows = pd.DataFrame({"station": ["ito", "dwarka", "ito"],
                         "target_date": pd.to_datetime(["2025-11-03", "2025-11-03", "2025-03-03"])})
    pred = climatology(model, rows)
    assert pred.iloc[0] == 250.0          # ito, week 45: mean of 200 and 300
    assert pred.iloc[1] == 250.0          # dwarka never saw week 45: all-station week mean
    assert pred.iloc[2] == 250.0          # ito never saw week 10, nor anyone: ito's overall mean


def test_climatology_only_learns_from_before_the_split():
    # validation target is huge; if climatology peeked, its prediction would move
    f = pd.DataFrame({
        "station": "ito", "horizon": 1,
        "target_date": pd.to_datetime(["2023-11-06", "2024-11-04"]),
        "split": ["train", "validation"],
        "target": [100.0, 9999.0],
        "pm25_last24h": 1.0, "pm25_yesterday": 1.0, "cams_pm25": 1.0,
    })
    rows = predict_all(f, "validation")
    assert rows["climatology"].iloc[0] == 100.0


def test_score_numbers():
    s = score(pd.Series([100.0, 200.0]), pd.Series([110.0, 170.0]))
    assert s["MAE"] == 20.0
    assert s["bias"] == -10.0
    assert s["RMSE"] == pytest.approx(np.sqrt((100 + 900) / 2))
    assert s["category_acc"] == 1.0       # 100 vs 110: both Poor; 200 vs 170: both Very Poor
    # 100 (Poor) vs 130 (Very Poor): a 30 µg/m³ miss that crosses a category line
    assert score(pd.Series([100.0]), pd.Series([130.0]))["category_acc"] == 0.0


def test_all_models_are_scored_on_the_same_rows():
    rows = _rows(target=[100.0, 100.0], persistence=[90.0, 90.0],
                 climatology=[80.0, np.nan], cams=[70.0, 70.0])
    out = score_split(rows)
    assert out["n"].tolist() == [1, 1, 1]  # the row without climatology is dropped for everyone


def test_seasons():
    d = pd.Series(pd.to_datetime(["2025-01-15", "2025-04-15", "2025-08-15", "2025-10-15"]))
    assert season_of(d).tolist() == ["winter", "summer", "monsoon", "post-monsoon"]
