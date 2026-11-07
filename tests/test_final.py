"""Offline tests for the final fit."""

import numpy as np
import pandas as pd

from src.models import final
from src.models.train import FEATURES, predict_lightgbm


def _features(seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for h in (1, 2):
        n = 600
        t = pd.DataFrame({c: rng.normal(size=n) for c in FEATURES if c != "station"})
        t["station"] = rng.choice(["ito", "dwarka"], size=n)
        t["horizon"] = h
        t["target_date"] = pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(n) % 300, unit="D")
        t["split"] = np.select([np.arange(n) < 300, np.arange(n) < 450], ["train", "validation"], "test")
        t["pm25_last24h"] = rng.uniform(20, 300, n)
        t["target"] = 0.8 * t["pm25_last24h"] + rng.normal(0, 5, n)
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


QT = {"lower_trees": 20, "upper_trees": 20}


def test_final_fit_uses_train_and_validation_but_never_test():
    f = _features()
    rows = final.fit_rows(f, 1)
    assert set(rows["split"]) == {"train", "validation"}
    assert (rows["horizon"] == 1).all()
    m = final.fit_final(f, 1, params={"min_data_in_leaf": 10}, trees=20, quantile_trees=QT)
    assert m["rows"] == 450


def test_saved_models_predict_the_same_after_loading(tmp_path):
    f = _features()
    m = final.fit_final(f, 2, params={"min_data_in_leaf": 10}, trees=20, quantile_trees=QT)
    final.save_models(m, 2, folder=tmp_path)
    loaded = final.load_models(2, folder=tmp_path)
    test = f[(f["split"] == "test") & (f["horizon"] == 2)]
    for kind in ("lightgbm", "low", "high"):
        np.testing.assert_allclose(predict_lightgbm(loaded[kind], test), predict_lightgbm(m[kind], test))
