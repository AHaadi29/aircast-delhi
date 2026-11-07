"""Offline tests for SHAP explanations."""

import numpy as np
import pandas as pd

from src.models import explain
from src.models.train import FEATURES, fit_lightgbm_fixed, predict_lightgbm


def _table(n=400, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.DataFrame({c: rng.normal(size=n) for c in FEATURES if c != "station"})
    t["station"] = rng.choice(["ito", "dwarka"], size=n)
    t["pm25_last24h"] = rng.uniform(20, 300, n)
    t["wind_speed_mean"] = rng.uniform(1, 12, n)
    t["target"] = t["pm25_last24h"] * (1.5 - t["wind_speed_mean"] / 12) + rng.normal(0, 5, n)
    return t


def _model(t):
    return fit_lightgbm_fixed(t, {"min_data_in_leaf": 10}, 50)


def test_every_feature_is_in_exactly_one_group():
    cols = [c for cols, *_ in explain.GROUPS.values() for c in cols]
    assert sorted(cols) == sorted(FEATURES)


def test_pushes_add_up_to_the_forecast():
    t = _table()
    m = _model(t)
    out = explain.explain(m, t.iloc[:20])
    np.testing.assert_allclose(out["forecast"], predict_lightgbm(m, t.iloc[:20]), rtol=1e-6)
    # multiplicative in µg/m³: (average + 1) * prod(1 + push%) = forecast + 1
    values, base = explain.shap_log(m, t.iloc[:5])
    pct = explain.as_percent(explain.group_shap(values))
    rebuilt = (np.expm1(base) + 1) * (1 + pct / 100).prod(axis=1) - 1
    np.testing.assert_allclose(rebuilt, out["forecast"].iloc[:5], rtol=1e-6)


def test_reasons_name_the_real_drivers_in_plain_words():
    t = _table()
    m = _model(t)
    values, _ = explain.shap_log(m, t)
    top2 = explain.global_importance(explain.group_shap(values)).index[:2]
    assert set(top2) == {"recent_pm25", "wind_speed"}
    out = explain.explain(m, t)
    lines = pd.Series([r for rs in out["reasons"] for r in rs])
    assert lines.str.match(r"^(up \+|down -)\d+%: ").all()
    assert not lines.str.contains(r"[+-]0%").any()          # tiny pushes are left out


def test_own_shap_matches_the_shap_library():
    t = _table()
    assert explain.tree_explainer_check(_model(t), t.iloc[:30]) < 1e-6
