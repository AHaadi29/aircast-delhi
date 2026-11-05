"""
Train the ML models: linear regression and LightGBM (guide Section 9, models 3 and 4).

Where this sits in the architecture: box 4, MODELS. It reads the feature table from
Phase 3 and learns how the clues map to the answer.

Choices (guide Section 9, "Training details"):
  - one model per horizon (D+1, D+2, D+3): the "direct multi-horizon" strategy
  - learn log(1 + PM2.5), not PM2.5: a few 400+ days would otherwise dominate
    the training; we convert back with exp(x) - 1
  - LightGBM keeps adding trees while the VALIDATION score improves, then stops
    (early stopping, so it doesn't memorise the training data)
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import SETTINGS
from src.features.build import HISTORY_COLUMNS, TARGET_DAY_COLUMNS

CFG = SETTINGS["models"]
NUMERIC_FEATURES = HISTORY_COLUMNS + TARGET_DAY_COLUMNS + ["fires_x_nw_wind"]
CATEGORICAL_FEATURES = ["station"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def to_log(pm25):
    return np.log1p(pm25)


def from_log(values):
    return np.expm1(values)


def _x(rows: pd.DataFrame) -> pd.DataFrame:
    x = rows[FEATURES].copy()
    x["station"] = x["station"].astype("category")
    return x


# ---------------------------------------------------------------- linear regression

def fit_linear(train: pd.DataFrame):
    """Ridge regression: a weighted sum of the features.

    A linear model can't handle missing values, so each gap is filled with the
    training median, and an extra 0/1 column says "this was missing". Features
    are rescaled to the same size so their weights are comparable, and the
    station becomes one 0/1 column per station (one-hot).
    """
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()),
         NUMERIC_FEATURES),
        ("station", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    model = make_pipeline(prep, Ridge(alpha=CFG["linear_alpha"]))
    model.fit(train[FEATURES], to_log(train["target"]))
    return model


def predict_linear(model, rows: pd.DataFrame) -> pd.Series:
    return pd.Series(from_log(model.predict(rows[FEATURES])), index=rows.index).clip(lower=0)


# ---------------------------------------------------------------- LightGBM

def fit_lightgbm(train: pd.DataFrame, valid: pd.DataFrame, params: dict | None = None,
                 max_trees: int = CFG["max_trees"]) -> lgb.Booster:
    """Gradient-boosted trees. Each new tree fixes some of the mistakes of the trees
    before it. Missing values are fine: each split learns which side they go to."""
    params = {"objective": "regression", "metric": "l1", "verbosity": -1,
              **CFG["lightgbm"], **(params or {})}
    train_set = lgb.Dataset(_x(train), to_log(train["target"]))
    valid_set = lgb.Dataset(_x(valid), to_log(valid["target"]), reference=train_set)
    return lgb.train(
        params, train_set, num_boost_round=max_trees, valid_sets=[valid_set],
        callbacks=[lgb.early_stopping(CFG["early_stopping_rounds"], verbose=False)],
    )


def fit_lightgbm_fixed(train: pd.DataFrame, params: dict, trees: int) -> lgb.Booster:
    """LightGBM with a fixed number of trees (no early stopping), e.g. the number
    tuning found. Used when there is no separate set to watch."""
    params = {"objective": "regression", "metric": "l1", "verbosity": -1, **CFG["lightgbm"], **params}
    return lgb.train(params, lgb.Dataset(_x(train), to_log(train["target"])), num_boost_round=trees)


def predict_lightgbm(model: lgb.Booster, rows: pd.DataFrame) -> pd.Series:
    x = _x(rows)
    x["station"] = x["station"].cat.set_categories(model.pandas_categorical[0])
    pred = model.predict(x, num_iteration=model.best_iteration)
    return pd.Series(from_log(pred), index=rows.index).clip(lower=0)


def importance(model: lgb.Booster) -> pd.Series:
    """How much each feature reduced the error in total ("gain"), as % of all."""
    gain = pd.Series(model.feature_importance("gain"), index=model.feature_name())
    return (100 * gain / gain.sum()).sort_values(ascending=False)


# ---------------------------------------------------------------- one horizon, end to end

def train_horizon(features: pd.DataFrame, horizon: int) -> dict:
    """Fit both models for one horizon on train, and predict validation."""
    f = features[features["horizon"] == horizon]
    train, valid = f[f["split"] == "train"], f[f["split"] == "validation"]
    linear = fit_linear(train)
    booster = fit_lightgbm(train, valid)
    return {
        "linear": linear,
        "lightgbm": booster,
        "valid_pred": pd.DataFrame({"linear": predict_linear(linear, valid),
                                    "lightgbm": predict_lightgbm(booster, valid)}),
    }
