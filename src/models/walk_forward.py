"""
Walk-forward validation (guide Section 10.2).

Where this sits in the architecture: box 5, EVALUATION. One validation score can hide
months where the model does badly. Walk-forward copies real use: train on everything
known before month M, forecast month M, then move one month on and repeat.

Gap: a D+3 forecast for 1 March is issued on 26 February, when the answers for 26-28
February aren't known yet. So for each horizon, training only uses rows whose target
date is before the earliest issue date in the month being forecast.
"""

from __future__ import annotations

import pandas as pd

from src.models.baselines import climatology, fit_climatology, persistence
from src.models.train import fit_lightgbm_fixed, predict_lightgbm


def months_of(rows: pd.DataFrame) -> list[pd.Period]:
    return sorted(rows["target_date"].dt.to_period("M").unique())


def fold(features: pd.DataFrame, horizon: int, month: pd.Period) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train rows, test rows) for forecasting `month` at one horizon."""
    f = features[features["horizon"] == horizon]
    test = f[f["target_date"].dt.to_period("M") == month]
    train = f[f["target_date"] < test["issue_date"].min()]
    return train, test


def run(features: pd.DataFrame, horizon: int, months: list[pd.Period],
        params: dict, trees: int) -> pd.DataFrame:
    """One row of scores per month: LightGBM (refit every month) vs persistence and
    climatology (also refit every month), on the same rows."""
    out = []
    for month in months:
        train, test = fold(features, horizon, month)
        test = test.copy()
        test["lightgbm"] = predict_lightgbm(fit_lightgbm_fixed(train, params, trees), test)
        test["persistence"] = persistence(test)
        test["climatology"] = climatology(fit_climatology(train), test)
        common = test.dropna(subset=["lightgbm", "persistence", "climatology", "target"])
        row = {"horizon": horizon, "month": str(month), "rows": len(common),
               "train_rows": len(train)}
        for m in ["lightgbm", "persistence", "climatology"]:
            row[m] = (common[m] - common["target"]).abs().mean()
        out.append(row)
    return pd.DataFrame(out)
