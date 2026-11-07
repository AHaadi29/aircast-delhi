"""
Uncertainty ranges: "likely between X and Y" (guide Section 9, quantile models).

Where this sits in the architecture: box 4, MODELS. The main LightGBM gives one number.
Two extra LightGBM models per horizon give a low and a high value:
  - lower model: the 10th percentile (aims to be too high only 1 day in 10)
  - upper model: the 90th percentile (aims to be too low only 1 day in 10)
so the real value should fall inside the range 80% of the time.

Quantile models often miss that target, so the range is calibrated (conformalized
quantile regression): we measure how far real values fell outside earlier ranges,
and widen (or narrow) both ends by that amount. Done in log space, so the widening is
relative: bigger on a 300 µg/m³ day than on a 40 µg/m³ day.

Two ways are checked (scripts/quantile_models.py):
  1. one fit on train, calibrated once on the validation stopping months
  2. walk-forward: refit every month, calibrated on the misses of the last 90 known
     days (how the daily pipeline will run). This is the one that works.
The test year is never used here.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from src.config import ROOT, SETTINGS
from src.models.train import _x, fit_lightgbm, fit_lightgbm_fixed, from_log, to_log

Q = SETTINGS["models"]["quantiles"]
QUANTILE_PATH = ROOT / "config" / "lightgbm_quantile.yaml"


def quantile_params(params: dict, alpha: float) -> dict:
    """Tuned settings, but learning a percentile instead of the middle."""
    return {**params, "objective": "quantile", "alpha": alpha, "metric": "quantile"}


def fit_quantile(train: pd.DataFrame, stop: pd.DataFrame, params: dict, alpha: float) -> lgb.Booster:
    return fit_lightgbm(train, stop, params=quantile_params(params, alpha))


def fit_quantile_fixed(train: pd.DataFrame, params: dict, alpha: float, trees: int) -> lgb.Booster:
    return fit_lightgbm_fixed(train, quantile_params(params, alpha), trees)


def predict_log(model: lgb.Booster, rows: pd.DataFrame) -> np.ndarray:
    x = _x(rows)
    x["station"] = x["station"].cat.set_categories(model.pandas_categorical[0])
    return model.predict(x, num_iteration=model.best_iteration)


def raw_interval(lower: lgb.Booster, upper: lgb.Booster, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(low, high) in log space. If the two models cross, swap them."""
    lo, hi = predict_log(lower, rows), predict_log(upper, rows)
    return np.minimum(lo, hi), np.maximum(lo, hi)


def calibration_margin(lo: np.ndarray, hi: np.ndarray, actual: pd.Series,
                       coverage: float = Q["upper"] - Q["lower"]) -> float:
    """How much to widen both ends (log units) so `coverage` of these rows fall inside.
    Score per row = how far the real value is outside the range (negative = inside).
    Negative margin = the range was too wide and gets narrower."""
    y = to_log(actual.to_numpy())
    scores = np.maximum(lo - y, y - hi)
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * coverage) / n)   # small-sample correction
    return float(np.quantile(scores, level, method="higher"))


def interval(lo: np.ndarray, hi: np.ndarray, margin: float, index) -> pd.DataFrame:
    """Back to µg/m³, with the calibration applied."""
    low = np.clip(from_log(lo - margin), 0, None)
    high = np.clip(from_log(hi + margin), 0, None)
    return pd.DataFrame({"low": low, "high": np.maximum(low, high)}, index=index)


def interval_scores(actual: pd.Series, low: pd.Series, high: pd.Series) -> dict:
    """coverage: share of real values inside the range (target 0.8);
    width: average high - low in µg/m³ (narrower is more useful, if coverage holds);
    below / above: share of real values under the low end / over the high end."""
    return {
        "n": len(actual),
        "coverage": ((actual >= low) & (actual <= high)).mean(),
        "below": (actual < low).mean(),
        "above": (actual > high).mean(),
        "width_mean": (high - low).mean(),
        "width_median": (high - low).median(),
    }


def rolling_margin(past: pd.DataFrame, issue_date: pd.Timestamp,
                   window_days: int = Q["calibration_window_days"]) -> float:
    """Calibration margin for forecasts issued on `issue_date`, from earlier out-of-sample
    ranges (columns lo, hi in log units, target, target_date) whose answers were known by
    then and fall in the last `window_days` days. Recent misses adapt to the season."""
    known = past[(past["target_date"] < issue_date)
                 & (past["target_date"] >= issue_date - pd.Timedelta(days=window_days))]
    if known.empty:
        return 0.0
    return calibration_margin(known["lo"].to_numpy(), known["hi"].to_numpy(), known["target"])


def save_quantile(results: dict[int, dict]) -> None:
    header = ("# Written by scripts/quantile_models.py. Tree counts and calibration margin (log units)\n"
              "# for the 10th/90th percentile models per horizon. Don't edit by hand: re-run the script.\n")
    with open(QUANTILE_PATH, "w", encoding="utf-8") as f:
        f.write(header)
        yaml.safe_dump({f"d{h}": r for h, r in results.items()}, f, sort_keys=False)


def load_quantile(horizon: int) -> dict:
    with open(QUANTILE_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)[f"d{horizon}"]
