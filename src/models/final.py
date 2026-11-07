"""
The final fit (guide Section 10): every choice is made, so train once on train +
validation with the tuned settings and score the locked test year one time.

Where this sits in the architecture: box 4, MODELS -> box 5, EVALUATION. Those
test-scored models are kept in models/test_fit/. The daily pipeline uses models
refit on everything (src/pipeline/retrain.py), saved as models/model_d1.txt, ...
"""

from __future__ import annotations

import lightgbm as lgb
import pandas as pd

from src.config import MODELS_DIR
from src.models import quantile as qm
from src.models.train import fit_lightgbm_fixed, fit_linear
from src.models.tune import tuned_params_and_trees

FIT_SPLITS = ("train", "validation")
ALL_SPLITS = ("train", "validation", "test")
TEST_FIT_DIR = MODELS_DIR / "test_fit"     # the models scored once on the test year


def fit_rows(features: pd.DataFrame, horizon: int, splits=FIT_SPLITS) -> pd.DataFrame:
    """Rows for one horizon from the given splits. By default train + validation:
    the test year is never included unless asked for (the live models use everything)."""
    f = features[features["horizon"] == horizon]
    return f[f["split"].isin(splits)]


def fit_final(features: pd.DataFrame, horizon: int, params: dict | None = None,
              trees: int | None = None, quantile_trees: dict | None = None,
              splits=FIT_SPLITS) -> dict:
    """Linear, LightGBM and the 10th/90th percentile LightGBMs, on `splits`.
    Defaults come from config/lightgbm_tuned.yaml and config/lightgbm_quantile.yaml."""
    if params is None or trees is None:
        params, trees = tuned_params_and_trees(horizon)
    if quantile_trees is None:
        quantile_trees = qm.load_quantile(horizon)
    rows = fit_rows(features, horizon, splits)
    return {
        "linear": fit_linear(rows),
        "lightgbm": fit_lightgbm_fixed(rows, params, trees),
        "low": qm.fit_quantile_fixed(rows, params, qm.Q["lower"], quantile_trees["lower_trees"]),
        "high": qm.fit_quantile_fixed(rows, params, qm.Q["upper"], quantile_trees["upper_trees"]),
        "rows": len(rows),
        "last_target_date": rows["target_date"].max(),
    }


def model_path(horizon: int, kind: str = "lightgbm"):
    suffix = {"lightgbm": "", "low": "_low", "high": "_high"}[kind]
    return MODELS_DIR / f"model_d{horizon}{suffix}.txt"


def save_models(models: dict, horizon: int, folder=None) -> None:
    for kind in ("lightgbm", "low", "high"):
        path = model_path(horizon, kind) if folder is None else folder / model_path(horizon, kind).name
        path.parent.mkdir(parents=True, exist_ok=True)
        models[kind].save_model(str(path))


def load_models(horizon: int, folder=None) -> dict[str, lgb.Booster]:
    out = {}
    for kind in ("lightgbm", "low", "high"):
        path = model_path(horizon, kind) if folder is None else folder / model_path(horizon, kind).name
        out[kind] = lgb.Booster(model_file=str(path))
    return out
