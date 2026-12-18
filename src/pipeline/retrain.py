"""
Refit the live models on every row we have (train + validation + test years).

Where this sits in the architecture: box 4, MODELS, for live use (guide 12.2).
The test-year score is already recorded (scripts/final_test.py), so the live models can
now learn from the newest data too. Same tuned settings and tree counts as before.

Also works out a starting calibration margin for the 80% range: walk-forward over the
last few months (models refit before each month), then the margin that made 80% of the
last 90 days fit. The daily pipeline uses it until enough live misses are verified.

Run locally (needs the history files):  .venv\\Scripts\\python -m src.pipeline.retrain
"""

from __future__ import annotations

import math

import pandas as pd
import yaml

from src.config import CITY_OF, FEATURES_DIR, MODELS_DIR, SETTINGS
from src.models import final, walk_forward
from src.models import quantile as qm
from src.models.tune import tuned_params_and_trees

META_PATH = MODELS_DIR / "live_meta.yaml"


def starting_margin(features: pd.DataFrame, horizon: int, until: pd.Timestamp) -> dict[str, float]:
    """Calibration margin (log units) per city for forecasts issued the day after `until`.
    Per city because one shared margin is set by Delhi's big swings and leaves Mumbai's
    ranges too narrow (75% coverage instead of 80%)."""
    params, _ = tuned_params_and_trees(horizon)
    qt = qm.load_quantile(horizon)
    last = until.to_period("M")
    months = list(pd.period_range(last - math.ceil(qm.Q["calibration_window_days"] / 30), last, freq="M"))
    preds = walk_forward.interval_predictions(features, horizon, months, params,
                                              qt["lower_trees"], qt["upper_trees"])
    preds["city"] = preds["station"].map(CITY_OF)
    return {city: round(qm.rolling_margin(g, until + pd.Timedelta(days=1)), 4)
            for city, g in preds.groupby("city")}


def retrain_live(features: pd.DataFrame, folder=MODELS_DIR, today=None) -> dict:
    today = pd.Timestamp(today or pd.Timestamp.now(tz=SETTINGS["timezone"]).date())
    meta = {"model_version": f"lgbm-{today:%Y-%m-%d}", "trained_on": f"{today:%Y-%m-%d}", "horizons": {}}
    for h in SETTINGS["horizons"]:
        models = final.fit_final(features, h, splits=final.ALL_SPLITS)
        final.save_models(models, h, folder=folder)
        until = pd.Timestamp(models["last_target_date"])
        meta["horizons"][f"d{h}"] = {
            "rows": int(models["rows"]),
            "answers_until": f"{until:%Y-%m-%d}",
            "margin_log": starting_margin(features, h, until),
        }
        margins = ", ".join(f"{c} {m:+.3f}" for c, m in meta["horizons"][f"d{h}"]["margin_log"].items())
        print(f"D+{h}: refit on {models['rows']:,} rows (answers up to {until:%Y-%m-%d}), "
              f"starting margins {margins}", flush=True)
    save_meta(meta, folder / "live_meta.yaml")
    return meta


def save_meta(meta: dict, path=META_PATH) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Written by src/pipeline/retrain.py: which live models are in models/ and their\n"
                "# starting calibration margin (log units). Don't edit by hand.\n")
        yaml.safe_dump(meta, f, sort_keys=False)


def load_meta(path=META_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    retrain_live(pd.read_parquet(FEATURES_DIR / "features.parquet"))
