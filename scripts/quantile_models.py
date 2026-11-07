"""
Phase 4, step 4: uncertainty ranges ("likely between X and Y").

    .venv\\Scripts\\python scripts/quantile_models.py

Part 1, per horizon: fit 10th and 90th percentile LightGBM models on train (tuned
settings), stop early and calibrate on the validation stopping months, score on the
scoring months. Compared with a fixed-width range around the main forecast.
Part 2, walk-forward: refit the range models every month (tree counts from part 1) and
calibrate each month on the misses of the last 90 known days. Scored on every month of
the validation year. This is how the daily pipeline will run.
Writes config/lightgbm_quantile.yaml, data/features/quantile_scores.csv and
data/features/quantile_walk_forward.csv. The test year is not used.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import FEATURES_DIR, SETTINGS  # noqa: E402
from src.models import quantile as qm  # noqa: E402
from src.models import walk_forward  # noqa: E402
from src.models.baselines import season_of  # noqa: E402
from src.models.train import fit_lightgbm_fixed, predict_lightgbm, to_log  # noqa: E402
from src.models.tune import split_validation, tuned_params_and_trees  # noqa: E402

Q = SETTINGS["models"]["quantiles"]


def fixed_width(train, stop, score, params, trees):
    """Simple comparison: main forecast, widened by the same relative amount every day
    (the 10th/90th percentile of its log errors on the stopping months)."""
    model = fit_lightgbm_fixed(train, params, trees)
    err = to_log(stop["target"]) - to_log(predict_lightgbm(model, stop))
    lo_q, hi_q = np.quantile(err, [Q["lower"], Q["upper"]])
    mid = to_log(predict_lightgbm(model, score))
    return qm.interval(mid + lo_q, mid + hi_q, 0.0, score.index), model


def main() -> None:
    features = pd.read_parquet(FEATURES_DIR / "features.parquet")
    saved, rows = {}, []
    for h in SETTINGS["horizons"]:
        f = features[features["horizon"] == h]
        train = f[f["split"] == "train"]
        stop, score = split_validation(f[f["split"] == "validation"])
        params, trees = qm_params = tuned_params_and_trees(h)

        lower = qm.fit_quantile(train, stop, params, Q["lower"])
        upper = qm.fit_quantile(train, stop, params, Q["upper"])
        margin = qm.calibration_margin(*qm.raw_interval(lower, upper, stop), stop["target"])
        lo, hi = qm.raw_interval(lower, upper, score)
        saved[h] = {"lower_trees": lower.best_iteration, "upper_trees": upper.best_iteration,
                    "margin_log": round(margin, 4)}

        ranges = {
            "quantile_raw": qm.interval(lo, hi, 0.0, score.index),
            "quantile_calibrated": qm.interval(lo, hi, margin, score.index),
        }
        ranges["fixed_width"], _ = fixed_width(train, stop, score, *qm_params)
        for name, r in ranges.items():
            for season, idx in score.groupby(season_of(score["target_date"])).groups.items():
                rows.append({"horizon": h, "method": name, "season": season,
                             **qm.interval_scores(score.loc[idx, "target"], r.loc[idx, "low"], r.loc[idx, "high"])})
            rows.append({"horizon": h, "method": name, "season": "all",
                         **qm.interval_scores(score["target"], r["low"], r["high"])})
        print(f"D+{h} done: trees lower {lower.best_iteration}, upper {upper.best_iteration}, "
              f"margin {margin:+.3f} log units", flush=True)

    qm.save_quantile(saved)
    res = pd.DataFrame(rows)
    res.to_csv(FEATURES_DIR / "quantile_scores.csv", index=False)

    cols = ["coverage", "below", "above", "width_mean", "width_median"]
    print("\n===== Scoring months, all seasons (target coverage 0.80) =====")
    print(res[res["season"] == "all"].set_index(["horizon", "method"])[["n"] + cols].round(3).to_string())
    print("\n===== Calibrated quantile range by season =====")
    print(res[(res["method"] == "quantile_calibrated") & (res["season"] != "all")]
          .set_index(["horizon", "season"])[["n"] + cols].round(3).to_string())
    print("\n===== Fixed-width range by season =====")
    print(res[(res["method"] == "fixed_width") & (res["season"] != "all")]
          .set_index(["horizon", "season"])[["n"] + cols].round(3).to_string())

    walk_forward_ranges(features, saved)


def walk_forward_ranges(features: pd.DataFrame, saved: dict) -> None:
    valid_months = walk_forward.months_of(features[features["split"] == "validation"])
    # start early enough that the first scored month has 90 days of earlier misses
    warmup = math.ceil(Q["calibration_window_days"] / 30) + 1
    months = list(pd.period_range(valid_months[0] - warmup, valid_months[-1], freq="M"))
    parts = []
    for h in SETTINGS["horizons"]:
        params, _ = tuned_params_and_trees(h)
        preds = walk_forward.interval_predictions(features, h, months, params,
                                                  saved[h]["lower_trees"], saved[h]["upper_trees"])
        parts.append(walk_forward.calibrate_monthly(preds, valid_months).assign(horizon=h))
        print(f"D+{h}: walk-forward ranges done", flush=True)
    res = pd.concat(parts, ignore_index=True)
    res.drop(columns=["lo", "hi"]).to_csv(FEATURES_DIR / "quantile_walk_forward.csv", index=False)

    def scores(g):
        return pd.Series(qm.interval_scores(g["target"], g["low"], g["high"]))

    cols = ["n", "coverage", "below", "above", "width_mean", "width_median"]
    for h, g in res.groupby("horizon"):
        monthly = g.groupby("month").apply(
            lambda m: pd.concat([scores(m), pd.Series({"margin_log": m["margin"].iloc[0]})]))
        print(f"\n===== Walk-forward ranges, D+{h}, per month (target coverage 0.80) =====")
        print(monthly[cols + ["margin_log"]].round(3).to_string())
    print("\n===== Walk-forward ranges, whole validation year =====")
    print(res.groupby("horizon").apply(scores)[cols].round(3).to_string())
    seasons = res.groupby(["horizon", season_of(res["target_date"]).rename("season")]).apply(scores)
    print("\n===== Walk-forward ranges by season =====")
    print(seasons[cols].round(3).to_string())


if __name__ == "__main__":
    main()
