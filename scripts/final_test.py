"""
Phase 4, step 5: the final fit, scored ONCE on the locked test year (Oct 2025 onward).

    .venv\\Scripts\\python scripts/final_test.py

1. Fit linear + LightGBM (+ range models) on train + validation with the tuned settings,
   forecast the whole test year, and score them next to the baselines on the same rows.
2. Walk-forward over the test year (refit monthly), as the daily pipeline will run:
   point MAE and the 80% range coverage.
Saves models/test_fit/model_d{1,2,3}[_low|_high].txt, data/features/test_scores.csv,
data/features/test_predictions.parquet, data/features/test_walk_forward.csv.

Don't re-run this to "improve" the test score: any change made after looking at it
turns the test year into another validation year.
"""

import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.score_baselines import show  # noqa: E402
from src.config import FEATURES_DIR, SETTINGS  # noqa: E402
from src.models import final, walk_forward  # noqa: E402
from src.models import quantile as qm  # noqa: E402
from src.models.baselines import MODELS, predict_all, score_split, season_of  # noqa: E402
from src.models.train import predict_linear, predict_lightgbm  # noqa: E402
from src.models.tune import tuned_params_and_trees  # noqa: E402

ALL_MODELS = MODELS + ["linear", "lightgbm"]
Q = SETTINGS["models"]["quantiles"]


def single_fit(features: pd.DataFrame) -> pd.DataFrame:
    rows = predict_all(features, "test")
    for h in SETTINGS["horizons"]:
        models = final.fit_final(features, h)
        final.save_models(models, h, folder=final.TEST_FIT_DIR)
        idx = rows.index[rows["horizon"] == h]
        test = rows.loc[idx]
        rows.loc[idx, "linear"] = predict_linear(models["linear"], test)
        rows.loc[idx, "lightgbm"] = predict_lightgbm(models["lightgbm"], test)
        lo, hi = qm.raw_interval(models["low"], models["high"], test)
        r = qm.interval(lo, hi, 0.0, idx)
        rows.loc[idx, "low_uncalibrated"], rows.loc[idx, "high_uncalibrated"] = r["low"], r["high"]
        print(f"D+{h}: fit on {models['rows']:,} rows (answers up to {models['last_target_date']:%Y-%m-%d}), "
              f"saved to models/test_fit/", flush=True)
    return rows


def walk_forward_test(features: pd.DataFrame) -> pd.DataFrame:
    test_months = walk_forward.months_of(features[features["split"] == "test"])
    warmup = math.ceil(Q["calibration_window_days"] / 30) + 1
    months = list(pd.period_range(test_months[0] - warmup, test_months[-1], freq="M"))
    out = []
    for h in SETTINGS["horizons"]:
        params, trees = tuned_params_and_trees(h)
        qt = qm.load_quantile(h)
        point = walk_forward.run(features, h, test_months, params, trees)
        preds = walk_forward.interval_predictions(features, h, months, params,
                                                  qt["lower_trees"], qt["upper_trees"])
        ranges = walk_forward.calibrate_monthly(preds, test_months)
        cover = ranges.groupby("month").apply(
            lambda g: pd.Series(qm.interval_scores(g["target"], g["low"], g["high"])))
        out.append(point.merge(cover[["coverage", "width_mean"]], left_on="month", right_index=True))
        print(f"D+{h}: walk-forward over {len(test_months)} test months done", flush=True)
    return pd.concat(out, ignore_index=True)


def main() -> None:
    features = pd.read_parquet(FEATURES_DIR / "features.parquet")

    rows = single_fit(features)
    scores = score_split(rows, models=ALL_MODELS)
    print("\n===== TEST YEAR, single final fit =====")
    print(show(scores, "horizon"), "\n")
    for h in SETTINGS["horizons"]:
        g = rows[rows["horizon"] == h].dropna(subset=["target"])
        s = qm.interval_scores(g["target"], g["low_uncalibrated"], g["high_uncalibrated"])
        print(f"D+{h} uncalibrated 80% range on test: coverage {s['coverage']:.3f}, "
              f"mean width {s['width_mean']:.1f}")

    d1 = rows[rows["horizon"] == 1].assign(season=lambda d: season_of(d["target_date"]))
    print("\nD+1 by season:")
    print(show(score_split(d1, group="season", models=ALL_MODELS), "season"), "\n")
    print("D+1 by station (MAE):")
    print(score_split(d1, group="station", models=ALL_MODELS)
          .pivot_table(index="station", columns="model", values="MAE").round(1).to_string(), "\n")

    wf = walk_forward_test(features)
    wf["best_baseline"] = wf[["persistence", "climatology"]].min(axis=1)
    for h, g in wf.groupby("horizon"):
        print(f"\n===== TEST YEAR, walk-forward D+{h} (monthly refit) =====")
        print(g.set_index("month")[["rows", "lightgbm", "persistence", "climatology", "coverage", "width_mean"]]
              .round(3).to_string())
    whole = wf.groupby("horizon").apply(lambda g: pd.Series({
        "rows": g["rows"].sum(),
        "lightgbm_MAE": (g["lightgbm"] * g["rows"]).sum() / g["rows"].sum(),
        "best_baseline_MAE": (g["best_baseline"] * g["rows"]).sum() / g["rows"].sum(),
        "months_won": f"{(g['lightgbm'] < g['best_baseline']).sum()}/{len(g)}",
        "range_coverage": (g["coverage"] * g["rows"]).sum() / g["rows"].sum(),
    }))
    print("\nWalk-forward, whole test year:")
    print(whole.to_string())

    scores.to_csv(FEATURES_DIR / "test_scores.csv", index=False)
    rows.to_parquet(FEATURES_DIR / "test_predictions.parquet", index=False)
    wf.to_csv(FEATURES_DIR / "test_walk_forward.csv", index=False)


if __name__ == "__main__":
    main()
