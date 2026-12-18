"""
Phase 8: does one model for Delhi + Mumbai work, and does the Delhi model work in a
city it has never seen?

    .venv\\Scripts\\python scripts/two_city_test.py

Uses the same splits, the same tuned LightGBM settings (tuned on Delhi's validation year,
NOT re-tuned) and the same test window as Phase 4 (target days Oct 2025 to 6 Oct 2026).
Every model is fit once on train + validation and scored once on the test window:

  delhi_only   the Phase 4 recipe: trained on Delhi rows only
  mumbai_only  the same recipe on Mumbai rows only
  two_city     the same recipe on both cities' rows together
  (delhi_only on Mumbai rows = "zero-shot": a city the model never saw)

Then the 80% range, walk-forward over the test window like the daily pipeline, per city.

Honesty note: Delhi's test year was already scored once in Phase 4. Delhi's numbers here
are a second look, used only to check that adding Mumbai doesn't hurt Delhi. Mumbai's test
year is seen here for the first time. Nothing is tuned on these results.

Saves data/features/features_two_city.parquet, two_city_scores.csv, two_city_ranges.csv.
"""

import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CALENDAR_DIR, FEATURES_DIR, PROCESSED_DIR, RAW_DIR, SETTINGS, get_city  # noqa: E402
from src.features.build import build_features, load_weather_daily  # noqa: E402
from src.models import final, walk_forward  # noqa: E402
from src.models import quantile as qm  # noqa: E402
from src.models.baselines import MODELS, predict_all, score_split  # noqa: E402
from src.models.train import fit_lightgbm_fixed, predict_lightgbm  # noqa: E402
from src.models.tune import tuned_params_and_trees  # noqa: E402
from src.process.cams import daily_means  # noqa: E402
from src.process.clean import clean_station  # noqa: E402

CITIES = ["delhi", "mumbai"]
TEST_END = pd.Timestamp("2026-10-06")     # last target day of the Phase 4 test window
FITS = ["delhi_only", "mumbai_only", "two_city"]
Q = SETTINGS["models"]["quantiles"]


def clean_city(city: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Cleaned hourly + daily PM2.5 for one city's stations, and a coverage report."""
    hourly, daily, report = [], [], []
    keys = [s["key"] for s in get_city(city)["stations"]]
    if city == "delhi":
        # Delhi's cleaned tables from Phase 2 (its raw files may live in another checkout)
        ph = pd.read_parquet(PROCESSED_DIR / "pm25_hourly.parquet")
        pd_ = pd.read_parquet(PROCESSED_DIR / "pm25_daily.parquet")
        cleaned = {k: (ph[ph["station"] == k].drop(columns="station").set_index("datetime"),
                       pd_[pd_["station"] == k].drop(columns="station").set_index("date")) for k in keys}
    else:
        cleaned = {k: clean_station(k) for k in keys}
    for key, (h, d) in cleaned.items():
        if h.empty:
            continue
        hourly.append(h.reset_index().assign(station=key))
        daily.append(d.reset_index().assign(station=key))
        s = {"key": key}
        good = d["pm25"].dropna()
        by_year = good.groupby(good.index.year).size()
        report.append({"city": city, "station": s["key"], "good_days": len(good),
                       "first": good.index.min().date(), "last": good.index.max().date(),
                       **{str(y): int(by_year.get(y, 0)) for y in range(2019, 2027)}})
    return (pd.concat(hourly, ignore_index=True)[["station", "datetime", "pm25", "filled"]],
            pd.concat(daily, ignore_index=True)[["station", "date", "pm25", "valid_hours"]],
            pd.DataFrame(report))


def two_city_features() -> tuple[pd.DataFrame, pd.DataFrame]:
    parts = [clean_city(c) for c in CITIES]
    hourly = pd.concat([p[0] for p in parts], ignore_index=True)
    daily = pd.concat([p[1] for p in parts], ignore_index=True)
    report = pd.concat([p[2] for p in parts], ignore_index=True)
    cams = []
    for city in CITIES:
        files = sorted((RAW_DIR / "cams" / city).glob("history_*.parquet"))
        cams.append(daily_means(pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)))
    features = build_features(
        hourly=hourly, daily=daily, weather_daily=load_weather_daily(CITIES),
        fires=pd.read_parquet(PROCESSED_DIR / "fires_daily.parquet"),
        cams=pd.concat(cams, ignore_index=True),
        festivals=pd.read_csv(CALENDAR_DIR / "festivals.csv"),
        periods=pd.read_csv(CALENDAR_DIR / "special_periods.csv"),
    )
    features = features[features["target"].notna() & (features["target_date"] <= TEST_END)]
    return features.reset_index(drop=True), report


def single_fits(features: pd.DataFrame) -> pd.DataFrame:
    """Baselines + the three fits, scored on the test window."""
    rows = pd.concat([predict_all(features[features["city"] == c], "test") for c in CITIES])
    for h in SETTINGS["horizons"]:
        params, trees = tuned_params_and_trees(h)
        fit_on = final.fit_rows(features, h)               # train + validation only
        models = {
            "delhi_only": fit_lightgbm_fixed(fit_on[fit_on["city"] == "delhi"], params, trees),
            "mumbai_only": fit_lightgbm_fixed(fit_on[fit_on["city"] == "mumbai"], params, trees),
            "two_city": fit_lightgbm_fixed(fit_on, params, trees),
        }
        idx = rows.index[rows["horizon"] == h]
        for name, model in models.items():
            rows.loc[idx, name] = predict_lightgbm(model, rows.loc[idx])
        n = fit_on.groupby("city").size().to_dict()
        print(f"D+{h}: fit on Delhi {n.get('delhi', 0):,} + Mumbai {n.get('mumbai', 0):,} rows", flush=True)
    return rows


def ranges_by_city(features: pd.DataFrame) -> pd.DataFrame:
    """80% range of the two-city model, walk-forward with monthly refit + calibration."""
    test_months = walk_forward.months_of(features[features["split"] == "test"])
    warmup = math.ceil(Q["calibration_window_days"] / 30) + 1
    months = list(pd.period_range(test_months[0] - warmup, test_months[-1], freq="M"))
    out = []
    for h in SETTINGS["horizons"]:
        params, _ = tuned_params_and_trees(h)
        qt = qm.load_quantile(h)
        preds = walk_forward.interval_predictions(features, h, months, params, qt["lower_trees"], qt["upper_trees"])
        r = walk_forward.calibrate_monthly(preds, test_months)
        r["city"] = r["station"].map(features.drop_duplicates("station").set_index("station")["city"])
        for city, g in r.groupby("city"):
            s = qm.interval_scores(g["target"], g["low"], g["high"])
            out.append({"horizon": h, "city": city, "rows": len(g), **s})
        print(f"D+{h}: walk-forward ranges done", flush=True)
    return pd.DataFrame(out)


def main() -> None:
    features, report = two_city_features()
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    features.to_parquet(FEATURES_DIR / "features_two_city.parquet", index=False)
    print("===== Good PM2.5 days per station and year =====")
    print(report.to_string(index=False), "\n")
    print("Feature rows per city and split:")
    print(features.groupby(["city", "split"]).size().unstack().to_string(), "\n")

    rows = single_fits(features)
    rows["city_h"] = rows["city"] + " D+" + rows["horizon"].astype(str)
    scores = score_split(rows, group="city_h", models=MODELS + FITS)
    table = scores.pivot_table(index="city_h", columns="model", values="MAE")[MODELS + FITS].round(1)
    print("\n===== TEST WINDOW MAE (µg/m³), same rows for every model =====")
    print(table.to_string())
    cat = scores.pivot_table(index="city_h", columns="model", values="category_acc")[MODELS + FITS].round(3)
    print("\nAQI category right:")
    print(cat.to_string())
    mean_by_city = rows.dropna(subset=["target"]).groupby("city")["target"].mean().round(1)
    print("\nAverage real PM2.5 in the test window:", mean_by_city.to_dict())

    d1 = rows[(rows["horizon"] == 1) & (rows["city"] == "mumbai")]
    print("\nMumbai D+1 MAE by station:")
    print(score_split(d1, group="station", models=MODELS + FITS)
          .pivot_table(index="station", columns="model", values="MAE")[MODELS + FITS].round(1).to_string())

    ranges = ranges_by_city(features)
    print("\n===== 80% range, two-city model, walk-forward + calibration =====")
    print(ranges.round(3).to_string(index=False))

    scores.to_csv(FEATURES_DIR / "two_city_scores.csv", index=False)
    ranges.to_csv(FEATURES_DIR / "two_city_ranges.csv", index=False)
    report.to_csv(FEATURES_DIR / "two_city_coverage.csv", index=False)


if __name__ == "__main__":
    main()
