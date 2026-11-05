"""
Phase 4, step 1: train linear regression + LightGBM per horizon, and compare them
with the baselines on the VALIDATION year (Oct 2024 - Sep 2025).

    .venv\\Scripts\\python scripts/train_models.py

The test year is not touched here. We look at it once, after every choice is made.
Needs data/features/features.parquet (run scripts/score_baselines.py first).
Scores are saved to data/features/model_scores_validation.csv.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.score_baselines import show  # noqa: E402
from src.config import FEATURES_DIR, SETTINGS  # noqa: E402
from src.models.baselines import MODELS, predict_all, score_split, season_of  # noqa: E402
from src.models.train import importance, train_horizon  # noqa: E402

ALL_MODELS = MODELS + ["linear", "lightgbm"]


def main() -> None:
    features = pd.read_parquet(FEATURES_DIR / "features.parquet")
    rows = predict_all(features, "validation")          # baselines for the validation year

    for h in SETTINGS["horizons"]:
        result = train_horizon(features, h)
        pred = result["valid_pred"]
        rows.loc[pred.index, ["linear", "lightgbm"]] = pred[["linear", "lightgbm"]]
        booster = result["lightgbm"]
        print(f"D+{h}: LightGBM stopped at {booster.best_iteration} trees")
        if h == 1:
            top = importance(booster).head(15).round(1)
            print("\nD+1 LightGBM, top features (% of total gain):")
            print(top.to_string(), "\n")

    scores = score_split(rows, models=ALL_MODELS)
    print("===== VALIDATION (Oct 2024 - Sep 2025) =====")
    print(show(scores, "horizon"), "\n")

    d1 = rows[rows["horizon"] == 1].assign(season=lambda d: season_of(d["target_date"]))
    print("D+1 by season:")
    print(show(score_split(d1, group="season", models=ALL_MODELS), "season"), "\n")
    print("D+1 by station (MAE):")
    by_station = score_split(d1, group="station", models=ALL_MODELS)
    print(by_station.pivot_table(index="station", columns="model", values="MAE").round(1).to_string())

    scores.to_csv(FEATURES_DIR / "model_scores_validation.csv", index=False)


if __name__ == "__main__":
    main()
