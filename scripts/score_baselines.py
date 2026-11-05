"""
Phase 3: build the feature table and score the three baselines.

    .venv\\Scripts\\python scripts/score_baselines.py

  - features (one row per station, issue date, horizon) -> data/features/features.parquet
  - baseline scores on validation and test               -> printed, and saved to
                                                            data/features/baseline_scores.csv
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import FEATURES_DIR  # noqa: E402
from src.features.build import build_feature_table  # noqa: E402
from src.models.baselines import predict_all, score_split, season_of  # noqa: E402


def show(df: pd.DataFrame, index: str) -> str:
    table = df.pivot_table(index="model", columns=index, values="MAE").round(1)
    acc = df.pivot_table(index="model", columns=index, values="category_acc").mul(100).round(0)
    n = df.groupby(index)["n"].first().to_dict()
    return f"MAE (µg/m³):\n{table.to_string()}\n\nAQI category correct (%):\n{acc.to_string()}\n\nrows: {n}"


def main() -> None:
    features = build_feature_table()
    print(f"Feature table: {len(features):,} rows, {features.shape[1]} columns")
    print(features.groupby(["split", "horizon"]).size().unstack().to_string(), "\n")

    all_scores = []
    for split in ["validation", "test"]:
        rows = predict_all(features, split)
        scores = score_split(rows).assign(split=split)
        all_scores.append(scores)
        print(f"===== {split.upper()} =====")
        print(show(scores, "horizon"), "\n")

        d1 = rows[rows["horizon"] == 1].assign(season=lambda d: season_of(d["target_date"]))
        print(f"{split}, D+1 by season:")
        print(show(score_split(d1, group="season"), "season"), "\n")

    out = pd.concat(all_scores)
    out.to_csv(FEATURES_DIR / "baseline_scores.csv", index=False)
    print(f"Saved {FEATURES_DIR / 'baseline_scores.csv'}")


if __name__ == "__main__":
    main()
