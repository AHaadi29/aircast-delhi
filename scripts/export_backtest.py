"""
Save a small copy of the test-year forecasts for the dashboard's accuracy page.

    .venv\Scripts\python scripts/export_backtest.py

The full prediction file is git-ignored (data/features/), but the hosted dashboard
needs the test-year results, so a slim CSV goes into app/data/ (committed).
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import FEATURES_DIR, ROOT  # noqa: E402

OUT = ROOT / "app" / "data" / "backtest_test_year.csv"


def main() -> None:
    rows = pd.read_parquet(FEATURES_DIR / "test_predictions.parquet")
    slim = rows[["station", "horizon", "issue_date", "target_date", "target", "lightgbm", "persistence"]]
    slim = slim.rename(columns={"target": "actual", "lightgbm": "forecast"}).dropna(subset=["actual", "forecast"])
    slim[["actual", "forecast", "persistence"]] = slim[["actual", "forecast", "persistence"]].round(1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    slim.to_csv(OUT, index=False, date_format="%Y-%m-%d")
    print(f"Saved {len(slim):,} rows to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
