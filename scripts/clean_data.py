"""
Phase 2, step 1: clean the raw PM2.5 readings.

    .venv\\Scripts\\python scripts/clean_data.py

Reads data/raw/ (OpenAQ + CPCB), applies the rules in settings.yaml -> cleaning,
and saves data/processed/pm25_hourly.parquet and pm25_daily.parquet.
Prints a report of what was removed, filled and kept for each station.

Safe to re-run any time: raw files are never changed.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.process.clean import clean_all  # noqa: E402


def main() -> None:
    report = clean_all()
    print(report.to_string(index=False))
    print("\nSaved data/processed/pm25_hourly.parquet and pm25_daily.parquet")


if __name__ == "__main__":
    main()
