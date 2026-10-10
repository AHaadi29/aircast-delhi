"""
Phase 1, step 2c: download crop-fire hotspots from NASA FIRMS.

    .venv\\Scripts\\python scripts/download_fires.py

Needs FIRMS_MAP_KEY in .env. For the Punjab + Haryana box in settings.yaml:
  - downloads every fire hotspot since history_start, from two satellites
                                                               -> data/raw/firms/<satellite>/<year>.parquet
  - counts fires per day (IST)                                 -> data/processed/fires_daily.parquet

Safe to stop and re-run: finished years are skipped. The first run takes about 30 minutes,
mostly waiting: FIRMS allows a limited number of requests per 10 minutes and the script pauses by itself.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import SETTINGS  # noqa: E402
from src.ingest.firms import download_history  # noqa: E402
from src.process.fires import build_daily_fires  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=SETTINGS["history_start"], help="YYYY-MM-DD")
    parser.add_argument("--force", action="store_true", help="download finished years again")
    args = parser.parse_args()

    print("[fires]", flush=True)
    download_history(int(args.start[:4]), force=args.force)

    daily = build_daily_fires()
    print(f"\nDaily counts: {daily.index.min().date()} -> {daily.index.max().date()}")
    by_year = daily.groupby(daily.index.year)["fires"].agg(total="sum", busiest_day="max")
    print(by_year.to_string())
    print("\nSaved data/processed/fires_daily.parquet")


if __name__ == "__main__":
    main()
