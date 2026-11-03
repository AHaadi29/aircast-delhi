"""
Phase 1, step 2d: download CAMS pollution forecasts from Open-Meteo (no API key).

    .venv\\Scripts\\python scripts/download_cams.py            # history + today's forecast
    .venv\\Scripts\\python scripts/download_cams.py --snapshot # only today's forecast (daily job)

  - hourly CAMS history for every station since Aug 2022   -> data/raw/cams/<city>/history_<year>.parquet
  - today's live forecast, tagged with its issue date      -> data/raw/cams/<city>/issued/<date>.parquet
  - daily means per station                                -> data/processed/cams_daily.parquet
                                                              data/processed/cams_issued_daily.parquet

Safe to re-run: finished years are skipped. Takes about a minute.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingest.cams import download_history, save_forecast_snapshot  # noqa: E402
from src.process.cams import build_daily_cams, build_issued_daily  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", action="store_true", help="only save today's forecast")
    parser.add_argument("--force", action="store_true", help="download finished years again")
    args = parser.parse_args()

    if not args.snapshot:
        print("[cams history]", flush=True)
        download_history(force=args.force)
        daily = build_daily_cams()
        print(f"\nDaily CAMS: {daily['date'].min().date()} -> {daily['date'].max().date()}, "
              f"{daily['cams_pm25'].notna().sum():,} station-days")
        by_year = daily.groupby(daily["date"].dt.year)["cams_pm25"].agg(["count", "mean", "max"])
        print(by_year.round(1).to_string())

    print("\n[cams forecast snapshot]", flush=True)
    save_forecast_snapshot()
    issued = build_issued_daily()
    if issued is not None:
        print(f"Saved snapshots: {issued['issued_date'].nunique()} issue date(s)")


if __name__ == "__main__":
    main()
