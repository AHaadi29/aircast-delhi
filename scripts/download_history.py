"""
Phase 1, step 2: download all the history we train on.

Run from the project folder (after find_openaq_stations.py --write):

    .venv\\Scripts\\python scripts/download_history.py

Downloads, for every active city:
  - hourly PM2.5 + PM10 per station from the OpenAQ S3 archive -> data/raw/openaq/<station>/
  - hourly weather for the city from Open-Meteo               -> data/raw/weather/<city>/

It's safe to stop (Ctrl+C) and re-run: finished years are skipped.
Expect roughly 10-30 minutes the first time, depending on your internet.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import SETTINGS, STATIONS  # noqa: E402
from src.ingest.openaq import download_station_history  # noqa: E402
from src.ingest.weather import download_history_to_parquet  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=SETTINGS["history_start"], help="YYYY-MM-DD")
    parser.add_argument("--only", choices=["pollution", "weather"], help="download just one kind")
    args = parser.parse_args()
    start_year = int(args.start[:4])

    if args.only != "weather":
        missing = [s["key"] for s in STATIONS if not s.get("openaq_id")]
        if missing:
            print(f"These stations have no openaq_id yet and will be skipped: {missing}")
            print("Run scripts/find_openaq_stations.py --write first.\n")
        for s in STATIONS:
            if s.get("openaq_id"):
                print(f"[pollution] {s['name']} (OpenAQ {s['openaq_id']})")
                download_station_history(s["key"], int(s["openaq_id"]), start_year)

    if args.only != "pollution":
        print("\n[weather]")
        download_history_to_parquet(args.start)

    print("\nDone. Next: python scripts/plot_pm25_history.py")


if __name__ == "__main__":
    main()
