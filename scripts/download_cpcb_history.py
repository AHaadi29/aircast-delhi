"""
Phase 1, step 2b: fill the 2024 gap with CPCB's own files (via OpenCity).

    .venv\\Scripts\\python scripts/download_cpcb_history.py

For every station that has an `opencity_resource` id in stations.yaml:
  - downloads its 2024-25 CSV (about 10 MB)      -> data/raw/cpcb/csv/
  - converts it to the same layout as OpenAQ     -> data/raw/cpcb/<station>/<year>.parquet

Safe to re-run: CSVs already on disk are not downloaded again.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import STATIONS, get_city  # noqa: E402
from src.ingest.cpcb import convert_station_history, csv_path, download_csv, resource_urls  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="download again even if the CSV exists")
    args = parser.parse_args()

    urls: dict[str, dict[str, str]] = {}      # one catalogue request per city, only if needed
    for s in STATIONS:
        resource = s.get("opencity_resource")
        if not resource:
            print(f"[cpcb] {s['name']}: no opencity_resource in stations.yaml, skipping")
            continue
        if args.force or not csv_path(s["key"]).exists():
            dataset = get_city(s["city"])["opencity_dataset"]
            if dataset not in urls:
                urls[dataset] = resource_urls(dataset)
            download_csv(s["key"], urls[dataset][resource], force=args.force)
        saved = convert_station_history(s["key"])
        years = ", ".join(f"{year}: {n:,}" for year, n in saved.items())
        print(f"[cpcb] {s['name']:<18} PM2.5 readings saved  {years}")

    print("\nDone. Next: python scripts/plot_pm25_history.py")


if __name__ == "__main__":
    main()
