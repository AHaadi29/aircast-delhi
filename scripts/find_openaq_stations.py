"""
Phase 1, step 1: find the real OpenAQ id for each station in config/stations.yaml.

Run from the project folder:

    .venv\\Scripts\\python scripts/find_openaq_stations.py           (preview only)
    .venv\\Scripts\\python scripts/find_openaq_stations.py --write   (also update stations.yaml)

What it does:
  1. Asks the OpenAQ API for every PM2.5 location within 25 km of each city centre.
  2. Saves that full list to config/openaq_candidates_<city>.csv, so you can see
     every station that exists (useful when picking stations for new cities).
  3. Matches each of our stations to the closest, best-named, longest-running
     OpenAQ location, and prints a table so you can check the matches.
  4. With --write, fills in `openaq_id` in stations.yaml, keeping all comments.
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ACTIVE_CITIES, ROOT, get_city  # noqa: E402
from src.ingest.openaq import fetch_locations_near, match_station  # noqa: E402

STATIONS_FILE = ROOT / "config" / "stations.yaml"


def set_openaq_id(yaml_text: str, station_key: str, openaq_id: int) -> str:
    """Replace the `openaq_id:` value inside one station's block only.

    We edit the text instead of re-saving the YAML, because re-saving would
    delete all the explanatory comments in the file.
    """
    lines = yaml_text.splitlines(keepends=True)
    inside = False
    for i, line in enumerate(lines):
        if re.match(rf"\s*- key: {re.escape(station_key)}\s*$", line):
            inside = True
        elif inside and re.match(r"\s*- key: ", line):
            break  # reached the next station without finding the field
        elif inside and re.match(r"\s*openaq_id:", line):
            indent = line[: len(line) - len(line.lstrip())]
            comment = "   # set by find_openaq_stations.py\n"
            lines[i] = f"{indent}openaq_id: {openaq_id}{comment}"
            break
    return "".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="update config/stations.yaml")
    parser.add_argument("--max-km", type=float, default=2.0,
                        help="how far an OpenAQ location may be from our coordinates")
    args = parser.parse_args()

    yaml_text = STATIONS_FILE.read_text(encoding="utf-8")

    for city_key in ACTIVE_CITIES:
        city = get_city(city_key)
        print(f"\n=== {city['name']}: searching 25 km around ({city['lat']}, {city['lon']}) ===")
        candidates = fetch_locations_near(city["lat"], city["lon"])
        out_csv = ROOT / "config" / f"openaq_candidates_{city_key}.csv"
        candidates.sort_values("name").to_csv(out_csv, index=False)
        print(f"Found {len(candidates)} PM2.5 locations -> saved list to {out_csv.name}\n")

        print(f"{'our station':<18} {'openaq_id':>9}  {'km':>4}  {'data from':<10} {'to':<10}  openaq name")
        print("-" * 95)
        for station in city["stations"]:
            best = match_station(station, candidates, max_km=args.max_km)
            if best is None:
                print(f"{station['name']:<18} {'-':>9}  no location within {args.max_km} km, check the CSV")
                continue
            print(f"{station['name']:<18} {best['openaq_id']:>9}  {best['distance_km']:>4.1f}  "
                  f"{str(best['first_utc'])[:10]:<10} {str(best['last_utc'])[:10]:<10}  {best['name']}")
            yaml_text = set_openaq_id(yaml_text, station["key"], int(best["openaq_id"]))

    if args.write:
        STATIONS_FILE.write_text(yaml_text, encoding="utf-8")
        print("\nUpdated config/stations.yaml")
    else:
        print("\nPreview only. Re-run with --write to save these ids into stations.yaml")


if __name__ == "__main__":
    main()
