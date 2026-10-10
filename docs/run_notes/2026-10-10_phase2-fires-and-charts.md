# Fires download and exploration charts (2026-10-10)

## Fires (`scripts/download_fires.py`)
Box (settings.yaml -> fire_bbox): Punjab + Haryana. Two satellites, VIIRS on Suomi-NPP and NOAA-20,
2019-01-01 to 2026-10-10. Raw hotspots in `data/raw/firms/<satellite>/<year>.parquet` (git-ignored).

Hotspots downloaded (all confidence levels):

| Year | Suomi-NPP | NOAA-20 |
|---|---|---|
| 2019 | 99,048 | 100,053 |
| 2020 | 119,466 | 121,904 |
| 2021 | 132,166 | 133,122 |
| 2022 | 99,056 | 101,995 |
| 2023 | 73,791 | 76,920 |
| 2024 | 66,928 | 70,414 |
| 2025 | 49,521 | 49,340 |
| 2026 (to 10 Oct) | 9,929 | 36,832 |

Daily count used by the project = higher of the two satellites, nominal + high confidence only, by IST day:

| Year | Total fires | Busiest day |
|---|---|---|
| 2019 | 104,351 | 5,118 |
| 2020 | 122,776 | 5,374 |
| 2021 | 136,923 | 6,658 |
| 2022 | 104,706 | 4,344 |
| 2023 | 78,264 | 3,322 |
| 2024 | 67,977 | 3,303 |
| 2025 | 49,050 | 2,764 |
| 2026 (to 10 Oct) | 29,111 | 2,358 |

**Satellite outages:** on 527 "busy" days (200+ fires on either satellite), Suomi-NPP reported zero on 32:
2023-11-02, 2024-05-31 to 06-03, 2024-11-04 to 11-06, 2025-11-12, and most of 2026-04-29 to 05-28.
NOAA-20 reported zero on none. On the other 495 busy days the two correlate at 0.85 (median ratio 1.0).
Example: 9 May 2026, Suomi-NPP 0, NOAA-20 2,358.

**Quota:** FIRMS allows 5,000 transactions per 10 minutes; a 5-day request over this box costs about 10.
The full two-satellite history needs roughly three quota windows (about 30 minutes, mostly waiting).

## Exploration (notebooks 01-03)
City value = median station per day. Charts saved in `docs/figures/`.

| Chart | File | Result |
|---|---|---|
| By station (681 days when all 8 reported, Jan 2024 to Oct 2026) | `pm25_by_station_delhi.png` | Lodhi Road 78, ITO 100, Okhla 101, Dwarka 107, R.K. Puram 114, Punjabi Bagh 115, Rohini 121, Anand Vihar 128 |
| By hour | `pm25_by_hour_delhi.png` | Winter (Nov-Jan): max 252 at 23:00, min 148 at 16:00. Monsoon (Jul-Sep): 33 to 44 all day |
| Around Diwali (2019, 2020, 2021, 2024, 2025) | `pm25_around_diwali_delhi.png` | Median year: 125 in days -7 to -2, 278 on days 0 to +1 (2.2x), peak 301 on day +1 |
| By wind speed (704 days, Oct-Feb) | `pm25_by_wind_speed_delhi.png` | under 4 km/h: 220 (43 days); 4-6: 194 (155); 6-8: 171 (223); 8-10: 151 (150); 10-13: 131 (92); over 13: 107 (41). Correlation -0.33 |
| Rain, Oct-Feb (table in notebook 02) | none | Rain of 2 mm or more: 112 (48 days). Dry: 170 (656 days) |
| Fires by month (average of 2019-2025) | `fires_by_month.png` | Peaks in May and in Oct-Nov |
| Autumn 2024, fires and PM2.5 | `fires_vs_pm25_2024.png` | Two panels, shared dates |
| PM2.5 by yesterday's fires and wind direction (286 Oct-Nov days) | `pm25_by_fires_and_wind.png` | See below. Correlation, yesterday's fires vs PM2.5: 0.35 |

PM2.5 by fire level and wind direction (number of days in brackets):

| Fires the day before | Wind from the north-west | Wind from elsewhere |
|---|---|---|
| under 100 | 109 (37) | 71 (14) |
| 100 to 500 | 160 (86) | 151 (49) |
| over 500 | 209 (65) | 162 (35) |

Correlation of the 3-day fire average with PM2.5 by year (Oct-Nov): 2019 0.62, 2020 0.72, 2021 0.52,
2022 -0.03 (few days of PM2.5), 2024 0.40, 2025 0.48.

## Running the notebooks
Activate the venv first (`.venv\Scripts\activate`), then open Jupyter. Without it, the notebook kernel
starts Anaconda's Python instead of the project's and fails with "Bad file descriptor".
