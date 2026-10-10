# Phase 2, step 1: cleaning report (2026-10-10)

Command: `.venv\Scripts\python scripts/clean_data.py`
Rules (`settings.yaml` -> cleaning): PM2.5 between 0 and 1,000, exactly 0 dropped, stuck sensor = same
value 12+ hours, fill gaps ≤ 3 hours, a day needs ≥ 16 valid hours.

| Station | Readings dropped (impossible or 0) | Hours measured | Stuck hours removed | Hours filled | Good days | Days with too few hours | First day | Last day |
|---|---|---|---|---|---|---|---|---|
| Anand Vihar | 12 | 20,908 | 48 | 799 | 883 | 128 | 2024-01-01 | 2026-10-07 |
| ITO | 2,291 | 26,304 | 0 | 388 | 1,101 | 1,734 | 2019-01-03 | 2026-10-07 |
| Lodhi Road | 1,801 | 33,600 | 0 | 2,109 | 1,425 | 1,410 | 2019-01-03 | 2026-10-07 |
| Punjabi Bagh | 14 | 22,465 | 0 | 550 | 950 | 61 | 2024-01-01 | 2026-10-07 |
| R.K. Puram | 31 | 22,650 | 0 | 477 | 958 | 53 | 2024-01-01 | 2026-10-07 |
| Dwarka Sector 8 | 35 | 35,967 | 0 | 2,029 | 1,532 | 1,303 | 2019-01-03 | 2026-10-07 |
| Rohini | 62 | 34,235 | 65 | 1,768 | 1,446 | 1,389 | 2019-01-03 | 2026-10-07 |
| Okhla Phase-2 | 51 | 35,574 | 17 | 1,917 | 1,493 | 1,342 | 2019-01-03 | 2026-10-07 |

"Days with too few hours" is large for the five older stations because it includes the whole
Nov 2022 to Dec 2023 hole and the thin 2021-22 period.

Outputs (git-ignored): `data/processed/pm25_hourly.parquet` (412,792 rows) and
`pm25_daily.parquet` (17,208 rows, 9,788 with a trusted average).

Daily PM2.5 across all good station-days: mean 100.8, median 70.8, min 5.7 (Okhla, 2025-07-14),
max 688.1 (Punjabi Bagh, 2024-11-18).

## Zero readings
Before the `drop_zero_readings` rule: every stuck run found was the value 0.0 (ITO 343 hours, Lodhi
Road 51), and 396 more zero-hours shorter than 12 hours remained (ITO 193, Lodhi Road 197, Okhla 4,
Dwarka 1, Rohini 1). The cleanest 1% of non-zero hours are about 7 µg/m³. After the rule: 0 zero-hours.

Other values dropped: negatives (Lodhi Road 957, mostly 2020; ITO 97) and readings above 1,000
(Lodhi Road 40, ITO 29).

## Not done yet in Phase 2
- Exploration notebooks and the 5-6 story charts (guide Section 16).
- Weather is not cleaned here: Open-Meteo history is already hourly, in IST and complete.
- Still missing from Phase 1: FIRMS fire counts and CAMS forecasts (needed for the fires chart and Phase 3).
