# Phase 5: the daily pipeline (2026-11-08)

`pytest -q` → 110 passed.

## What runs every morning (`python -m src.pipeline.daily`)
1. **Fetch** (`src/pipeline/live_data.py`), recent data only:
   - PM2.5, last 10 days, OpenAQ API v3 (`fetch_recent_readings`, newest PM2.5 sensor per location)
   - weather forecast for the next 3 days (Open-Meteo), fires for the last 5 days (FIRMS NRT,
     both satellites), CAMS forecast (Open-Meteo), calendar CSVs
2. **Clean** with the same `clean_hourly` / `daily_average` as training. Hours from 6 AM on the issue date
   are dropped (no leakage even when the job runs late). Partial days (today, and the first day of the
   window) are not used as daily means.
3. **Features** with the same `build_features` as training (`src/pipeline/forecast.py`).
4. **Forecast** with the live LightGBM models, plus the 80% range and plain-English SHAP reasons.
5. **Save** to `forecasts/forecasts.db` (SQLite, `src/pipeline/store.py`): runs, forecasts, actuals,
   the live CAMS forecast (honest CAMS archive), and a `verification` view (error, inside range).
6. **Verify:** each run stores the real daily PM2.5 of the past week, so older forecasts get their error.

If a source fails, that part is empty, a note is stored, and the run is marked `degraded`.
The job refuses to run before 6 AM IST unless `--allow-early`.

## Checks done
- OpenAQ archive timestamps are the END of each 15-minute period: for 1 Oct 2026 at Anand Vihar,
  99% of archive values match the API's `datetimeTo`, 76% `datetimeFrom`. The live code uses `datetimeTo`.
- The API's latest reading lagged real time by ~2 hours (01:45 IST run: newest reading 23:15).
- Dry run for issue date 2026-11-07: all 8 stations × 3 horizons, every history feature filled, no
  source failed. 3 Nov 2026 has no PM2.5 at any station (an OpenAQ gap); lags handle it as missing.
- First stored run: issue date 2026-11-07, marked `degraded` only because it is a backfill (its
  weather/CAMS forecasts are from 8 Nov). Rohini D+1: 217 µg/m³ (AQI 375, Very Poor), range 92-346.

## Live models (`src/pipeline/retrain.py`)
- Refit on every row (train + validation + test, 9,783 rows per horizon, answers up to 2026-10-06),
  tuned settings. Saved as `models/model_d{h}[_low|_high].txt` (~15 MB, committed for GitHub Actions)
  and `models/live_meta.yaml` (version `lgbm-2026-11-08`).
- Starting range margins (walk-forward over the last months): +0.122 / +0.122 / +0.120 log units.
  Once 30+ live forecasts per horizon are verified in the last 90 days, live misses set the margin.
- The test-scored models moved to `models/test_fit/` (git-ignored).

## GitHub Actions (`.github/workflows/daily.yml`)
Runs at 06:15 IST daily (and on demand), installs `requirements-daily.txt`, runs the job, commits
`forecasts.db`. **Not active yet:** the project has no GitHub remote. To switch it on: create the GitHub
repo, push, and add the secrets `OPENAQ_API_KEY` and `FIRMS_MAP_KEY`.

## Known limits
- Live weather and CAMS are forecasts; training used actual weather and near-same-day CAMS, so live
  accuracy will be a bit worse than the test score (guide 10.5). The verification table will show by how much.
- Training data ends 2026-10-06. Refreshing the history and retraining (the weekly job, guide 12.2) is
  not built yet; it needs the history downloads, which don't run on GitHub Actions.
- `festivals.csv` must be extended each year; the run adds a note when it runs out.
