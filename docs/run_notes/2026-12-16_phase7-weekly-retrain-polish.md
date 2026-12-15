# Phase 7: GitHub, weekly retrain and polish (2026-12-16)

## GitHub
- Public repo: https://github.com/AHaadi29/aircast-delhi (created and pushed 2026-12-16 with `gh`).
- Secrets set from `.env`: OPENAQ_API_KEY, FIRMS_MAP_KEY, TELEGRAM_BOT_TOKEN (empty, so alerts are skipped).
- Daily job test run for issue date 2026-12-15 (manual, `issue_date` input): 38 s, 8 stations × 3 horizons,
  note "backfill: weather/CAMS forecasts are from the run day". D+1 PM2.5: Rohini 260, Punjabi Bagh 251,
  ITO 205, R.K. Puram 200, Okhla 186, Dwarka 184, Anand Vihar 181, Lodhi Road 91.
- Workflow actions moved to Node 24 versions (checkout@v7, setup-python@v7, cache@v6): no more warning.

## Weekly retrain (`python -m src.pipeline.weekly`, `.github/workflows/weekly.yml`)
History release `history-data` created from the local tables, then topped up by the first run:

| Table | Rows before | Rows after | Ends |
|---|---|---|---|
| pm25_hourly | 412,792 | 426,223 | 2026-12-15 |
| pm25_daily | 17,208 | 17,760 | 2026-12-15 |
| weather_daily | 2,840 | 2,906 | 2026-12-15 |
| fires_daily | 2,840 | 2,906 | 2026-12-15 |
| cams_daily | 12,448 | 12,784 | 2026-12-15 |

No duplicate rows. Days with PM2.5 from 1 Oct 2026: 53 (ITO) to 68 per station. The overlap refetch fixed
the old table's partial last days (e.g. fires on 10 Oct: 8 → 75).

Champion `lgbm-2026-11-08` (answers to 2026-10-06) vs challenger (same recipe, answers to 2026-11-17),
holdout 18 Nov - 15 Dec 2026, 203 rows per horizon (GitHub run):

| | Champion MAE | Challenger MAE |
|---|---|---|
| D+1 | 47.9 | 46.0 |
| D+2 | 56.1 | 45.6 |
| D+3 | 52.4 | 54.3 |
| Average | 52.1 | 48.6 |

Decision: promote (allowed up to 53.2 = 52.1 × 1.02). Refit on 10,269 rows per horizon (answers to
2026-12-15) → `lgbm-2026-12-16`. Starting range margins (log units): 0.063 / 0.053 / 0.055 (were ~0.12;
computed from the walk-forward over the last 90 days, now including Oct-Dec 2026).
These holdout MAEs are far above the test-year average (20-21) because late Nov - Dec is Delhi's worst
season; both models are scored on the same rows.

## Dashboard on Streamlit Cloud
`app/requirements.txt` (streamlit, pandas, pyarrow, plotly, numpy, pyyaml, python-dotenv). Checked in a
fresh Python 3.11 venv with only those packages: all 4 pages render with the real forecasts.db.

## README
Demo GIF from headless-Chrome screenshots (Forecast, Accuracy, Insights; 896×700, 205 KB), mermaid
architecture diagram, results, five findings, "keeping itself honest", limitations, run instructions.
