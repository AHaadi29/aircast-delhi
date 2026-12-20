# AirCast Delhi: context for Claude

## What this project is
An ML system that forecasts daily PM2.5 / AQI for Delhi monitoring stations
1-3 days ahead (D+1, D+2, D+3), explains *why* (SHAP), checks its own accuracy
publicly, and sends Telegram alerts. Designed to be multi-city later
(Mumbai, Bengaluru, Kolkata, Lucknow are configured but inactive).

- Full design: `docs/AQI_Forecaster_Guide.md` (architecture, data sources, features,
  models, evaluation, build plan in Section 16). Read the relevant section before building.
- What has been built and why: `docs/LEARNING_LOG.md`.

## The person you're working with
Abdulhaadi: basic Python, **new to ML**. This is a resume project he must be able to
explain in interviews as if he built it himself. So:
- Before each step: say what we're building, where it sits in the architecture, and why.
- Explain new concepts in plain words. Keep explanations short.
- After finishing a step, add an entry to `docs/LEARNING_LOG.md` in the same style
  (Files / What / Why / Concept / Interview check), and end with one check question.

## Status
- Phase 0 (setup): done. 2 commits.
- **Phase 1 (get the data): done for now, committed 2026-10-10.** `pytest -q` → 40 passed.
  Numbers: `docs/run_notes/2026-10-10_phase1-download.md`.
  - Two PM2.5 sources: OpenAQ (2019-22 partial, Feb 2025 onward, and the daily updates) and CPCB
    files from OpenCity (all of 2024 and 2025, `src/ingest/cpcb.py`). They agree reading for
    reading in 2025. **Always load history with `load_station_readings()`** (`src/ingest/readings.py`),
    which joins both and removes the overlap.
  - CPCB file timestamps say `+0000` but are really IST; the loader handles it.
  - Readings are every 15 minutes, not hourly; use `hourly_mean()` before counting hours.
  - **Accepted hole:** Nov 2022 to Dec 2023 has no PM2.5 anywhere we found (Abdulhaadi's decision).
    OpenCity's 2017-2023 files are the AQI index, not PM2.5; kept in `data/raw/external/`, unused.
  - Optional later: stitch OpenAQ sibling ids to recover 2019-22 at Anand Vihar, Punjabi Bagh,
    R.K. Puram and ITO (ids in the run notes). Not needed to start Phase 2.
- **Fires (guide Phase 1): downloaded 2026-10-10.** `src/ingest/firms.py`, `src/process/fires.py`,
    `scripts/download_fires.py` → `data/processed/fires_daily.parquet`.
  - Two satellites (Suomi-NPP + NOAA-20); **use the `fires` column** (higher of the two per IST day).
    Suomi-NPP alone has outages that look like zero fires (e.g. 28 Apr to 2 Jun 2026).
  - FIRMS quota is 5,000 transactions per 10 minutes; the downloader waits by itself. A full
    re-download takes about 30 minutes. Never print a FIRMS URL: the key is in it.
- **CAMS (guide Phase 1): downloaded 2026-11-04.** `src/ingest/cams.py`, `src/process/cams.py`,
    `scripts/download_cams.py` → `data/processed/cams_daily.parquet` (8 stations, Aug 2022 onward).
    Numbers: `docs/run_notes/2026-11-04_phase1-cams.md`.
  - Open-Meteo's CAMS history is "best available" (close to same-day), not as issued 1-3 days ahead:
    an **optimistic** baseline. Label it so.
  - `scripts/download_cams.py --snapshot` saves the live forecast with its issue date
    (`cams_issued_daily.parquet`, with `lead_days`). Run it daily to build an honest archive.
  - In winter CAMS is about 80 µg/m³ too low (correlation 0.7); in monsoon it is too high.
- **Phase 2 (clean and explore): done 2026-10-10.** `pytest -q` → 58 passed.
  - `src/process/clean.py` + `scripts/clean_data.py` write `data/processed/pm25_hourly.parquet` and
    `pm25_daily.parquet` (9,788 good station-days). Report: `docs/run_notes/2026-10-10_phase2-cleaning.md`.
  - Exactly-0 readings are sensor faults; `drop_zero_readings` in `settings.yaml` removes them.
  - Notebooks 01-03 in `notebooks/`, 9 charts in `docs/figures/`, shared style in
    `src/utils/plotting.py`. Findings and numbers: `docs/run_notes/2026-10-10_phase2-fires-and-charts.md`.
  - To run notebooks, put the venv first on PATH (activate it). Otherwise the kernel starts
    Anaconda's Python and dies with "Bad file descriptor".
- **Phase 3 (features + baselines): done 2026-11-05.** `pytest -q` → 77 passed.
  - `src/features/build.py` → `data/features/features.parquet`: one row per station × 6 AM issue date ×
    horizon (29,349 rows). History features use only data before 6 AM; weather/calendar/CAMS describe
    the target day. `HISTORY_COLUMNS` are checked by the no-leakage test in `tests/test_features.py`.
  - Splits by target date in `settings.yaml` (train ≤ Sep 2024, validation to Sep 2025, test after).
  - `src/models/baselines.py` + `scripts/score_baselines.py`. Test MAE D+1/D+2/D+3: persistence
    29.8/32.7/34.4, climatology 31.1/31.1/30.8, CAMS 57.8/58.0/58.5. Results table is in `README.md`.
    Numbers: `docs/run_notes/2026-11-05_phase3-features-baselines.md`.
  - Not built: `pm10_last24h` (no PM10 in cleaned data), `blh_min` (not downloaded).
- **Phase 4 (train the model): done 2026-11-08.**
  - **Step 1 done 2026-11-06** (`pytest -q` → 82 passed): `src/models/train.py` (ridge + LightGBM per
    horizon on `log(1 + PM2.5)`, early stopping on validation) and `scripts/train_models.py`.
    Validation MAE D+1/D+2/D+3: LightGBM 25.4/27.1/27.9, linear 38.7/39.3/40.7, best baseline
    32.8/36.9/37.0. Numbers: `docs/run_notes/2026-11-06_phase4-first-models.md`.
  - **The test year has not been used for any model yet.** Keep it locked until the final fit.
  - **Step 2 done 2026-11-06** (`pytest -q` → 85 passed): Optuna, `src/models/tune.py` +
    `scripts/tune_lightgbm.py` → `config/lightgbm_tuned.yaml` (best settings + trees per horizon; load
    with `load_tuned(h)`). Validation split by month: stopping months vs scoring months (settings.yaml).
    Scoring-month MAE: tuned 27.8/29.5/29.7, starting settings 29.6/30.4/31.2, best baseline 35.8/38.6/38.6.
    Numbers: `docs/run_notes/2026-11-06_phase4-tuning.md`.
  - **Step 3 done 2026-11-06** (`pytest -q` → 88 passed): walk-forward over the validation year,
    `src/models/walk_forward.py` + `scripts/walk_forward.py` (monthly refit, tuned settings, gap so
    training answers are known at issue time). LightGBM wins 10/11/10 of 12 months; whole-year MAE
    23.6/25.0/27.3 vs best baseline 32.5/35.0/36.3. Losses only in monsoon (~1 µg/m³); November is hardest.
    Numbers: `docs/run_notes/2026-11-06_phase4-walk-forward.md`.
  - **Step 4 done 2026-11-08** (`pytest -q` → 95 passed): uncertainty ranges, `src/models/quantile.py` +
    `scripts/quantile_models.py` → `config/lightgbm_quantile.yaml` (tree counts per horizon for the
    10th/90th percentile models). One fit on train under-covers (~70%); walk-forward with monthly refit +
    calibration on the last 90 known days (`walk_forward.interval_predictions` / `calibrate_monthly`)
    covers 79.4/79.9/80.3% (target 80%). **Use the walk-forward method in the daily pipeline.**
    Numbers: `docs/run_notes/2026-11-08_phase4-quantiles.md`.
  - **Step 5 done 2026-11-08** (`pytest -q` → 97 passed): final fit on train + validation, scored ONCE on
    the test year. `src/models/final.py` + `scripts/final_test.py`. **The test year is now used: don't tune
    against it.** Test MAE D+1/D+2/D+3: LightGBM 20.1/20.9/21.2, linear 24.5/25.0/25.2, best baseline
    29.8/31.1/30.8; walk-forward wins 13/13 months, 80% range covers 79.6/79.8/79.1%. README table filled.
    Models saved to `models/model_d{h}[_low|_high].txt` (git-ignored, ~15 MB; load with `final.load_models(h)`).
    Numbers: `docs/run_notes/2026-11-08_phase4-final-test.md`.
  - **Step 6 done 2026-11-08** (`pytest -q` → 101 passed): SHAP, `src/models/explain.py` +
    `scripts/explain_test.py`. `explain.explain(model, rows)` gives each forecast plain-English reasons
    (pushes in %, grouped into 14 groups in `explain.GROUPS`); chart `docs/figures/shap_importance.png`.
    Worst 20 D+1 misses: 19 under-forecasts, clustered on the day after Diwali 2025 and 13-14 Dec 2025 smog.
    Numbers: `docs/run_notes/2026-11-08_phase4-shap-worst-days.md`.
- **Phase 4: done.**
- **Phase 5 (make it live): built 2026-11-08** (`pytest -q` → 110 passed). `python -m src.pipeline.daily`
  fetches recent data (`live_data.py`), builds rows with the training `build_features` (`forecast.py`),
  forecasts with range + reasons, saves to `forecasts/forecasts.db` (`store.py`: runs, forecasts, actuals,
  cams, `verification` view). Live models: `python -m src.pipeline.retrain` refits on ALL rows →
  `models/model_d{h}[_low|_high].txt` + `models/live_meta.yaml` (committed, ~15 MB); test-scored models are in
  `models/test_fit/` (git-ignored). First stored run: issue date 2026-11-07 (backfill).
  Numbers: `docs/run_notes/2026-11-08_phase5-daily-pipeline.md`.
  - OpenAQ API timestamps: use `datetimeTo` (matches the archive).
  - The `.env` lives in the main checkout; from a worktree, load it first (`load_dotenv('../../../.env')`).
  - `.github/workflows/daily.yml` runs at 06:15 IST. Repo is **public: github.com/AHaadi29/aircast-delhi**
    (since 2026-12-16), secrets OPENAQ_API_KEY, FIRMS_MAP_KEY, TELEGRAM_BOT_TOKEN (empty) are set. Manual run
    with a past date: Actions → daily forecast → Run workflow → issue_date (needed before 6 AM IST).
  - `gh` (GitHub CLI) is installed at `C:\Program Files\GitHub CLI\gh.exe`, logged in as AHaadi29.
- **Phase 6 (dashboard + alerts): built 2026-11-08** (`pytest -q` → 121 passed).
  - Dashboard: `streamlit run app/streamlit_app.py` (menu) + `app/views.py` (4 pages as functions) +
    `src/dashboard/queries.py`. Reads forecasts.db, `app/data/backtest_test_year.csv`
    (`scripts/export_backtest.py`), `docs/figures/`. AppTest smoke test per page in `tests/test_dashboard.py`.
    Preview config: `.claude/launch.json` ("dashboard").
  - Telegram: `src/alerts/telegram.py` (commands, alert rule, subscribers in git-ignored
    `forecasts/subscribers.db`), called by the daily job; `python -m src.alerts.bot` for instant replies.
    **Inactive: no bot token yet** (TELEGRAM_BOT_TOKEN in .env and as a GitHub secret).
  Numbers: `docs/run_notes/2026-11-08_phase6-dashboard-telegram.md`.
- **Phase 7 (polish): built 2026-12-16** (`pytest -q` → 131 passed).
  Numbers: `docs/run_notes/2026-12-16_phase7-weekly-retrain-polish.md`.
  - Weekly retrain: `src/pipeline/history.py` (top up the 5 history tables: pm25_hourly, pm25_daily,
    weather_daily, fires_daily, cams_daily) + `src/pipeline/weekly.py` (champion vs challenger, log in
    `models/retrain_log.csv`) + `.github/workflows/weekly.yml` (Mon 04:00 IST). Settings: `weekly_retrain`.
    **The history tables live as the GitHub release `history-data`** (public, re-uploaded every week); get
    them with `gh release download history-data --dir data/processed`. Local `data/processed` is older.
  - First run 2026-12-16: challenger 48.6 vs champion 52.1 (18 Nov-15 Dec) → promoted; live model
    `lgbm-2026-12-16`, trained on answers up to 2026-12-15.
  - README rewritten (demo GIF `docs/figures/dashboard_demo.gif`, mermaid diagram, findings, limitations).
    LinkedIn draft: `docs/linkedin_post.md`. Dashboard has its own `app/requirements.txt` for Streamlit Cloud.
- **Dashboard deployed 2026-12-19: https://aircast-india.streamlit.app** (Streamlit Community Cloud, signed in
  as ahaadi29 via GitHub; repo main, `app/streamlit_app.py`, Python 3.11, no secrets). It redeploys on every push,
  and the bot's daily commits refresh its forecasts.db. Link is in README + `docs/linkedin_post.md`.
- Next: the full from-zero ML course for Abdulhaadi (small lessons, check understanding). Optional: Telegram bot
  via @BotFather → set TELEGRAM_BOT_TOKEN secret.
- **Phase 8 (Mumbai): live 2026-12-19** (`pytest -q` → 140 passed). `active_cities: [delhi, mumbai]`; ONE shared
  LightGBM (station is the only location feature), `lgbm-2026-12-19`. Numbers: `docs/run_notes/2026-12-19_phase8-mumbai.md`.
  - `CITY_OF` / `FIRE_CITIES` in `src/config.py`; fire features empty outside `crop_fire_smoke: true` cities;
    weather/CAMS per city (weather_daily has a `city` column); range margin per city in `live_meta.yaml`.
  - Mumbai has NO PM2.5 Nov 2022 - Jan 2025 (OpenAQ empty; OpenCity now behind a Cloudflare check: don't bypass).
  - Mumbai sensors send 985 / 999.99 / 0 as error codes: `cleaning.error_values` + `drop_tainted_hours`.
  - Test window: shared model Mumbai 10.5/11.3/11.7 vs persistence 11.3/12.9/14.0; Delhi 20.3/21.5/21.7
    (was 20.1/20.9/21.2). Delhi's test year has now been looked at twice: still don't tune on it.
  - `scripts/two_city_test.py` needs Mumbai raw data (`data/raw/openaq/<mumbai station>`), only in this worktree.
- **First live two-city run checked (issue date 2026-12-19):** 16/16 stations, Mumbai on the dashboard; Mumbai's CAMS
  request timed out, so since 2026-12-20 weather and CAMS go through `src/ingest/open_meteo.py` (3 tries; `pytest -q` → 147 passed).
  Streamlit puts the app to sleep when nobody visits: open it and click the wake-up button before sharing it.
- **Full start-to-end walkthrough written 2026-12-18: `docs/WALKTHROUGH.md`** (tools and why, every phase,
  one forecast traced end to end, numbers cheat sheet, bug stories, limitations, interview Q&A). First live
  check (issued 15 Dec for 16 Dec): model MAE 17.5 vs persistence 100.2, 8/8 inside the range.
- **How Abdulhaadi wants to work now (2026-11-06):** keep building to the end with short, plain updates
  (no per-step concept lessons). When the project is done, give one full start-to-end walkthrough of every
  part, built from LEARNING_LOG.md and the run notes. Keep writing those as before.

## Environment and rules
- Windows. Python **3.11** venv in `.venv`; always use `.venv\Scripts\python`.
  (3.14 is also installed but LightGBM/SHAP have no wheels for it.)
- Never create, read aloud or edit `.env` (API keys: OPENAQ_API_KEY, FIRMS_MAP_KEY).
- Never commit data: `data/raw`, `data/processed`, `data/features` are git-ignored.
- Settings live in `config/settings.yaml` and `config/stations.yaml`; don't hard-code numbers.
- Time zone: convert everything to IST (Asia/Kolkata) during ingestion/cleaning.
- Time-series rule: split train/validation/test **by date, never randomly**; features may
  only use information known at 6 AM IST on the forecast day (no leakage).
- Add tests in `tests/` for new logic; `pytest -q` must pass before committing.

## Hand-off to Cowork (explanations happen there)
Abdulhaadi builds here in Claude Code and goes to Claude Cowork for deeper explanations.
Cowork reads this folder directly, so leave a clear trail:
- After each step, update `docs/LEARNING_LOG.md` and the **Status** section above.
- Commit after each finished step with a descriptive message (Cowork reads `git log`).
- Save important command output (coverage reports, match tables, model scores) to
  `docs/run_notes/<date>_<step>.md` so it can be reviewed later.
