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
- **Not downloaded yet (guide Phase 1):** NASA FIRMS fire counts and CAMS forecasts. Needed for the
  "fires vs PM2.5" chart and for Phase 3 features.
- **Phase 2 (clean and explore): step 1 done 2026-10-10.** `pytest -q` → 51 passed.
  - `src/process/clean.py` + `scripts/clean_data.py` write `data/processed/pm25_hourly.parquet` and
    `pm25_daily.parquet` (9,788 good station-days). Report: `docs/run_notes/2026-10-10_phase2-cleaning.md`.
  - Exactly-0 readings are sensor faults; `drop_zero_readings` in `settings.yaml` removes them.
  - **Next:** exploration notebooks and the 5-6 story charts (guide Section 16): winter peaks, Diwali
    spikes, wind vs PM2.5, fires vs PM2.5 (needs FIRMS first). Look at the charts together.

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
