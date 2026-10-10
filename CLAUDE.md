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
- **Phase 1 (get the data): run and committed on 2026-10-10, but the data has big gaps.**
  Numbers and causes: `docs/run_notes/2026-10-10_phase1-download.md`. `pytest -q` → 35 passed.
  - OpenAQ has no Indian government data from Nov 2022 to Feb 2025 (archive and API both checked).
  - Anand Vihar, Punjabi Bagh, R.K. Puram start only in Feb 2025, and ITO is missing 2021-22,
    because their 2018-22 data sits under sibling OpenAQ ids (listed in the run notes).
  - Archive readings are every 15 minutes, not hourly; use `hourly_mean()` before counting hours.
- **Waiting on Abdulhaadi's decision** (see "Open decision" in the run notes): stitch sibling ids
  for 2019-22, and how to handle the 2023-24 hole. Decide before starting Phase 2.
- Then Phase 2: `src/process/clean.py` + exploration notebooks (guide Sections 8.5, 16).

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
