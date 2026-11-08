# Phase 6: dashboard and Telegram alerts (2026-11-08)

`pytest -q` → 121 passed.

## Dashboard (`app/streamlit_app.py` + `app/views.py`, data in `src/dashboard/queries.py`)
Run locally: `.venv\Scripts\streamlit run app/streamlit_app.py` → http://localhost:8501.
Reads only committed files: `forecasts/forecasts.db`, `app/data/backtest_test_year.csv`
(8,025 test-year forecasts, from `scripts/export_backtest.py`) and `docs/figures/`.

- **Forecast:** pick D+1/D+2/D+3 and a station; three cards (AQI, category with the CPCB colour, PM2.5,
  80% range); a map of all stations coloured by category with the AQI number; the SHAP "why" lines; a table
  of every station's AQI for 3 days.
- **Accuracy:** live section (per-horizon average miss vs the simple forecast, AQI-category hit rate,
  share inside the 80% range, forecast vs real per station with the range band) once forecasts are checked;
  test-year section (table, 14-day rolling miss of model vs simple forecast, forecast vs real per station).
- **Insights:** the SHAP chart and six Phase 2 charts with one-line findings; the worst-days summary.
- **About:** method, results, limits, data credits, AQI scale.

Checked in the browser at 1280 px: all four pages render, the map tiles load, no errors in the server log.
`tests/test_dashboard.py` runs every page through Streamlit's AppTest on a small database with checked
forecasts, so the live-accuracy section (empty in the real database today) is exercised too.
Chart colours: blue #2a78d6 / orange #eb6834 pass the colour-blind palette checks (CVD ΔE 24.7);
"real" values are neutral grey. The map uses the official CPCB category colours, always with the AQI
number and the category name next to them.

**Deploy (not done, needs a GitHub repo):** Streamlit Community Cloud → New app → this repo, main file
`app/streamlit_app.py`. It redeploys when the daily job commits a new `forecasts.db`.

## Telegram (`src/alerts/telegram.py`, `src/alerts/bot.py`)
Commands: `/start`, `/station <number or name>`, `/today`, `/tomorrow` (with reasons), `/stop`, `/help`.
Alert rule: tomorrow's AQI ≥ 201 (Poor or worse, `alert_aqi_threshold`) or a jump of 2+ categories from
the last 24 hours. Each subscriber gets at most one alert per forecast day (`sent` table).

- The daily job (`telegram_step` in `src/pipeline/daily.py`) answers messages sent since the last run,
  then sends alerts. No token → skipped with a message; a Telegram error never fails the run.
- `python -m src.alerts.bot` answers instantly (long polling) and sends alerts; for a machine that also
  runs the daily job.
- Subscribers' chat ids live in `forecasts/subscribers.db`: git-ignored (personal data). On GitHub
  Actions the workflow keeps it in the Actions cache between runs.
- The bot token is in the request URL, so errors never print the URL.

**Not active yet:** no bot exists. To switch on: create a bot with @BotFather, put the token in `.env` as
`TELEGRAM_BOT_TOKEN` (and as a GitHub secret of the same name).
