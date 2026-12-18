# 🌫️ AirCast Delhi

[![daily forecast](https://github.com/AHaadi29/aircast-delhi/actions/workflows/daily.yml/badge.svg)](https://github.com/AHaadi29/aircast-delhi/actions/workflows/daily.yml)
[![weekly retrain](https://github.com/AHaadi29/aircast-delhi/actions/workflows/weekly.yml/badge.svg)](https://github.com/AHaadi29/aircast-delhi/actions/workflows/weekly.yml)
[![dashboard](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://aircast-india.streamlit.app)

**Live dashboard: [aircast-india.streamlit.app](https://aircast-india.streamlit.app)**

**Forecasts each Delhi and Mumbai monitoring station's PM2.5 and AQI for tomorrow, the day after and day 3,
says *why*, and checks itself in public.** It runs by itself every morning on GitHub Actions and
retrains itself every week, but only if the new model is at least as good as the one it replaces.

![The dashboard: forecast cards with an 80% range, a map of all stations, the reasons behind each forecast, the accuracy page and the insights page](docs/figures/dashboard_demo.gif)

## In 30 seconds

- **What:** daily average PM2.5 (and its AQI category) at 8 Delhi + 8 Mumbai stations, 1-3 days ahead, issued at 6 AM IST.
- **How well:** misses by **20 µg/m³** on average the next day on a year it never saw, vs 30 for "same as
  the last 24 hours" and 58 for the CAMS physics model. That is about a third less error than the best simple forecast.
- **Why:** every forecast lists its top reasons (SHAP), e.g. *"up +16%: wind speed (3 km/h)"*.
- **Honest:** a range ("likely 74-275") that really holds the real value 80% of the time; every forecast
  is saved before the day happens and scored after it.
- **Self-running:** a daily job (forecast + verify) and a weekly job (top up history, champion vs challenger,
  retrain), both on GitHub Actions. Optional Telegram alerts when tomorrow looks Poor or worse.

## How it works

```mermaid
flowchart TD
    S["<b>Data sources</b><br/>OpenAQ PM2.5 · Open-Meteo weather + CAMS · NASA FIRMS fires"]

    subgraph Daily["Daily job · 06:15 IST"]
        direction TB
        D1[Fetch + clean the last 10 days] --> D2[Features known at 6 AM]
        D2 --> D3[LightGBM D+1, D+2, D+3<br/>80% range + SHAP reasons]
        D3 --> DB[(forecasts.db)]
        DB --> D4[Score earlier forecasts<br/>against real values]
    end

    subgraph Weekly["Weekly job · Monday 04:00 IST"]
        direction TB
        W1[Top up the history tables] --> W2{Challenger at least<br/>as good as champion?}
        W2 -- yes --> W3[Refit on everything,<br/>replace live models]
        W2 -- no --> W4[Keep live models]
    end

    S --> D1
    S --> W1
    W3 -. new models .-> D3
    DB --> APP[Streamlit dashboard]
    DB --> BOT[Telegram alerts]
```

1. **Ingest and clean** (`src/ingest`, `src/process`): two PM2.5 sources joined (OpenAQ + CPCB files),
   everything converted to IST, bad sensor values removed, short gaps filled, a day counts only with 16+ hours.
2. **Features** (`src/features/build.py`): one row per station × issue day × horizon. Pollution history and
   fires use only what is known at 6 AM; weather, calendar (Diwali, festivals) and CAMS describe the target
   day. A test changes the future and checks the history features don't move (no leakage).
3. **Models** (`src/models`): LightGBM per horizon on log(1 + PM2.5), tuned with Optuna on a validation year,
   plus 10th/90th percentile models for the range, calibrated on the last 90 days of misses.
4. **Evaluation**: split by date (train to Sep 2024, validation to Sep 2025, test after), walk-forward with
   monthly refits, and the test year scored exactly once.
5. **Live** (`src/pipeline`, `.github/workflows`): the daily and weekly jobs above; results in SQLite.
6. **Front ends** (`app/`, `src/alerts`): a 4-page Streamlit dashboard and a Telegram bot.

## Results on the test year

Test period: Oct 2025 to Oct 2026, 8 Delhi stations, the same rows for every model.
MAE = average miss in µg/m³ of daily PM2.5 (lower is better).

| Model | MAE D+1 | MAE D+2 | MAE D+3 | AQI category correct, D+1 |
|---|---|---|---|---|
| Persistence (tomorrow = last 24 h) | 29.8 | 32.7 | 34.4 | 52% |
| Climatology (usual for station + week) | 31.1 | 31.1 | 30.8 | 51% |
| CAMS physics model ¹ | 57.8 | 58.0 | 58.5 | 26% |
| Linear regression | 24.5 | 25.0 | 25.2 | 58% |
| **LightGBM** | **20.1** | **20.9** | **21.2** | **64%** |

¹ Open-Meteo's CAMS history is closer to a same-day forecast than a real D+1..D+3 one, so this flatters CAMS.

LightGBM was trained once on Feb 2019 - Sep 2025 with settings chosen on the validation year, then scored
once on the test year. It is best at every station and in every season. Refit monthly (as it runs live), it
beats the best simple forecast in **13 of 13** test months, and its 80% range holds the real value on
80% / 80% / 79% of days. Details: [final test](docs/run_notes/2026-11-08_phase4-final-test.md),
[ranges](docs/run_notes/2026-11-08_phase4-quantiles.md).

### Mumbai: one model for two cities

Mumbai was added later (Dec 2026) with the same recipe and the same tuned settings, not re-tuned. Its air is
about three times cleaner than Delhi's (34 vs 102 µg/m³ on average in the test window), so the misses are
smaller. Same test window, same rows for every model:

| Mumbai | MAE D+1 | MAE D+2 | MAE D+3 |
|---|---|---|---|
| Persistence | 11.3 | 12.9 | 14.0 |
| CAMS physics model ¹ | 14.0 | 14.1 | 14.2 |
| Delhi's model, never saw Mumbai ("zero-shot") | 18.9 | 20.5 | 24.3 |
| Mumbai-only model | **10.0** | 11.9 | 12.9 |
| **One model for both cities (live)** | 10.5 | **11.3** | **11.7** |

The Delhi-only model fails in Mumbai: it expects Delhi-sized pollution. Trained on both cities, one model
beats persistence in Mumbai on every horizon and costs Delhi only 0.2-0.5 µg/m³ (20.3 / 21.5 / 21.7). The 80%
range is calibrated per city: Mumbai covers 80% / 79% / 78%. Crop-fire clues are given to Delhi only.
Details: [Mumbai run note](docs/run_notes/2026-12-19_phase8-mumbai.md).

## What the data says

**Calm days are the dirty days.** From October to February, days with wind under 4 km/h average
220 µg/m³; days over 13 km/h average 107. Still air traps the smoke in a shallow layer near the ground.

**Crop fires matter when the wind brings them.** In October and November, after a day with 500+ fires in
Punjab and Haryana, Delhi averages 209 µg/m³ if the wind blows from the north-west, and 162 if it doesn't.
So the model gets a "fires × north-west wind" feature, not just the fire count.

![PM2.5 by fire count and wind direction](docs/figures/pm25_by_fires_and_wind.png)

**Time of year explains the most, then the last 24 hours.** SHAP splits every forecast into pushes from each
group of clues. Averaged over the test year:

![What moves the D+1 forecast](docs/figures/shap_importance.png)

**Where it fails: rare, city-wide spikes.** Of the 20 worst next-day misses in the test year, 19 are
under-forecasts, clustered on the day after Diwali 2025 (forecast 90-150, actual 250-450: the model has
seen too few Diwalis) and the 13-14 Dec 2025 smog. Only 1.9% of D+1 forecasts miss by more than 100 µg/m³.
Details: [SHAP and worst days](docs/run_notes/2026-11-08_phase4-shap-worst-days.md).

**The physics model is a useful clue, not a forecast.** In winter, CAMS follows the ups and downs
(correlation 0.7) but runs about 80 µg/m³ too low; in the monsoon it runs too high. LightGBM learns how much to trust it.

## Keeping itself honest

- **Every forecast is scored.** The daily job stores the real daily average once a day is over, and the
  `verification` view in `forecasts/forecasts.db` lines it up with every forecast made for that day. The
  dashboard's Accuracy page shows the live misses next to the test-year results.
- **The range recalibrates itself.** Once 30 live forecasts per horizon are checked, the 80% range is
  widened or narrowed using the real misses of the last 90 days.
- **Champion vs challenger, every week.** The weekly job fits a challenger with today's code on all data
  before the newest days the live model (champion) has never seen, scores both on those days, and swaps only
  if the challenger is no more than 2% worse. Every decision is in [`models/retrain_log.csv`](models/retrain_log.csv).
  First run (16 Dec 2026): on 18 Nov - 15 Dec the challenger missed by 48.6 µg/m³ vs the champion's 52.1, so it
  was promoted. (Late November and December are Delhi's hardest weeks: MAE is far above the yearly average.)

## Limitations

- **Live accuracy will be a bit worse than the test score.** Training used the weather that actually
  happened; live forecasts use the weather *forecast*, which is less accurate 2-3 days out.
- **Rare events are under-forecast**: Diwali, sudden smog, dust storms. There are only 5 Diwalis in the data.
- **A hole in the history:** no PM2.5 source we found covers Nov 2022 - Dec 2023 for Delhi's stations, or
  Nov 2022 - Jan 2025 for Mumbai's (OpenCity's CPCB files, which filled Delhi's 2024, are now behind a bot check).
- **Two cities.** Bengaluru, Kolkata and Lucknow are configured but not trained.
- **Mumbai's sensors send error codes** (exactly 985, their ceiling, and 0, often flipping within an hour).
  Cleaning drops every reading in such an hour; a few odd days may remain.
- **The low end of the range flattens on very dirty days** (several Delhi stations get the same low value):
  tree models can't extrapolate, so the 10th-percentile model levels off.
- **Sensors drop out.** If a station's data stops, its history features go missing; the forecast still runs
  (LightGBM handles missing values) but is marked degraded.
- **The festival calendar is a hand-made file** (`data/calendar/festivals.csv`) that needs next year's dates added.
- **The weekly check is small once the job is running.** After the first run, the champion has seen all but
  about a week of data, so champion and challenger are compared on roughly one week of new days.

## Run it yourself (Windows)

Setup (Python 3.11, packages, two free API keys): [SETUP.md](SETUP.md). Then:

```powershell
python -m src.pipeline.daily --dry-run     # today's forecast, printed, nothing saved
streamlit run app/streamlit_app.py         # the dashboard on http://localhost:8501
pytest -q                                  # the tests
```

To rebuild everything from scratch: download (`scripts/download_*.py`), clean (`scripts/clean_data.py`),
build the features and score the baselines (`scripts/score_baselines.py`), train and test
(`scripts/train_models.py`, `scripts/final_test.py`), then `python -m src.pipeline.retrain` for the live models.
Or start from the published history tables: `gh release download history-data --dir data/processed`
and `python -m src.pipeline.weekly`.

## Project layout

```
config/          settings.yaml (every number), stations.yaml, tuned model settings
src/ingest/      OpenAQ, CPCB files, Open-Meteo weather + CAMS, NASA FIRMS
src/process/     cleaning (PM2.5, fires, CAMS)
src/features/    the feature table (no-leakage rule)
src/models/      baselines, LightGBM, tuning, walk-forward, ranges, SHAP, final fit
src/pipeline/    daily forecast, weekly retrain, history top-up, SQLite store
src/alerts/      Telegram bot
app/             Streamlit dashboard
.github/         the daily and weekly jobs
docs/            design guide, learning log, run notes with every number, figures
```

## Data credits

PM2.5: [OpenAQ](https://openaq.org) (CPCB/DPCC stations) and CPCB files via [OpenCity](https://data.opencity.in) ·
Weather and CAMS: [Open-Meteo](https://open-meteo.com) (CAMS from the Copernicus Atmosphere Monitoring Service) ·
Fire hotspots: [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov) (VIIRS on Suomi-NPP and NOAA-20).

Design: [docs/AQI_Forecaster_Guide.md](docs/AQI_Forecaster_Guide.md) · How it was built, step by step:
[docs/LEARNING_LOG.md](docs/LEARNING_LOG.md)
