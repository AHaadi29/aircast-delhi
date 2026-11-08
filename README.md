# 🌫️ AirCast Delhi

Hyperlocal air-quality forecaster for Delhi: predicts each station's daily PM2.5 and AQI
for tomorrow, the day after and day 3, explains *why*, and alerts people on Telegram.

> Phases 0 to 6 are built: data, cleaning, features, LightGBM with ranges and SHAP reasons, a daily
> pipeline that checks itself, a Streamlit dashboard and Telegram alerts. Going live needs the GitHub repo
> and its secrets (see below).
> Full design: [docs/AQI_Forecaster_Guide.md](docs/AQI_Forecaster_Guide.md) ·
> What we've built so far: [docs/LEARNING_LOG.md](docs/LEARNING_LOG.md)

## Quick start (Windows)

See [SETUP.md](SETUP.md).

## Data sources

OpenAQ and OpenCity (CPCB/DPCC station data) · Open-Meteo (weather, CAMS air-quality forecasts) ·
NASA FIRMS (fire hotspots). Credits are listed on the dashboard's About page.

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

¹ Open-Meteo's CAMS history, which is closer to a same-day forecast than a real D+1..D+3 one,
so this flatters CAMS. Details: [docs/run_notes/2026-11-05_phase3-features-baselines.md](docs/run_notes/2026-11-05_phase3-features-baselines.md).

LightGBM was trained once on Feb 2019 - Sep 2025 (with the Nov 2022 - Dec 2023 gap) with settings chosen on the validation year, then
scored once on the test year. It misses by about a third less than the best simple forecast, and is
best at every station and in every season. Refit every month (as it will run live), it beats the best
simple forecast in 13 of 13 test months, and its "likely between X and Y" range holds the real value
on 80% / 80% / 79% of days (target 80%). Details:
[docs/run_notes/2026-11-08_phase4-final-test.md](docs/run_notes/2026-11-08_phase4-final-test.md).

### Why it forecasts what it does, and where it fails

![What moves the D+1 forecast](docs/figures/shap_importance.png)

Each forecast comes with its top reasons from SHAP, e.g. *"up +44%: PM2.5 in the last 24 hours
(376 µg/m³)"*. Time of year carries the seasonal story (inversions, stubble burning, monsoon), then recent
PM2.5 and temperature.

The 20 worst D+1 misses of the test year are almost all **under-forecasts on a few city-wide days**: the
day after Diwali 2025 (forecast 90-150, actual 250-450; the model has seen too few Diwalis to learn them)
and the 13-14 Dec 2025 smog (calm wind, 400-500 µg/m³ forecast as 250-330). Only 1.9% of D+1 forecasts
miss by more than 100 µg/m³. Details:
[docs/run_notes/2026-11-08_phase4-shap-worst-days.md](docs/run_notes/2026-11-08_phase4-shap-worst-days.md).

## Running it every day

```
python -m src.pipeline.daily            # today's 6 AM forecast -> forecasts/forecasts.db
```

Each morning the job fetches the last 10 days of PM2.5 (OpenAQ), the weather and CAMS forecasts
(Open-Meteo) and recent crop fires (NASA FIRMS); cleans them and builds features with the same code
used in training; forecasts D+1..D+3 with an 80% range and plain-English reasons; and stores the real
values of the past week so every earlier forecast gets scored (`verification` view in the database).
`.github/workflows/daily.yml` runs it at 06:15 IST on GitHub Actions. Details:
[docs/run_notes/2026-11-08_phase5-daily-pipeline.md](docs/run_notes/2026-11-08_phase5-daily-pipeline.md).

## Dashboard and alerts

```
streamlit run app/streamlit_app.py      # Forecast, Accuracy, Insights, About
python -m src.alerts.bot                # optional: instant Telegram replies
```

The dashboard reads `forecasts/forecasts.db` and the committed test-year results, so it can be hosted on
Streamlit Community Cloud straight from the repo. The Telegram bot (`/start`, `/station`, `/today`,
`/tomorrow`, `/stop`) warns subscribers only when tomorrow is Poor or worse. Details:
[docs/run_notes/2026-11-08_phase6-dashboard-telegram.md](docs/run_notes/2026-11-08_phase6-dashboard-telegram.md).

