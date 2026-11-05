# Phase 4, step 1: linear regression + LightGBM (2026-11-06)

Command: `.venv\Scripts\python scripts/train_models.py` (under a minute). `pytest -q` → 82 passed.

Setup: one model per horizon, trained on `log(1 + PM2.5)` using train rows (target date up to Sep 2024),
scored on the **validation** year (Oct 2024 → Sep 2025) on the same rows as the baselines.
LightGBM uses the starting settings in `settings.yaml` (`models:`), with early stopping on validation.
**The test year was not used.**

Trees used before early stopping: D+1 401, D+2 191, D+3 146.

## Validation scores (~2,715 rows per horizon)

| Model | MAE D+1 | MAE D+2 | MAE D+3 | Category D+1 | D+2 | D+3 |
|---|---|---|---|---|---|---|
| Persistence | 32.8 | 37.4 | 40.7 | 51% | 46% | 43% |
| Climatology | 36.9 | 36.9 | 37.0 | 44% | 44% | 44% |
| CAMS | 53.8 | 53.9 | 54.0 | 29% | 29% | 29% |
| Linear (ridge) | 38.7 | 39.3 | 40.7 | 49% | 48% | 47% |
| **LightGBM** | **25.4** | **27.1** | **27.9** | **59%** | **56%** | **56%** |

LightGBM vs the best baseline for each horizon: D+1 −23% (vs persistence 32.8), D+2 −27% and D+3 −25%
(vs climatology 36.9 / 37.0).

## D+1 by season (MAE)

| Model | Winter | Summer | Monsoon | Post-monsoon (Oct) |
|---|---|---|---|---|
| Persistence | 59.3 | 21.1 | 11.4 | 31.3 |
| Climatology | 65.4 | 23.6 | 14.1 | 37.6 |
| CAMS | 81.0 | 48.0 | 23.7 | 49.4 |
| Linear | 62.0 | 36.5 | 12.0 | 26.9 |
| **LightGBM** | **43.0** | **17.3** | 13.3 | **20.0** |
| rows | 930 | 939 | 627 | 228 |

In monsoon, persistence (11.4) and linear (12.0) are slightly better than LightGBM (13.3).
Monsoon air is clean and steady, so "same as today" is hard to beat.

## D+1 by station (MAE)

| Station | Persistence | Climatology | CAMS | Linear | LightGBM |
|---|---|---|---|---|---|
| anand_vihar | 38.1 | 46.3 | 59.6 | 52.2 | 30.7 |
| dwarka | 31.1 | 34.0 | 57.4 | 36.6 | 23.2 |
| ito | 30.6 | 37.8 | 37.8 | 30.9 | 23.1 |
| lodhi_road | 27.1 | 30.9 | 47.4 | 33.3 | 22.5 |
| okhla | 31.4 | 32.2 | 57.5 | 31.5 | 22.7 |
| punjabi_bagh | 34.6 | 40.9 | 53.8 | 43.5 | 28.4 |
| rk_puram | 32.8 | 35.8 | 57.6 | 47.6 | 25.5 |
| rohini | 35.7 | 36.8 | 57.2 | 33.9 | 26.9 |

LightGBM is best at every station.

## D+1 LightGBM: top features (% of total gain)

| Feature | % | | Feature | % |
|---|---|---|---|---|
| doy_cos (season) | 40.7 | | cams_pm25 | 3.7 |
| temp_range | 11.7 | | pm25_roll7 | 2.1 |
| pm25_last24h | 10.6 | | station | 1.9 |
| month_cos (season) | 6.9 | | doy_sin | 1.4 |
| humidity_mean | 4.7 | | temp_mean | 1.4 |
| wind_speed_mean | 4.1 | | wind_speed_min, pm25_yesterday, rain_total, fires_last1d | about 1 each |

Season is the biggest clue. Then come temperature range (a big day-night gap means a night-time
inversion, guide 8.3), the last 24 hours, humidity and wind. "Gain" shows how much a feature was used,
not which way it pushes; SHAP (a later step) will show that.

## Caveats

- **Validation is slightly optimistic for LightGBM:** early stopping picked the number of trees by
  watching validation. The test year, used once at the end, gives the honest number.
- **Linear regression is worse than persistence.** It can only add up weighted features, so it can't
  learn "low wind matters only in winter" (an interaction). Its worst season is summer (36.5).
- Weather is the actual weather of the target day (guide 10.5), so live results will be a bit worse.

## Next steps in Phase 4

1. Optuna tuning on validation (with a separate early-stopping slice, so validation stays fair).
2. Walk-forward validation: is accuracy stable month to month?
3. Quantile models (10th/90th percentile) for "likely between X and Y".
4. Final fit, scored **once** on test; fill the README table.
5. SHAP explanations and a look at the 20 worst days.
