# Phase 4, step 3: walk-forward validation (2026-11-06)

Command: `.venv\Scripts\python scripts/walk_forward.py` (a few minutes). `pytest -q` → 88 passed.
Output: `data/features/walk_forward.csv`.

Setup: for every month of the validation year (Oct 2024 → Sep 2025) and every horizon, LightGBM is
retrained with the tuned settings and tree count (`config/lightgbm_tuned.yaml`, no early stopping) on all
rows whose answer was known before the month's first forecast was issued. Then it forecasts that month.
Persistence and climatology are scored on the same rows, and climatology is also re-learned each month.
The training window grows every month. **The test year is not used.**

Gap rule: a D+3 forecast for 1 Dec is issued at 6 AM on 28 Nov, so training stops at 27 Nov (D+1: 29 Nov).

Bug fixed on the way: `fit_climatology` learned only from D+1 rows, so with D+2/D+3-only training rows it
returned nothing. It now keeps one row per station and target day. Phase 3 baseline scores are unchanged
(re-run, identical).

## Whole year (row-weighted MAE, µg/m³)

| Horizon | LightGBM | Best baseline (per month) | Months LightGBM wins |
|---|---|---|---|
| D+1 | **23.6** | 32.5 | 10 / 12 |
| D+2 | **25.0** | 35.0 | 11 / 12 |
| D+3 | **27.3** | 36.3 | 10 / 12 |

## Month by month (MAE; gain = % better than the best baseline that month)

| Month | D+1 LGBM | D+1 best base | D+1 gain | D+2 LGBM | D+2 gain | D+3 LGBM | D+3 gain |
|---|---|---|---|---|---|---|---|
| 2024-10 | 21.2 | 31.3 | 32% | 20.2 | 39% | 22.7 | 28% |
| 2024-11 | 59.8 | 74.5 | 20% | 69.3 | 7% | 69.2 | 12% |
| 2024-12 | 45.3 | 59.8 | 24% | 47.8 | 33% | 59.2 | 28% |
| 2025-01 | 33.9 | 62.1 | 45% | 33.6 | 48% | 35.4 | 45% |
| 2025-02 | 17.9 | 35.3 | 49% | 18.3 | 48% | 23.7 | 34% |
| 2025-03 | 21.1 | 22.5 | 6% | 21.8 | 17% | 24.0 | 8% |
| 2025-04 | 12.6 | 21.3 | 41% | 13.3 | 40% | 14.6 | 34% |
| 2025-05 | 19.7 | 27.4 | 28% | 20.3 | 32% | 19.6 | 34% |
| 2025-06 | 12.7 | 12.8 | 1% | 14.0 | 8% | 13.9 | 10% |
| 2025-07 | 12.3 | 12.3 | 0% | 13.2 | −2% | 13.9 | −7% |
| 2025-08 | 7.8 | 9.7 | 20% | 7.6 | 21% | 7.5 | 22% |
| 2025-09 | 11.7 | 10.9 | −7% | 12.8 | 3% | 15.0 | −3% |

## What it shows

- **Stable:** LightGBM wins almost every month, not just on average.
- **Losses are small and in monsoon** (July, September): air is clean and steady, so "same as today"
  is hard to beat. The misses are about 1 µg/m³.
- **November is the hardest month** (59.8 at D+1): crop-fire smoke and Diwali, where LightGBM's lead over
  the baselines is smallest at D+2/D+3 (7-12%). The SHAP / worst-days step should look here.
- Errors vary more than 8x between months (7.5 to 69.3), so one yearly number hides a lot.
- These numbers are lower than step 2's because the model is retrained each month with the most
  recent data, which is how the live system will work.
