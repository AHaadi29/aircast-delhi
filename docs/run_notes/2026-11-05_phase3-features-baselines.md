# Phase 3: feature table and baseline scores (2026-11-05)

Command: `.venv\Scripts\python scripts/score_baselines.py` (a few seconds).
`pytest -q` → 77 passed.

## Feature table (`data/features/features.parquet`)

One row per station × issue date (6 AM IST) × horizon (1, 2, 3 days). Rows without a target are dropped.
29,349 rows, 35 columns, 9,783 rows per horizon.

| Split (by target date) | Dates | Rows per horizon |
|---|---|---|
| train | 2019-02-12 → 2024-09-30 | 4,341 |
| validation | 2024-10-01 → 2025-09-30 | 2,767 |
| test | 2025-10-01 → 2026-10-06 | 2,675 |

Missing values (LightGBM can handle these): `cams_pm25` 22% (no CAMS before Aug 2022),
`pm25_trend` 14%, lags 9-10%, `pm25_last24h` 8%, `pm25_roll7` 7%. Weather, fires and calendar: 0%.

Not built yet: `pm10_last24h` (our cleaned tables hold PM2.5 only) and `blh_min` (boundary layer height,
not in our weather download).

## Baselines (same rows for every model)

Climatology learns only from days before the split starts (train → validation; train + validation → test).

### Validation (Oct 2024 → Sep 2025), ~2,715 rows per horizon

| Model | MAE D+1 | MAE D+2 | MAE D+3 | Category D+1 | Category D+3 |
|---|---|---|---|---|---|
| Persistence | 32.8 | 37.4 | 40.7 | 51% | 43% |
| Climatology | 36.9 | 36.9 | 37.0 | 44% | 44% |
| CAMS | 53.8 | 53.9 | 54.0 | 29% | 29% |

### Test (Oct 2025 → Oct 2026), ~2,530 rows per horizon

| Model | MAE D+1 | MAE D+2 | MAE D+3 | Category D+1 | Category D+3 |
|---|---|---|---|---|---|
| Persistence | 29.8 | 32.7 | 34.4 | 52% | 47% |
| Climatology | 31.1 | 31.1 | 30.8 | 51% | 51% |
| CAMS | 57.8 | 58.0 | 58.5 | 26% | 26% |

### Test, D+1, by season (MAE)

| Model | Winter (Nov-Feb) | Summer (Mar-Jun) | Monsoon (Jul-Sep) | Post-monsoon (Oct) |
|---|---|---|---|---|
| Persistence | 52.9 | 20.7 | 12.9 | 32.3 |
| Climatology | 52.7 | 22.2 | 15.0 | 36.0 |
| CAMS | 86.3 | 60.3 | 26.2 | 44.9 |
| rows | 785 | 837 | 665 | 266 |

## What the numbers say

- **Persistence is best for D+1, but gets worse each day ahead** (29.8 → 34.4). Today's air says a lot
  about tomorrow, less about 3 days out.
- **Climatology stays flat** (about 31) because it ignores today. From D+2 on it beats persistence on test.
  A good model should combine the two: start from today, and pull towards "normal" for later days.
- **CAMS is the weakest**, even with its flattering history: about 80 µg/m³ too low in winter (Phase 1
  CAMS notes). Raw CAMS is a poor forecast for Delhi stations. It may still help as a feature, because
  it rises and falls in step with the real values (correlation 0.7 in winter).
- **Winter errors are 4x monsoon errors** for every model. Winter is the season that matters.
- Category accuracy is only about 50% even for the best baseline. Delhi values often sit near a category
  edge (e.g. 90 or 120 µg/m³), so a small miss changes the category.

## Target for Phase 4

LightGBM must beat **29.8 / 31.1 / 30.8** (best baseline per horizon on test) and do so in winter.
Model choices are made on validation; test is looked at once at the end.
