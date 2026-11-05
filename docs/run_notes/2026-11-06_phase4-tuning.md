# Phase 4, step 2: Optuna tuning (2026-11-06)

Command: `.venv\Scripts\python scripts/tune_lightgbm.py` (60 trials per horizon, about 3.5 minutes).
`pytest -q` → 85 passed. Output: `config/lightgbm_tuned.yaml`.

## Fair split of the validation year

In step 1, early stopping and scoring both used the whole validation year, which flatters the model.
Now, by month of the target date:

- **Stopping months** (Oct, Dec, Feb, Apr, Jun, Aug): early stopping watches these to pick the number of trees.
- **Scoring months** (Nov, Jan, Mar, May, Jul, Sep): every trial is scored here. 1,398 rows per horizon.

Both halves contain winter, summer and monsoon. The test year is not used.

## Results (MAE on the scoring months, µg/m³)

| Horizon | Persistence | Climatology | LightGBM, step 1 settings | **LightGBM, tuned** | Trees (step 1 → tuned) |
|---|---|---|---|---|---|
| D+1 | 35.8 | 38.6 | 29.6 | **27.8** | 924 → 361 |
| D+2 | 39.8 | 38.6 | 30.4 | **29.5** | 191 → 1,017 |
| D+3 | 43.2 | 38.6 | 31.2 | **29.7** | 107 → 134 |

- Tuning helped by 6% (D+1), 3% (D+2) and 5% (D+3). Useful, but much smaller than the jump from baselines
  to LightGBM (about 22-25%). **Features and the model type matter more than fine-tuning.**
- These numbers are higher than step 1's (25.4 / 27.1 / 27.9). The scoring months differ (they include
  November and January, the worst months) and early stopping no longer sees the scored days. Don't
  compare across the two notes; compare within each table.
- Small remaining optimism: the tuned value is the best of 60 tries on the same scoring months. The
  test year, used once at the end, is the honest check.

## Best settings found

| Setting | D+1 | D+2 | D+3 | What it controls |
|---|---|---|---|---|
| learning_rate | 0.027 | 0.026 | 0.055 | how big a step each tree takes |
| num_leaves | 53 | 43 | 34 | how complex each tree can be |
| min_data_in_leaf | 12 | 22 | 30 | the fewest rows a leaf may have (more = smoother) |
| feature_fraction | 0.65 | 0.52 | 0.50 | share of features each tree may use |
| bagging_fraction | 0.56 | 0.62 | 0.65 | share of rows each tree sees |
| lambda_l2 | 0.041 | 0.003 | 0.023 | penalty on extreme leaf values |
| trees | 361 | 1,017 | 134 | chosen by early stopping |

Pattern: further horizons prefer simpler trees (fewer leaves, more rows per leaf). D+3 has less real
signal, so a simpler model overfits less.
