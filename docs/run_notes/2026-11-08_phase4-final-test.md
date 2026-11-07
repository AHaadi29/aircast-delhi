# Phase 4, step 5: final fit, scored once on the test year (2026-11-08)

Command: `.venv\Scripts\python scripts/final_test.py` (run once; don't re-run to chase a better score).
Outputs: `models/model_d{1,2,3}.txt` + `_low` / `_high` (git-ignored, ~15 MB), `data/features/test_scores.csv`,
`test_predictions.parquet`, `test_walk_forward.csv`. `pytest -q` → 97 passed.

## Summary
- Fit on train + validation (7,108 rows per horizon, answers up to 2025-09-30), tuned settings,
  tree counts from tuning. Test year: Oct 2025 to Oct 2026, same rows as the baselines.
- **Test MAE D+1/D+2/D+3: LightGBM 20.1 / 20.9 / 21.2**, linear 24.5 / 25.0 / 25.2, best baseline
  29.8 / 31.1 / 30.8. About 31-33% better than the best baseline.
- AQI category right: LightGBM 64 / 63 / 63% vs persistence 52 / 50 / 47%.
- Best model at every station and in every season (D+1). Winter is still hardest (MAE 32.9).
- Test errors are lower than validation errors (walk-forward validation 23.6 / 25.0 / 27.3): the test year
  was cleaner, and the final model has one more year of data. Baselines are also lower on test.
- Walk-forward over the test year (monthly refit): LightGBM wins 13/13 months at every horizon;
  MAE 20.0 / 20.9 / 21.4 vs best baseline 29.0 / 30.1 / 30.0.
- 80% range: single fit without calibration covers only 65-71% (as seen in validation); walk-forward with
  rolling calibration covers **79.6 / 79.8 / 79.1%**. April (54-58%) and June are the weak months.
- October 2026 has only ~30 rows (data ends early in the month).

## Raw output
```
D+1: fit on 7,108 rows (answers up to 2025-09-30), saved to models/
D+2: fit on 7,108 rows (answers up to 2025-09-30), saved to models/
D+3: fit on 7,108 rows (answers up to 2025-09-30), saved to models/

===== TEST YEAR, single final fit =====
MAE (µg/m³):
horizon         1     2     3
model                        
cams         57.8  58.0  58.5
climatology  31.1  31.1  30.8
lightgbm     20.1  20.9  21.2
linear       24.5  25.0  25.2
persistence  29.8  32.7  34.4

AQI category correct (%):
horizon         1     2     3
model                        
cams         26.0  26.0  26.0
climatology  51.0  51.0  51.0
lightgbm     64.0  63.0  63.0
linear       58.0  57.0  57.0
persistence  52.0  50.0  47.0

rows: {1: 2553, 2: 2532, 3: 2508} 

D+1 uncalibrated 80% range on test: coverage 0.654, mean width 60.1
D+2 uncalibrated 80% range on test: coverage 0.686, mean width 66.9
D+3 uncalibrated 80% range on test: coverage 0.712, mean width 69.6

D+1 by season:
MAE (µg/m³):
season       monsoon  post-monsoon  summer  winter
model                                             
cams            26.2          44.9    60.3    86.3
climatology     15.0          36.0    22.2    52.7
lightgbm         9.8          24.5    14.8    32.9
linear          11.6          25.9    17.6    42.3
persistence     12.9          32.3    20.7    52.9

AQI category correct (%):
season       monsoon  post-monsoon  summer  winter
model                                             
cams            40.0          36.0    18.0    19.0
climatology     51.0          56.0    41.0    61.0
lightgbm        66.0          69.0    56.0    69.0
linear          60.0          58.0    51.0    62.0
persistence     58.0          48.0    44.0    57.0

rows: {'monsoon': 665, 'post-monsoon': 266, 'summer': 837, 'winter': 785} 

D+1 by station (MAE):
model         cams  climatology  lightgbm  linear  persistence
station                                                       
anand_vihar   60.5         42.9      23.2    32.0         34.1
dwarka        63.5         28.1      18.3    22.1         27.4
ito           51.1         30.2      21.8    23.3         28.9
lodhi_road    48.7         21.4      15.2    19.4         22.0
okhla         63.3         26.7      18.1    23.0         28.3
punjabi_bagh  51.5         34.6      20.9    24.0         32.9
rk_puram      65.3         33.1      20.1    25.9         31.9
rohini        57.7         32.1      23.2    26.4         32.7 

D+1: walk-forward over 13 test months done
D+2: walk-forward over 13 test months done
D+3: walk-forward over 13 test months done

===== TEST YEAR, walk-forward D+1 (monthly refit) =====
         rows  lightgbm  persistence  climatology  coverage  width_mean
month                                                                  
2025-10   236    25.886       34.792       38.107     0.895     107.110
2025-11   235    46.982       52.251       49.495     0.767     188.515
2025-12   244    36.073       67.795       70.188     0.858     186.063
2026-01   151    23.699       54.694       55.056     0.934     152.525
2026-02   155    14.417       28.701       27.725     0.922      82.420
2026-03   222    14.316       27.237       21.362     0.801      46.361
2026-04   237    19.474       24.402       25.519     0.544      35.813
2026-05   210    12.514       14.416       24.926     0.700      35.878
2026-06   168    11.622       14.656       15.101     0.767      38.414
2026-07   245     9.526       13.416       14.653     0.829      32.591
2026-08   195     9.103       10.351       12.944     0.818      33.241
2026-09   225    10.850       14.480       16.794     0.771      35.982
2026-10    30    12.444       13.076       14.677     1.000      53.533

===== TEST YEAR, walk-forward D+2 (monthly refit) =====
         rows  lightgbm  persistence  climatology  coverage  width_mean
month                                                                  
2025-10   235    25.732       37.721       37.426     0.916     114.540
2025-11   235    44.951       59.778       49.594     0.758     186.572
2025-12   244    37.885       77.903       70.479     0.817     180.964
2026-01   143    34.213       60.503       55.300     0.928     161.614
2026-02   153    14.543       30.481       28.357     0.939      90.176
2026-03   221    14.948       25.513       21.369     0.850      53.302
2026-04   236    20.331       23.613       25.640     0.578      36.189
2026-05   210    12.994       18.882       25.462     0.709      36.403
2026-06   161    11.800       13.283       15.330     0.689      34.873
2026-07   245    10.206       15.379       14.783     0.866      33.218
2026-08   202     8.975       10.611       12.677     0.827      35.114
2026-09   217    11.349       17.581       17.087     0.732      37.683
2026-10    30    11.874       16.158       13.293     1.000      59.127

===== TEST YEAR, walk-forward D+3 (monthly refit) =====
         rows  lightgbm  persistence  climatology  coverage  width_mean
month                                                                  
2025-10   234    26.644       44.641       37.255     0.879     111.670
2025-11   235    47.092       54.919       49.428     0.831     197.406
2025-12   244    39.826       80.011       70.463     0.829     176.636
2026-01   135    32.995       67.763       51.529     0.910     157.419
2026-02   145    17.481       27.414       25.867     0.939      89.337
2026-03   220    14.870       27.352       21.505     0.876      54.108
2026-04   236    20.043       27.689       25.497     0.544      34.073
2026-05   208    13.070       19.344       25.442     0.704      35.482
2026-06   160    12.205       15.478       15.990     0.611      32.684
2026-07   245     9.712       16.822       14.847     0.850      33.775
2026-08   207     9.684       10.018       12.370     0.813      33.463
2026-09   211    10.846       20.653       17.232     0.723      37.238
2026-10    28    11.960       23.063       14.206     1.000      56.009

Walk-forward, whole test year:
         rows  lightgbm_MAE  best_baseline_MAE months_won  range_coverage
horizon                                                                  
1        2553     20.000865          28.950821      13/13        0.796463
2        2532     20.866695          30.080549      13/13        0.798260
3        2508     21.406835          29.994744      13/13        0.791305
```
