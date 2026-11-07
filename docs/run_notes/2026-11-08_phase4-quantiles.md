# Phase 4, step 4: uncertainty ranges (2026-11-08)

Command: `.venv\Scripts\python scripts/quantile_models.py`
Outputs: `config/lightgbm_quantile.yaml` (committed), `data/features/quantile_scores.csv`,
`data/features/quantile_walk_forward.csv`. Test year not used. `pytest -q` → 95 passed.

## What was built
Per horizon, two extra LightGBM models with the tuned settings: the 10th percentile ("low") and
90th percentile ("high"), so 80% of real values should fall inside. Then a calibration margin
(conformalized quantile regression, in log units) widens or narrows both ends.

## Summary
- **Single fit on train, calibrated once on the stopping months: under-covers (69-71%, target 80%).**
  The validation year is cleaner than the training years, especially in monsoon and summer, so most
  misses are "real value below the low end". A fixed-width range around the main forecast does the same.
- **Walk-forward (refit monthly, calibrate on misses of the last 90 known days): 79.4 / 79.9 / 80.3%.**
  This is the method the daily pipeline will use. Ranges are wide in winter (~160-180 µg/m³) and
  narrow in monsoon (~33-36), which a fixed-width range can't do in µg/m³ terms.
- Monthly coverage swings 54-94%: months that change fast (March, July) under-cover because the 90-day
  window still remembers the previous season; October and December over-cover.
- The quantile trees and the first calibration use the stopping months (as the tuned tree counts do),
  so the walk-forward numbers are slightly optimistic. The test year will give the honest number.

## Raw output
```
D+1 done: trees lower 114, upper 962, margin +0.075 log units
D+2 done: trees lower 99, upper 542, margin +0.066 log units
D+3 done: trees lower 49, upper 239, margin +0.059 log units

===== Scoring months, all seasons (target coverage 0.80) =====
                                n  coverage  below  above  width_mean  width_median
horizon method                                                                     
1       quantile_raw         1398     0.594  0.258  0.149      71.031        43.555
        quantile_calibrated  1398     0.706  0.195  0.099      86.130        55.685
        fixed_width          1398     0.710  0.152  0.137      63.095        45.614
2       quantile_raw         1398     0.624  0.232  0.144      77.103        45.686
        quantile_calibrated  1398     0.705  0.190  0.105      90.052        55.818
        fixed_width          1398     0.700  0.159  0.142      65.480        48.138
3       quantile_raw         1398     0.624  0.238  0.138      80.321        47.989
        quantile_calibrated  1398     0.692  0.198  0.110      91.907        57.026
        fixed_width          1398     0.715  0.166  0.119      67.415        50.269

===== Calibrated quantile range by season =====
                   n  coverage  below  above  width_mean  width_median
horizon season                                                        
1       monsoon  436     0.603  0.358  0.039      25.778        25.086
        summer   484     0.709  0.223  0.068      55.319        53.730
        winter   478     0.797  0.019  0.184     172.376       172.646
2       monsoon  436     0.628  0.346  0.025      29.257        28.844
        summer   484     0.688  0.223  0.089      55.139        53.882
        winter   478     0.791  0.015  0.195     180.856       185.713
3       monsoon  436     0.592  0.385  0.023      28.564        27.717
        summer   484     0.688  0.207  0.105      56.710        54.542
        winter   478     0.787  0.019  0.195     185.321       189.341

===== Fixed-width range by season =====
                   n  coverage  below  above  width_mean  width_median
horizon season                                                        
1       monsoon  436     0.695  0.243  0.062      25.555        25.581
        summer   484     0.702  0.198  0.099      44.935        44.120
        winter   478     0.732  0.023  0.245     115.725       114.987
2       monsoon  436     0.672  0.280  0.048      27.665        28.117
        summer   484     0.711  0.176  0.114      47.289        46.612
        winter   478     0.713  0.031  0.255     118.392       120.654
3       monsoon  436     0.700  0.278  0.023      28.953        29.785
        summer   484     0.700  0.207  0.093      49.315        49.166
        winter   478     0.745  0.023  0.232     120.826       123.534
D+1: walk-forward ranges done
D+2: walk-forward ranges done
D+3: walk-forward ranges done

===== Walk-forward ranges, D+1, per month (target coverage 0.80) =====
             n  coverage  below  above  width_mean  width_median  margin_log
month                                                                       
2024-10  235.0     0.906  0.000  0.094      98.451        81.871       0.183
2024-11  238.0     0.782  0.000  0.218     200.040       201.929       0.118
2024-12  247.0     0.935  0.028  0.036     207.242       180.185       0.163
2025-01  240.0     0.800  0.054  0.146     141.605       144.856       0.048
2025-02  212.0     0.759  0.184  0.057      68.454        64.858       0.049
2025-03  243.0     0.638  0.292  0.070      57.095        55.575       0.044
2025-04  237.0     0.911  0.051  0.038      61.148        58.797       0.108
2025-05  241.0     0.676  0.212  0.112      45.239        44.464       0.073
2025-06  232.0     0.776  0.168  0.056      39.012        40.904       0.132
2025-07  225.0     0.640  0.333  0.027      29.795        29.733       0.130
2025-08  206.0     0.898  0.053  0.049      34.810        34.123       0.211
2025-09  211.0     0.810  0.166  0.024      34.936        33.188       0.181

===== Walk-forward ranges, D+2, per month (target coverage 0.80) =====
             n  coverage  below  above  width_mean  width_median  margin_log
month                                                                       
2024-10  235.0     0.923  0.000  0.077     101.443        87.486       0.175
2024-11  238.0     0.765  0.000  0.235     212.881       216.426       0.114
2024-12  247.0     0.879  0.024  0.097     214.664       220.645       0.146
2025-01  240.0     0.900  0.038  0.062     167.955       175.089       0.066
2025-02  212.0     0.783  0.156  0.061      72.121        69.715       0.047
2025-03  243.0     0.597  0.309  0.095      54.079        54.481       0.017
2025-04  237.0     0.903  0.042  0.055      62.512        62.362       0.074
2025-05  241.0     0.701  0.191  0.108      48.613        46.663       0.082
2025-06  232.0     0.797  0.168  0.034      42.404        44.722       0.137
2025-07  225.0     0.667  0.311  0.022      33.551        32.848       0.119
2025-08  206.0     0.893  0.049  0.058      36.915        36.774       0.193
2025-09  211.0     0.791  0.194  0.014      38.827        38.050       0.170

===== Walk-forward ranges, D+3, per month (target coverage 0.80) =====
             n  coverage  below  above  width_mean  width_median  margin_log
month                                                                       
2024-10  235.0     0.928  0.000  0.072     100.305        94.055       0.169
2024-11  238.0     0.786  0.000  0.214     227.618       230.625       0.142
2024-12  247.0     0.915  0.036  0.049     225.629       227.772       0.158
2025-01  240.0     0.912  0.038  0.050     175.688       183.951       0.076
2025-02  212.0     0.844  0.142  0.014      88.826        88.783       0.061
2025-03  243.0     0.535  0.333  0.132      50.597        49.840       0.001
2025-04  237.0     0.886  0.068  0.046      61.979        59.529       0.061
2025-05  241.0     0.730  0.166  0.104      52.170        49.493       0.090
2025-06  232.0     0.806  0.147  0.047      43.952        44.386       0.137
2025-07  225.0     0.618  0.360  0.022      30.578        30.679       0.100
2025-08  206.0     0.908  0.044  0.049      37.076        36.872       0.172
2025-09  211.0     0.773  0.204  0.024      37.638        36.721       0.146

===== Walk-forward ranges, whole validation year =====
              n  coverage  below  above  width_mean  width_median
horizon                                                          
1        2767.0     0.794  0.128  0.078      86.736        55.575
2        2767.0     0.799  0.123  0.078      92.512        58.431
3        2767.0     0.803  0.127  0.070      96.380        58.350

===== Walk-forward ranges by season =====
                          n  coverage  below  above  width_mean  width_median
horizon season                                                               
1       monsoon       642.0     0.779  0.188  0.033      33.094        31.993
        post-monsoon  235.0     0.906  0.000  0.094      98.451        81.871
        summer        953.0     0.749  0.182  0.069      50.703        48.422
        winter        937.0     0.822  0.063  0.115     157.200       151.342
2       monsoon       642.0     0.780  0.188  0.031      36.364        35.454
        post-monsoon  235.0     0.923  0.000  0.077     101.443        87.486
        summer        953.0     0.748  0.178  0.073      51.952        50.682
        winter        937.0     0.834  0.051  0.115     169.996       182.349
3       monsoon       642.0     0.762  0.207  0.031      34.983        34.180
        post-monsoon  235.0     0.928  0.000  0.072     100.305        94.055
        summer        953.0     0.738  0.179  0.083      52.208        50.607
        winter        937.0     0.866  0.051  0.083     182.390       193.022
```
