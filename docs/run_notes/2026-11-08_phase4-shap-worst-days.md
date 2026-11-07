# Phase 4, step 6: SHAP explanations and the 20 worst days (2026-11-08)

Command: `.venv\Scripts\python scripts/explain_test.py` (explains the saved final models; nothing refit).
Outputs: `docs/figures/shap_importance.png`, `data/features/worst_days.csv`. `pytest -q` → 101 passed.

## How the explanations work
LightGBM's built-in TreeSHAP (`pred_contrib=True`), checked against the shap library (max gap 0).
Pushes are in log space, so they are reported as % changes that multiply exactly to the forecast.
Related columns are summed into 14 plain groups (`explain.GROUPS`). Each forecast gets its top 3 pushes up
and top 1 down, e.g. for Rohini on 21 Nov 2025 (forecast 361, actual 293, model average 75):
"up +90%: time of year | up +44%: PM2.5 in the last 24 hours (376 µg/m³) | up +19%: PM2.5 over the past week".

## What moves forecasts (share of average |push|, test year)
- Time of year dominates (34% at D+1, 41% at D+3). It stands in for everything seasonal at once:
  inversions, stubble-burning season, monsoon rain. That's why fires alone look small (3%).
- Recent PM2.5 matters a lot at D+1 (14%) and fades by D+3 (4%), as expected.
- Temperature (12%) is the strongest weather signal: cold days mean a low, trapped boundary layer.

## The 20 worst D+1 misses: what went wrong
- **19 of 20 are under-forecasts**, all in Oct-Dec except two. The model is cautious about extremes: it
  learns log PM2.5 and trees can't go beyond what they've seen, so 450-500 µg/m³ days come out as 250-330.
- **They cluster on a few city-wide days** (13 Dec: 5 stations, 14 Dec: 4, 21 Oct: 4, 11 Nov: 2).
  These are whole-city events, not station noise.
- **21 Oct 2025, day after Diwali:** forecasts 90-150, actual 250-450. The festival flag hardly moves the
  model (0.2%): only ~5 Diwalis in training, and firecracker intensity changes year to year.
- **13-14 Dec 2025, severe smog:** very calm wind (2 km/h). The model did call it "Very Poor/Severe-ish"
  (AQI category right on 7 of these 9 rows) but not how far it went.
- **8-11 Nov 2025, fire season:** 380-430 fires the day before, but CAMS was low and pulled the forecast down.
- **25-26 Mar 2026, ITO only:** 217-337 while the last 24 h were 55-59 and no other station spiked. Most
  likely a local event (or a sensor issue) that no feature can see.
- Overall only 52 of 2,675 D+1 forecasts (1.9%) miss by more than 100 µg/m³.

## Ideas for later (not done; the test year is used, so only with a new evaluation period)
Fireworks-intensity or "days after Diwali" features, boundary-layer height (`blh_min`), a stagnation
indicator (several days of calm wind), and the honest CAMS archive from the daily snapshots.

## Raw output
```
SHAP check vs shap library, max gap: 0.00e+00
D+1: model average 75 µg/m³
D+2: model average 75 µg/m³
D+3: model average 75 µg/m³

===== What moves forecasts: share of average |SHAP push| (%) =====
                                         D+1   D+2   D+3
time of year                            33.8  36.8  41.3
PM2.5 in the last 24 hours              14.1   5.6   3.8
temperature                             11.7  11.4  12.0
PM2.5 over the past week                 9.2  11.8  10.0
this station                             7.2   8.9   8.4
wind speed                               7.2   6.3   6.3
CAMS physics forecast                    6.3   7.2   7.2
farm fires in Punjab/Haryana yesterday   3.2   3.3   2.4
north-west wind                          2.4   3.0   2.7
humidity                                 2.0   2.3   2.5
rain                                     2.0   2.0   2.2
day of the week                          0.5   0.8   0.8
lockdown                                 0.2   0.3   0.2
festival days                            0.2   0.2   0.2
Chart: C:\Users\Abdulhaadi\code\aircast-delhi\.claude\worktrees\aircast-delhi-recap-ffd7e4\docs\figures\shap_importance.png

===== Example: the highest D+1 forecast of the test year =====
rohini, 21 Nov 2025: model average 75, forecast 361, actual 293 µg/m³
    up +90%: time of year
    up +44%: PM2.5 in the last 24 hours (376 µg/m³)
    up +19%: PM2.5 over the past week (308 µg/m³)

===== The 20 worst D+1 misses of the test year =====
      date      station  actual  forecast   miss  last24h  fires_last1d  wind_speed_mean  rain_total  is_diwali_window  is_festival  category_ok                                                                                                                                                                                 why
2025-10-21 punjabi_bagh   446.0     153.0 -293.0    233.0         223.0              4.4         0.4                 1            0        False                                             up +54%: time of year | up +33%: PM2.5 in the last 24 hours (233 µg/m³) | up +10%: wind speed (4 km/h) | down -21%: temperature (27 °C)
2026-03-26          ito   337.0      60.0 -277.0     55.0          29.0              6.3         0.0                 0            0        False                                                                          up +10%: temperature (28 °C) | up +8%: wind speed (6 km/h) | up +1%: rain (0 mm) | down -17%: time of year
2025-12-13       rohini   508.0     281.0 -227.0    257.0          48.0              2.4         0.0                 0            0         True                                                  up +79%: time of year | up +35%: PM2.5 in the last 24 hours (257 µg/m³) | up +16%: wind speed (2 km/h) | down -3%: humidity (66 %)
2025-12-13          ito   425.0     212.0 -213.0    195.0          48.0              2.4         0.0                 0            0        False                                                     up +70%: time of year | up +24%: PM2.5 in the last 24 hours (195 µg/m³) | up +15%: wind speed (2 km/h) | down -3%: this station
2025-10-21          ito   284.0     103.0 -182.0    182.0         223.0              4.4         0.4                 1            0        False                                              up +41%: time of year | up +16%: PM2.5 in the last 24 hours (182 µg/m³) | up +9%: wind speed (4 km/h) | down -23%: temperature (27 °C)
2025-12-14        okhla   432.0     256.0 -176.0    247.0          45.0              2.0         0.0                 0            0         True                                                     up +77%: time of year | up +32%: PM2.5 in the last 24 hours (247 µg/m³) | up +13%: wind speed (2 km/h) | down -2%: this station
2025-12-14  anand_vihar   506.0     332.0 -175.0    341.0          45.0              2.0         0.0                 0            0         True                up +80%: time of year | up +41%: PM2.5 in the last 24 hours (341 µg/m³) | up +15%: wind speed (2 km/h) | down -1%: farm fires in Punjab/Haryana yesterday (45 fires)
2025-12-13        okhla   376.0     208.0 -167.0    174.0          48.0              2.4         0.0                 0            0        False                                                     up +72%: time of year | up +19%: PM2.5 in the last 24 hours (174 µg/m³) | up +16%: wind speed (2 km/h) | down -3%: this station
2025-12-13  anand_vihar   470.0     304.0 -166.0    281.0          48.0              2.4         0.0                 0            0         True                                                  up +79%: time of year | up +42%: PM2.5 in the last 24 hours (281 µg/m³) | up +17%: wind speed (2 km/h) | down -3%: humidity (66 %)
2025-12-13 punjabi_bagh   418.0     255.0 -162.0    223.0          48.0              2.4         0.0                 0            0         True                                                  up +75%: time of year | up +29%: PM2.5 in the last 24 hours (223 µg/m³) | up +16%: wind speed (2 km/h) | down -3%: humidity (66 %)
2025-12-14     rk_puram   458.0     298.0 -160.0    268.0          45.0              2.0         0.0                 0            0         True                up +77%: time of year | up +40%: PM2.5 in the last 24 hours (268 µg/m³) | up +14%: wind speed (2 km/h) | down -1%: farm fires in Punjab/Haryana yesterday (45 fires)
2025-10-20        okhla   282.0     122.0 -160.0    132.0         171.0              3.9         0.0                 1            0        False                                               up +35%: time of year | up +13%: wind speed (4 km/h) | up +9%: PM2.5 in the last 24 hours (132 µg/m³) | down -6%: temperature (28 °C)
2025-11-11          ito   357.0     197.0 -159.0    248.0         432.0              6.8         0.0                 0            0        False                up +67%: time of year | up +27%: PM2.5 in the last 24 hours (248 µg/m³) | up +14%: PM2.5 over the past week (210 µg/m³) | down -7%: CAMS physics forecast (90 µg/m³)
2025-10-21   lodhi_road   247.0      92.0 -156.0    151.0         223.0              4.4         0.4                 1            0        False                                              up +40%: time of year | up +16%: PM2.5 in the last 24 hours (151 µg/m³) | up +9%: wind speed (4 km/h) | down -22%: temperature (27 °C)
2025-11-11       rohini   385.0     233.0 -152.0    281.0         432.0              6.8         0.0                 0            0        False                up +70%: time of year | up +28%: PM2.5 in the last 24 hours (281 µg/m³) | up +18%: PM2.5 over the past week (229 µg/m³) | down -7%: CAMS physics forecast (90 µg/m³)
2026-03-25          ito   217.0      65.0 -152.0     59.0          11.0              5.8         0.0                 0            0        False                                                                           up +7%: wind speed (6 km/h) | up +7%: temperature (25 °C) | up +1%: rain (0 mm) | down -16%: time of year
2025-11-08          ito   312.0     166.0 -146.0    245.0         378.0              7.1         0.0                 0            0        False up +62%: time of year | up +29%: PM2.5 in the last 24 hours (245 µg/m³) | up +11%: farm fires in Punjab/Haryana yesterday (378 fires) | down -15%: CAMS physics forecast (53 µg/m³)
2025-10-21        okhla   250.0     107.0 -143.0    199.0         223.0              4.4         0.4                 1            0        False                                             up +43%: time of year | up +25%: PM2.5 in the last 24 hours (199 µg/m³) | up +10%: wind speed (4 km/h) | down -22%: temperature (27 °C)
2025-12-14          ito   399.0     256.0 -142.0    309.0          45.0              2.0         0.0                 0            0         True                                                     up +77%: time of year | up +38%: PM2.5 in the last 24 hours (309 µg/m³) | up +14%: wind speed (2 km/h) | down -4%: this station
2025-11-21 punjabi_bagh   198.0     340.0  141.0    334.0          87.0              3.0         0.0                 0            0        False                                                             up +89%: time of year | up +42%: PM2.5 in the last 24 hours (334 µg/m³) | up +17%: PM2.5 over the past week (274 µg/m³)

Patterns:
  forecast too low: 19 of 20; too high: 1
  by month: {'Dec 2025': 9, 'Oct 2025': 5, 'Nov 2025': 4, 'Mar 2026': 2}
  dates with several stations: {'2025-12-13': 5, '2025-10-21': 4, '2025-12-14': 4, '2025-11-11': 2}
  by station: {'ito': 7, 'okhla': 4, 'punjabi_bagh': 3, 'rohini': 2, 'anand_vihar': 2, 'rk_puram': 1, 'lodhi_road': 1}
  AQI category still right on 7 of 20
  D+1 misses over 100 µg/m³: 52 of 2675 forecasts (1.9%)
```
