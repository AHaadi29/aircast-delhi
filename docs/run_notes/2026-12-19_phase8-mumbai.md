# Phase 8: Mumbai (2026-12-19)

`pytest -q` → 140 passed. Mumbai is live: `active_cities: [delhi, mumbai]`, one shared LightGBM model.

## Stations (config/stations.yaml)

Picked from `config/openaq_candidates_mumbai.csv` (42 OpenAQ locations): still reporting, history back to
2019-20, spread over coast / inland / traffic / industry: Colaba (6927), Worli (6959), Sion (6967), Kurla (6945),
Chakala-Andheri East (12024), Powai (6956), Borivali East (6965), Mahape Navi Mumbai (6943).

## Data

- PM2.5: OpenAQ archive only. **No Mumbai data Nov 2022 - Jan 2025** (the archive is empty there, like Delhi's
  2023). OpenCity (which filled Delhi's 2024 with CPCB files) now answers with a Cloudflare bot check, even
  for the Delhi dataset: not bypassed. Manual download is the only route if the hole matters.
- Weather 2019 onward and CAMS from Aug 2022 downloaded per city (`data/raw/weather/mumbai`, `data/raw/cams/mumbai`).
- **Error codes:** Mumbai sensors send exactly 985 (their ceiling) thousands of times (Colaba 2,559, Powai 1,658,
  Kurla 1,543, Sion 1,324, Worli 1,091 + 999.99), often flipping 0 ↔ 985 within one hour with odd values in
  between (Sion 30 Sep - 1 Oct 2025 read "985" for hours). Delhi has 2 readings at 985 in its history.
  New cleaning rules (settings `cleaning`): `error_values: [985, 999.99]` and `drop_tainted_hours`: an hour with
  any error code (or 0) loses all its readings. Share of hours dropped: Delhi ITO 0.9%, Lodhi Road 0.6%,
  others ~0; Mumbai Sion 1.0%, Powai 1.7%, Colaba 0.5%. Sion's max daily value went 985 → 336.
  (Delhi's history tables were cleaned before this rule; only new days get it.)

## Code changes (multi-city)

- `src/config.py`: `CITY_OF` (station → city), `FIRE_CITIES` (`crop_fire_smoke: true` in stations.yaml).
- `build_features`: `city` column; weather joined on (city, date); fire features set to empty outside fire cities.
- `history.py` / `live_data.py` / `weekly.py`: weather and CAMS fetched and topped up per city.
- `retrain.py` / `forecast.py`: the 80% range margin is per city (live misses of that city only).
- `explain.py`: for Mumbai, the "no fire data" push is reported as "this station", never as Punjab fires.
- `openaq._api_get`: waits and retries on HTTP 429 (16 stations can pass ~60 calls a minute).
- Dashboard: Delhi / Mumbai switch (hidden while only one city has data), map centred per city; About text.
- Telegram welcome lists both cities.

## Experiment: scripts/two_city_test.py

Same splits, same tuned settings (from Delhi, not re-tuned), same test window as Phase 4 (target days
Oct 2025 - 6 Oct 2026). Each model fit once on train + validation, scored once.
**Honesty:** Delhi's test year was already scored in Phase 4; here it is only a check that Mumbai doesn't hurt
Delhi. Mumbai's test year was seen for the first time. Nothing was tuned on these results.

```
===== Good PM2.5 days per station and year =====
  city      station  good_days      first       last  2019  2020  2021  2022  2023  2024  2025  2026
 delhi  anand_vihar        883 2024-01-01 2026-10-06     0     0     0     0     0   303   346   234
 delhi          ito       1101 2019-01-03 2026-10-06   144    16     0     0     0   351   346   244
 delhi   lodhi_road       1425 2019-01-03 2026-10-06   119   257   131    25     0   364   295   234
 delhi punjabi_bagh        950 2024-01-01 2026-10-06     0     0     0     0     0   358   347   245
 delhi     rk_puram        958 2024-01-01 2026-10-06     0     0     0     0     0   352   358   248
 delhi       dwarka       1532 2019-01-03 2026-10-06   176   186   105    88     0   366   360   251
 delhi       rohini       1446 2019-01-03 2026-10-06   160   166    92    63     0   353   362   250
 delhi        okhla       1493 2019-01-03 2026-10-06   152   173   109    96     0   361   354   248
mumbai       colaba        900 2019-06-29 2026-12-15   152   158   123    89     0     0   211   167
mumbai        worli       1068 2019-06-23 2026-12-15   165   187   102    78     0     0   259   277
mumbai         sion        950 2019-06-28 2026-12-10   152   191   103    68     0     0   205   231
mumbai        kurla        970 2019-06-21 2026-12-15   172   176    79    68     0     0   239   236
mumbai andheri_east        770 2020-12-09 2026-12-15     0    15   111    78     0     0   258   308
mumbai        powai        936 2019-06-21 2026-12-15   171   175    95    51     0     0   237   207
mumbai     borivali        686 2019-06-21 2026-12-15   164     6    32    76     0     0   212   196
mumbai       mahape        976 2019-06-28 2026-12-15   153   163    85    61     0     0   250   264 

Feature rows per city and split:
split   test  train  validation
city                           
delhi   8025  13023        8301
mumbai  6087  10497        3891 

D+1: fit on Delhi 7,108 + Mumbai 4,796 rows
D+2: fit on Delhi 7,108 + Mumbai 4,796 rows
D+3: fit on Delhi 7,108 + Mumbai 4,796 rows

===== TEST WINDOW MAE (µg/m³), same rows for every model =====
model       persistence  climatology  cams  delhi_only  mumbai_only  two_city
city_h                                                                       
delhi D+1          29.8         31.1  57.8        20.1         49.0      20.3
delhi D+2          32.7         31.1  58.0        20.9         54.2      21.5
delhi D+3          34.4         30.8  58.5        21.2         54.7      21.7
mumbai D+1         11.3         21.6  14.0        18.9         10.0      10.5
mumbai D+2         12.9         21.8  14.1        20.5         11.9      11.3
mumbai D+3         14.0         21.9  14.2        24.3         12.9      11.7

AQI category right:
model       persistence  climatology   cams  delhi_only  mumbai_only  two_city
city_h                                                                        
delhi D+1         0.521        0.511  0.261       0.638        0.371     0.637
delhi D+2         0.500        0.508  0.262       0.626        0.339     0.609
delhi D+3         0.469        0.512  0.262       0.634        0.342     0.619
mumbai D+1        0.728        0.492  0.648       0.554        0.718     0.711
mumbai D+2        0.691        0.489  0.652       0.529        0.661     0.681
mumbai D+3        0.666        0.486  0.650       0.509        0.641     0.679

Average real PM2.5 in the test window: {'delhi': 101.7, 'mumbai': 33.8}

Mumbai D+1 MAE by station:
model         persistence  climatology  cams  delhi_only  mumbai_only  two_city
station                                                                        
andheri_east          9.5         20.5   8.3        13.0          7.8       7.6
borivali              8.2         18.3  14.4        21.5          7.8       8.7
colaba                8.9         25.7  17.1        24.2          8.2       7.9
kurla                 8.2         18.1  12.8        18.5          8.5      10.3
mahape               11.0         28.8  15.5        20.2         11.0      11.6
powai                11.6         19.8  14.6        18.9          9.8       9.9
sion                 22.3         28.9  22.6        27.9         19.1      20.5
worli                10.1         14.6  11.2        13.1          8.2       7.6

===== 80% range, two-city model, walk-forward + calibration =====
 horizon   city  rows    n  coverage  below  above  width_mean  width_median
       1  delhi  2675 2675     0.826  0.061  0.114      89.477        51.158
       1 mumbai  2029 2029     0.759  0.160  0.081      30.797        25.735
       2  delhi  2675 2675     0.836  0.058  0.106      93.689        54.704
       2 mumbai  2029 2029     0.746  0.178  0.076      33.544        27.720
       3  delhi  2675 2675     0.837  0.062  0.100      93.830        53.967
       3 mumbai  2029 2029     0.740  0.180  0.080      34.819        27.498
```

The range numbers above use ONE calibration margin for both cities: Mumbai under-covers (75%), with too many
real values below the range. With a margin per city (scratch run, same walk-forward):

| | D+1 | D+2 | D+3 |
|---|---|---|---|
| Delhi coverage | 79.9% | 80.0% | 79.5% |
| Mumbai coverage | 79.6% | 79.0% | 77.6% |

→ per-city margins adopted.

**Findings**
- Zero-shot fails: Delhi's model in Mumbai misses by 18.9-24.3, worse than persistence. It expects Delhi levels.
- Mumbai-only is best at D+1 (10.0); the shared model is best at D+2/D+3 (11.3 / 11.7) and beats persistence
  at every horizon. Delhi pays 0.2-0.5 µg/m³ for sharing (20.3/21.5/21.7 vs 20.1/20.9/21.2).
- Decision: one shared model (one set of files, one weekly race, Mumbai benefits at D+2/D+3).
- Sion is the hardest Mumbai station (MAE ~20 vs ~8-11 elsewhere): its sensor is the most erratic.

## Live switch-on

- History release `history-data` rebuilt with Mumbai (pm25 2019-06 onward, weather 2019 onward, CAMS 2022-08 onward).
- Live models refit on all rows: 10,269 Delhi + 7,256 Mumbai per horizon, answers up to 2026-12-15,
  version `lgbm-2026-12-19`. Starting range margins (log): D+1 Delhi +0.033 / Mumbai +0.003, D+2 +0.015 / -0.011,
  D+3 +0.013 / -0.006.
- Dry run of the daily job (issue 18 Dec): all 16 stations forecast, e.g. Colaba 44 (likely 33-59),
  Rohini 170 (72-187).
- Weekly dry run: history topped up to 18 Dec for both cities; holdout 47 rows; kept champion.
- Known: on very dirty days several Delhi stations share the same low end (e.g. 72.0): the 10th-percentile
  tree model levels off. Already visible in the 16 Dec forecasts (91-94), not new.
