# AirCast Delhi: the full walkthrough, start to end

This is the whole project explained in one place, in the order it was built: what each part does,
where it sits, which tool it uses and **why that tool**, and the numbers that came out. Read it top to
bottom once, then use sections 7-9 to practise for interviews.

Everything here is backed by a file in the repo. The diary of each step is `docs/LEARNING_LOG.md`, and
every number comes from `docs/run_notes/`.

---

## 1. The project in one paragraph

Delhi's air is among the worst in the world every winter, and people plan their day around it (school,
a run, a mask). Government apps show today's AQI, but not a station-level forecast that says *why* and
proves how accurate it is. **AirCast Delhi forecasts the daily average PM2.5 (and its AQI category) at
8 Delhi monitoring stations for tomorrow, the day after and day 3 (D+1, D+2, D+3).** It gives each
forecast an 80% range and its top reasons, saves every forecast before the day happens, scores it
afterwards in public, retrains itself every week (only if the new model is at least as good) and can
send Telegram alerts. It runs by itself on GitHub every morning.

**Your 60-second pitch:**
> "I built a system that forecasts Delhi's PM2.5 one to three days ahead at eight stations. I combined
> four data sources: station readings from OpenAQ and CPCB, weather and the CAMS physics forecast from
> Open-Meteo, and crop-fire detections from NASA satellites. The model is LightGBM, trained on
> log PM2.5 with features that only use what's known at 6 AM, which I check with an automated leakage
> test. On a held-out year it misses by 20 µg/m³ the next day, a third less than the best simple
> forecast and far better than CAMS. Each forecast has a calibrated 80% range and SHAP reasons. It runs
> daily on GitHub Actions, scores its own forecasts, and retrains weekly with a champion-versus-challenger
> check. There's a Streamlit dashboard and a Telegram bot."

---

## 2. The big picture

### 2.1 Two jobs: training and forecasting

Every real ML system has two separate modes. Keeping them apart is an interview point by itself.

| | Training | Forecasting (inference) |
|---|---|---|
| When | Weekly (and while building) | Every morning at 06:15 IST |
| Input | Years of history | The last ~10 days + forecasts for the next 3 days |
| Output | Model files `models/model_d1.txt` ... | 24 numbers (8 stations × 3 days) + ranges + reasons |
| Code | `src/pipeline/weekly.py`, `retrain.py`, `src/models/` | `src/pipeline/daily.py` |

Both use **the same cleaning and feature code**. If training and live used different code, the model
would see different clues from the ones it learned on. That bug has a name: *training-serving skew*.

### 2.2 The pipeline, box by box

```
Data sources ─► 1. Ingest ─► 2. Clean ─► 3. Features ─► 4. Model ─► 5. Store ─► 6. Verify
 (4 APIs)       src/ingest   src/process  src/features   src/models  forecasts.db   (next day)
                                                                       │
                                                         7. Dashboard ◄┤► 8. Telegram alerts
                                                            app/         src/alerts
```

### 2.3 Folder map

```
config/          settings.yaml (every number), stations.yaml (the 8 stations), tuned model settings
data/            raw → processed → features (git-ignored), calendar/ (festivals, lockdown: committed)
src/ingest/      downloaders: openaq.py, cpcb.py, readings.py, weather.py, firms.py, cams.py
src/process/     clean.py (PM2.5), fires.py, cams.py
src/features/    build.py: the feature table and the 6 AM rule
src/models/      baselines, train, tune, walk_forward, quantile, final, explain
src/pipeline/    daily.py, live_data.py, forecast.py, store.py, retrain.py, history.py, weekly.py
src/dashboard/   queries.py (reads the database for the dashboard)
src/alerts/      telegram.py, bot.py
src/utils/       aqi.py (PM2.5 → AQI), plotting.py
app/             the Streamlit dashboard
scripts/         one-off runners for each build step (download, clean, train, test, explain…)
notebooks/       exploration (01 PM2.5, 02 weather, 03 fires)
tests/           19 test files, 131 tests
models/          the live model files + live_meta.yaml + retrain_log.csv
forecasts/       forecasts.db: every forecast and its score
.github/         daily.yml and weekly.yml (the robots)
docs/            the design guide, this walkthrough, the learning log, run notes, figures
```

**Why this layout:** each folder has one job (*separation of concerns*). Data flows left to right
(raw → processed → features) and is never edited in place, so you can always rebuild from the start.

---

## 3. Every tool, and why we picked it

| Tool | What it does here | Why this one |
|---|---|---|
| **Python 3.11** | The language for everything | 3.14 is installed too, but LightGBM and SHAP had no ready-made Windows packages ("wheels") for it, so installs failed. Pick the version your libraries support. |
| **venv** (`.venv`) | A private box of packages for this project | Stops version clashes with other projects; `requirements.txt` rebuilds it anywhere. |
| **pandas** | Tables: every dataset is a DataFrame | The standard for tabular data and time series in Python. |
| **Parquet** (via pyarrow) | File format for data tables | Much smaller and faster than CSV, and it keeps column types (dates stay dates, time zones stay). |
| **requests** | Calling web APIs | Simple and standard. |
| **boto3** | Downloading OpenAQ's archive from Amazon S3 | OpenAQ publishes history as files on S3; unsigned requests need no AWS account. |
| **python-dotenv** + `.env` | Loads API keys | Keys stay out of code and out of git. |
| **PyYAML** + `config/*.yaml` | Settings | Every number in one place; change it once, it changes everywhere. |
| **scikit-learn** | Linear (ridge) regression baseline, metrics | Standard, reliable, simple. |
| **LightGBM** | The main model (gradient-boosted trees) | Best family for tabular data of this size (~10k rows per horizon); learns interactions; handles missing values; fast; explainable with SHAP. |
| **Optuna** | Tuning LightGBM's settings | Smarter than trying every combination: it learns which areas score well and searches there. |
| **SHAP** (via LightGBM's built-in `pred_contrib`) | "Why" for each forecast | A fair, additive split of a forecast into each clue's push. |
| **matplotlib** | The static charts in `docs/figures/` | Full control for publication-style PNGs. |
| **Plotly** | Interactive charts and the map on the dashboard | Hover, zoom, maps, works inside Streamlit. |
| **Streamlit** | The dashboard | A Python script becomes a web app; free hosting on Streamlit Community Cloud. |
| **SQLite** | `forecasts/forecasts.db` | A whole database in one file: no server, can be committed to git, readable by the dashboard. |
| **pytest** | 131 automated tests | Catches mistakes the moment code changes. |
| **Jupyter** | Exploration notebooks | Try ideas and see charts quickly; anything useful moves into `src/`. |
| **GitHub Actions** | Runs the daily and weekly jobs | Free for public repos, runs on a schedule, keeps secrets encrypted. |
| **GitHub Releases** | Stores the history tables | Data stays out of git history but is downloadable by the weekly job. |
| **Telegram Bot API** | Alerts | Free, popular in India, no app to build; called directly with `requests`. |

**The data sources:**

| Source | What | Why |
|---|---|---|
| **OpenAQ** | PM2.5 from the government (CPCB/DPCC) stations, every 15 minutes | Free API + full archive on S3; the live feed each morning. |
| **CPCB files via OpenCity** | The same stations' PM2.5 for 2024-2025 | Fills OpenAQ's hole (Nov 2022 - Feb 2025 missing). |
| **Open-Meteo** | Hourly weather (history + forecast) and CAMS | Free, no key, asks for IST directly. |
| **CAMS** (Copernicus) | A physics model's PM2.5 forecast | A professional baseline to beat, and one more clue for the model. |
| **NASA FIRMS** | Fire hotspots seen by satellites over Punjab and Haryana | Crop-residue burning is a known cause of Delhi's autumn smog. |

---

## 4. The journey, step by step

### Phase 0: Setup

**Skeleton and rules.** Folders as above. `.env` holds the keys (`OPENAQ_API_KEY`, `FIRMS_MAP_KEY`) and
is in `.gitignore`; `.env.example` is the safe template that is committed.

**Config.** `config/settings.yaml` holds every number: time zone (Asia/Kolkata), horizons [1, 2, 3], issue
hour 6, the fire box around Punjab and Haryana, cleaning rules, splits, model settings, alert threshold.
`config/stations.yaml` lists the 8 stations and why each was chosen: Anand Vihar (busiest bus terminal +
highway, usually Delhi's worst), ITO (central traffic junction), Lodhi Road (green and residential, the
"cleaner" reference), Punjabi Bagh (west Delhi, first to get smoke on north-west winds), R.K. Puram (south
Delhi residential), Dwarka (south-west, near the airport), Rohini (north-west Delhi), Okhla (industrial).
A mix lets the model learn local differences.
`src/config.py` loads both and the keys; `get_key()` gives a clear error if a key is missing.

**Multi-city ready.** Stations sit under cities; Mumbai, Bengaluru, Kolkata and Lucknow are configured
but inactive (`active_cities: [delhi]`). Design choice: **one shared model** with station (and later city)
as a feature, because general physics (calm wind traps smoke) is shared and more data helps. **Weather per
city, pollution per station**: weather barely changes across a city, pollution changes street by street.

**Calendar.** `data/calendar/festivals.csv` (Diwali, Dussehra, Holi, New Year's Eve 2019-2026, Diwali with a
±2-day window because firework smoke lingers) and `special_periods.csv` (the 2020 COVID lockdown).
The model can't know a festival is coming unless we tell it. This is *domain knowledge as features*.

**PM2.5 → AQI** (`src/utils/aqi.py`). The model predicts PM2.5 (the physical measurement); people understand
AQI. CPCB's table maps PM2.5 bands to AQI bands, with a straight line inside each band. Example:
136 µg/m³ → 300 + (136 − 120) × 100/130 = **312, Very Poor**. Missing input returns `None`, never 0: a broken
sensor must never show "Good air". 18 tests, including a *property test*: more pollution never gives a better AQI.

Categories: Good 0-50, Satisfactory 51-100, Moderate 101-200, Poor 201-300, Very Poor 301-400, Severe 401-500.

**Two setup bugs worth knowing:**
- `pytest` couldn't import `src`, but `python -m pytest` could: `-m` puts the current folder on `sys.path`,
  the bare command doesn't. Fixed with `pytest.ini` (`pythonpath = .`).
- Python 3.14 was too new for LightGBM/SHAP wheels → the venv uses 3.11.

### Phase 1: Getting the data

**Finding the stations in OpenAQ** (`src/ingest/openaq.py`, `scripts/find_openaq_stations.py`). One API call
lists every PM2.5 location within 25 km of Delhi. `match_station()` picks, for each of our stations, the
candidate within 2 km (distance with the **haversine formula**, because the Earth is round), preferring a
name match, then one that is still reporting, then the longest history. If nothing is close it returns
`None`: wrong data is worse than no data. A test caught "ITO" matching inside "mon**ITO**ring", so names
are compared as whole words.

**Downloading history** (`scripts/download_history.py`). OpenAQ's archive is one small gzip CSV per station
per day on S3. 16 downloads run in parallel (`ThreadPoolExecutor`), a paginator lists >1,000 files, each
finished year is saved as Parquet and skipped on re-runs (*idempotent*: running twice = running once).
All times converted to IST.

**What the real data taught us:**
1. OpenAQ listed Okhla twice (a dead 2018 entry and the live one) → prefer "still reporting".
2. Readings come **every 15 minutes, not hourly** → `hourly_mean()` averages to clock hours before counting
   "16 valid hours". Good-day counts dropped 5-17%.
3. **A big hole:** no Indian government data in OpenAQ from Nov 2022 to Feb 2025.

**Filling the hole with CPCB files** (`src/ingest/cpcb.py`, `readings.py`). OpenCity republishes CPCB's
own 15-minute files for 2024-2025. Both sources cover 2025, so we compared them reading by reading: 7 stations
100% identical, Lodhi Road 98.9%. **The trap:** the files label times `+0000` (UTC) but the clock times are
really IST. Read as UTC, the sources only loosely agreed (correlation 0.74); shifted 5.5 hours, they matched
exactly. The loader drops the false label. `load_station_readings()` joins both and removes duplicates.
Result: 2024 went from 0 to 300-366 good days per station. **Accepted hole:** Nov 2022 - Dec 2023 (the
2017-2023 files were the AQI *index*, capped at 500, which can't be turned back into PM2.5).

**Weather** (`src/ingest/weather.py`): hourly temperature, humidity, rain, wind speed and direction for
Delhi's centre from Open-Meteo's archive (history) and forecast API (live), in IST.

**Fires** (`src/ingest/firms.py`, `src/process/fires.py`). Every hotspot in the Punjab/Haryana box since 2019
from two satellites (Suomi-NPP and NOAA-20), counted per IST day, skipping low-confidence ones.
Three lessons:
1. **Rate limit:** 5,000 transactions per 10 minutes; the downloader checks the quota and waits by itself
   (a full download takes ~30 minutes).
2. **A satellite outage looks like "no fires":** Suomi-NPP was silent on 32 busy fire days (e.g. 28 Apr -
   2 Jun 2026) → use the **higher** of the two satellites each day (the `fires` column).
3. **UTC dates put night fires on the wrong day:** the night pass is ~20:00 UTC = 01:30 IST next day → convert first.
Security: the FIRMS key is inside the URL, so no URL is ever printed.

**CAMS** (`src/ingest/cams.py`). Hourly PM2.5 from the CAMS physics model for each station since Aug 2022,
averaged per IST day. Two jobs: **baseline** ("beats a physics model" is a strong claim) and **feature**
(a physics + ML hybrid). In winter CAMS follows the ups and downs (correlation 0.7) but is about
**80 µg/m³ too low**; in the monsoon too high. Caveat: Open-Meteo's CAMS history is "best available"
(close to same-day), not what was issued 1-3 days earlier, so it is an *optimistic* baseline and is labelled so.
CAMS uses a ~45 km grid, so several stations share one value.

### Phase 2: Cleaning and exploring

**Cleaning** (`src/process/clean.py`), five steps in order:
1. Drop impossible values: below 0, above 1,000, or **exactly 0** (sensors report 0 when offline; Delhi's
   cleanest 1% of hours are still ~7 µg/m³).
2. Average the 15-minute readings to hours.
3. Remove a stuck sensor (same value 12+ hours in a row).
4. Fill gaps of 3 hours or less by **interpolation** (a straight line between neighbours); longer gaps stay empty.
5. Daily average midnight-to-midnight IST, kept only with **≥ 16 valid hours** (a day built from afternoon
   readings alone would look far cleaner than it was, because pollution peaks at night).

Order matters: remove bad values *before* filling gaps, or a frozen 0 becomes a neighbour for the line.
Result: 9,788 good station-days at that point (5.7 to 688 µg/m³).

**Exploring** (notebooks 01-03, 9 charts in `docs/figures/`). Each finding became a feature:

| Finding | Number | Feature |
|---|---|---|
| Stations differ | Anand Vihar 128 vs Lodhi Road 78 µg/m³ | station |
| Winter nights are worst | 252 at 11 PM vs 148 at 4 PM | last-24-hours values |
| Diwali | ~125 before, 278 on Diwali + the day after (2.2×) | Diwali window flag |
| Calm days are dirty (Oct-Feb) | 220 under 4 km/h vs 107 over 13 km/h | wind speed |
| Rain cleans | 112 rainy vs 170 dry | rain |
| Two burning seasons | May and Oct-Nov | fire counts |
| Fires + north-west wind | >500 fires: 209 with NW wind vs 162 without | fires × NW wind |
| Seasons | November 221 vs July 38 (5.9×) | time of year |

Two habits: **compare like with like** (calm vs windy only inside Oct-Feb, otherwise you're comparing
seasons), and **correlation isn't causation** (fires and cold, still weather both peak in November).

### Phase 3: Features and baselines

**The feature table** (`src/features/build.py` → `data/features/features.parquet`). One row = "a forecast
issued at 6 AM IST on `issue_date`, for `target_date` = issue date + horizon, at one station".
29,349 rows at first.

**THE RULE (no leakage):** a feature may only use what is known at 6 AM on the issue date.

| Group | Features | Describes |
|---|---|---|
| Pollution history | `pm25_last24h` (6 AM yesterday → 6 AM today), `pm25_max_last24h`, `pm25_yesterday`, `pm25_lag2`, `pm25_lag3`, `pm25_roll7`, `pm25_trend` | the past |
| Fires | `fires_last1d` (yesterday), `fires_last3d` | the past |
| Weather | `wind_speed_mean/min`, `wind_u`, `wind_v`, `nw_wind`, `temp_mean`, `temp_range`, `humidity_mean`, `rain_total` | the target day (from forecasts) |
| Interaction | `fires_x_nw_wind` | fires that the wind can bring |
| Calendar | day of week, weekend, month and day-of-year as sin/cos, Diwali window, festival, lockdown | the target day |
| CAMS | `cams_pm25` | the target day |
| Station | `station` (categorical) | which station |

Clever bits:
- **Wind as u/v:** 359° and 1° are both "from the north", but as numbers they look far apart. Splitting
  speed + direction into east-west (u) and north-south (v) pushes fixes it.
- **`nw_wind`:** how hard the wind blows *from* the north-west (Punjab's direction), 0 otherwise.
- **Months on a circle (sin/cos):** December sits next to January.

**The no-leakage test** (`tests/test_features.py`): build the table, then replace every value from 6 AM on
with 999, build it again, and check the history features didn't move. If one moved, it was reading the future.

**Splits by date, never random** (by target date): train ≤ Sep 2024, validation Oct 2024 - Sep 2025,
test Oct 2025 onward. Random splits would let the model see tomorrow while "predicting" today.

**Baselines** (`src/models/baselines.py`): without them "MAE 20" means nothing.
- **Persistence:** tomorrow = the last 24 hours.
- **Climatology:** the usual value for this station and week of year (learned only from earlier years).
- **CAMS:** the physics model.
All scored on exactly the same rows (fair comparison). **MAE** = mean absolute error = the average miss
in µg/m³. Persistence wins at D+1 but fades; climatology is flat and wins from D+2. A good model should
blend "today" with "normal for the season".

### Phase 4: The model

**Step 1, first models** (`src/models/train.py`). One model per horizon, trained on train, scored on validation:

| Validation MAE | D+1 | D+2 | D+3 |
|---|---|---|---|
| Best baseline | 32.8 | 36.9 | 37.0 |
| Linear regression | 38.7 | 39.3 | 40.7 |
| **LightGBM** | **25.4** | **27.1** | **27.9** |

- **Linear regression** = a weighted sum of features. It can't learn "low wind matters a lot in winter and
  barely in monsoon" (an interaction), so it lost even to persistence.
- **Gradient boosting (LightGBM)** builds many small decision trees, each one trained on the mistakes the
  earlier ones still make. Trees learn interactions and handle missing values by themselves.
- **Log target:** train on log(1 + PM2.5), convert back with exp(x) − 1, so a few 500 µg/m³ days don't dominate.
- **Early stopping:** keep adding trees while the validation score improves; stop after 100 trees with
  no improvement. More trees past that point = memorising (*overfitting*).

**Step 2, tuning** (`src/models/tune.py` → `config/lightgbm_tuned.yaml`). Optuna tried 60 combinations of
**hyperparameters** (settings chosen before training: `num_leaves`, `min_data_in_leaf`, `learning_rate`…)
per horizon. To keep "choosing the number of trees" and "scoring" apart, the validation year was split by
month: Oct/Dec/Feb/Apr/Jun/Aug pick the trees, the other six months give the score. Tuning gained 3-6%
(29.6 → 27.8 at D+1), much less than the jump from baselines to LightGBM: good features matter more.

**Step 3, walk-forward** (`src/models/walk_forward.py`). For each month: train on everything known before
it, forecast it, move on (an expanding window). **The gap:** a D+3 forecast for 1 Dec is made on 28 Nov,
when 28-30 Nov answers aren't known, so training stops before the first issue date. LightGBM won 10/11/10
of 12 months; it lost only in monsoon by ~1 µg/m³. November is the hardest month.

**Step 4, the 80% range** (`src/models/quantile.py`). Two more LightGBM models per horizon learn the 10th and
90th **percentiles** (quantile regression: the 90% model is punished 9× more for being too low than too
high, so it settles where 1 day in 10 is above it). Fit once, the range only covered ~70% (recent years are
cleaner than old ones). Fix: refit monthly and **calibrate** (conformal): look at how far real values fell
outside the ranges over the last 90 known days and widen or narrow both ends by the amount that makes 80% fit.
Result: 79.4 / 79.9 / 80.3% coverage.

**Step 5, the final test, scored once** (`src/models/final.py`). Train on train + validation, score once on
the locked test year (Oct 2025 - 6 Oct 2026):

| Test MAE | D+1 | D+2 | D+3 | AQI category right (D+1) |
|---|---|---|---|---|
| Persistence | 29.8 | 32.7 | 34.4 | 52% |
| Climatology | 31.1 | 31.1 | 30.8 | 51% |
| CAMS (optimistic) | 57.8 | 58.0 | 58.5 | 26% |
| Linear | 24.5 | 25.0 | 25.2 | 58% |
| **LightGBM** | **20.1** | **20.9** | **21.2** | **64%** |

Refit monthly it won **13/13** months, range coverage 79.6 / 79.8 / 79.1%. Why the test year stays locked:
every number you look at while choosing something becomes a little optimistic; the one never looked at is honest.

**Step 6, SHAP and the worst days** (`src/models/explain.py`). **SHAP** starts from the model's average
forecast and gives each feature a fair share of the difference to this forecast. Because the model works in
log PM2.5, shares become percentages that multiply ("up +16%"). The 30 features are grouped into 14
readable groups (`explain.GROUPS`), pushes under 1% are hidden. Biggest drivers: time of year, then the last
24 hours, then temperature. **Worst 20 D+1 misses:** 19 are under-forecasts, clustered on the day after
Diwali 2025 (forecast 90-150, actual 250-450) and the 13-14 Dec 2025 smog. Only 1.9% of D+1 forecasts miss
by more than 100 µg/m³.

### Phase 5: Making it live (the daily pipeline)

`python -m src.pipeline.daily`, run by `.github/workflows/daily.yml` at **06:15 IST** (cron `45 0 * * *` in UTC).
What happens, in order:

1. **Refuse to run early.** Before 6 AM IST the night's data isn't complete, so it stops (a manual run can
   pass a past `issue_date`).
2. **Fetch** (`live_data.py`): last 10 days of PM2.5 per station from the OpenAQ API (using the sensor that
   reported most recently, timestamps = end of each 15-minute period to match the archive), the 4-day weather
   forecast and CAMS forecast from Open-Meteo, the last 5 days of fires from FIRMS near-real-time.
   **If a source fails, it continues** (LightGBM handles missing values) and the run is marked "degraded".
3. **Clean** with the training rules; drop readings from 6 AM on (no leakage even if the job runs late).
4. **Build features** with the *same* `build_features` used in training (`forecast.py`).
5. **Forecast** D+1..D+3 with the live models, the 80% range, and SHAP reasons.
6. **Calibrate the range:** with ≥ 30 verified live forecasts per horizon, use the live misses of the last
   90 days; otherwise the margin computed at retrain time (`models/live_meta.yaml`).
7. **Save** to `forecasts/forecasts.db` (`store.py`); saving the same day twice doesn't duplicate (idempotent).
8. **Store actual values** for the past days so earlier forecasts get scored.
9. **Telegram step** (skipped without a token; never fails the run).
10. GitHub commits the updated `forecasts.db` back to the repo.

**The database** (`store.py`), SQLite with 4 tables + 1 view:
`runs` (one row per morning, model version, notes), `forecasts` (station, horizon, forecast, low, high,
category, reasons), `actuals` (real daily averages), `cams`, and the **`verification` view**, which joins
forecasts with actuals and computes the error, persistence's error, and whether the real value fell inside the range.

**Why verification matters:** each forecast is stored *before* the day happens. It can't be faked afterwards,
so it is the most honest accuracy number there is.

### Phase 6: Dashboard and alerts

**Dashboard** (`app/streamlit_app.py` menu + `app/views.py` pages + `src/dashboard/queries.py`):
1. **Forecast:** pick a day (D+1/2/3) and a station; three cards (AQI, category, PM2.5, "likely X-Y"),
   a map of all stations coloured by AQI category, "Why" reasons, and a table of all stations.
2. **Accuracy:** live misses vs the simple forecast (once checked), and the test-year results with a
   rolling-error chart (from `app/data/backtest_test_year.csv`).
3. **Insights:** the exploration charts and SHAP chart with one-line explanations.
4. **About:** method, data credits, limitations.
The database is opened read-only and cached (`st.cache_data`, keyed on the file's modified time). Streamlit
re-runs the whole script on every click, which is why caching matters. `app/requirements.txt` keeps the
hosted app small (no LightGBM needed to *show* forecasts).

**Telegram** (`src/alerts/telegram.py`, `bot.py`). Commands: `/start`, `/station`, `/today`, `/tomorrow`,
`/stop`, `/help`. **Alert rule:** tomorrow's AQI ≥ 201 (Poor or worse) or a jump of 2+ categories, at most
once per forecast day (to avoid *alert fatigue*). Subscribers' chat ids are personal data: kept in a
git-ignored `forecasts/subscribers.db` (on GitHub: in the Actions cache), never committed. The token URL is never printed.

### Phase 7: GitHub, weekly retrain, polish

**GitHub.** Public repo `AHaadi29/aircast-delhi`; keys stored as encrypted **Secrets**
(`OPENAQ_API_KEY`, `FIRMS_MAP_KEY`, `TELEGRAM_BOT_TOKEN`), passed to the jobs as environment variables.

**Weekly retrain** (`src/pipeline/history.py`, `weekly.py`, `.github/workflows/weekly.yml`, Monday 04:00 IST):
1. Download the 5 history tables (PM2.5 hourly + daily, weather, fires, CAMS; ~2.5 MB) from the
   **`history-data` GitHub release** (data stays out of git history).
2. **Top them up**: refetch from 3 days before each table's end (the tail may be incomplete) up to
   yesterday, clean the same way, replace the overlap. Weather days count only with all 24 hours.
3. Rebuild the feature table; keep rows up to the last day weather and CAMS fully cover.
4. **Champion vs challenger:** champion = the live models. Holdout = the newest days the champion never saw
   (max 28 days). Challenger = same recipe trained on everything *before* the holdout. Score both on the holdout.
5. If the challenger is no more than **2% worse** (average MAE over the 3 horizons) → refit on everything and
   replace the live models; otherwise keep the champion. Need ≥ 30 new rows per horizon to decide at all.
6. Log the decision in `models/retrain_log.csv`, upload the topped-up tables, commit the models.

**First run (16 Dec 2026):** holdout 18 Nov - 15 Dec, champion 52.1 vs challenger 48.6 µg/m³ → promoted.
Live model is now `lgbm-2026-12-16`, trained on 10,269 rows per horizon up to 15 Dec 2026. (Those MAEs are
high because late Nov - Dec is Delhi's hardest season.)

**Why bother:** air changes (fewer crop fires each year, new sensors): a model that never learns goes stale
(*data drift*). But blind retraining could let one bad week of sensor data break it. The check gives the
benefit without the risk.

**Polish:** README with a demo GIF, diagram, results, findings and limitations; LinkedIn draft
(`docs/linkedin_post.md`); GitHub Actions updated to current versions; manual "issue date" box for the daily job.

---

## 5. One forecast, traced end to end

**Rohini, forecast issued 6 AM Tuesday 15 Dec 2026, for Wednesday 16 Dec (D+1).**

1. **Data fetched:** Rohini's PM2.5 for 5-15 Dec from OpenAQ; Delhi's weather forecast for 16 Dec (wind
   ~3 km/h, ~14 °C); CAMS's forecast for Rohini on 16 Dec (127 µg/m³); fires 10-14 Dec.
2. **Cleaned** (15-min → hourly, zeros and stuck values removed, short gaps filled), cut at 6 AM.
3. **Feature row built:** last 24 hours, yesterday, 7-day average, trend, fires, wind u/v, `nw_wind`,
   temperature, December on the circle, not a festival, CAMS 127, station = rohini.
4. **Model:** `model_d1.txt` → 260 µg/m³ (log space → exp − 1). Range models + calibration →
   **likely 79-338**. AQI: 260 µg/m³ → **408, Severe**.
5. **Reasons (SHAP):** up +92% time of year; up +16% wind speed (3 km/h, calm air); up +16% CAMS forecast;
   down −5% temperature.
6. **Stored** in `forecasts.db`, committed to GitHub by the bot, shown on the dashboard.
7. **Next morning:** the real 16 Dec average for Rohini came in at **243.6**. Miss: 16.8 µg/m³, inside the
   range. Persistence ("same as the last 24 hours", 118.3) missed by 125.3, because the air got much dirtier
   overnight.

**The first live check (all 8 stations, issued 15 Dec for 16 Dec):** model average miss 17.5 µg/m³,
persistence 100.2, **8 of 8 inside the range**. One day is far too few to judge, but the record is now
building automatically.

---

## 6. Numbers to remember

| | |
|---|---|
| Stations | 8 (Delhi), 3 horizons, issued 6 AM IST |
| History | Feb 2019 → now, hole Nov 2022 - Dec 2023 |
| Feature rows | 29,349 at build; live models now train on 10,269 per horizon |
| Splits | train ≤ Sep 2024 · validation → Sep 2025 · test Oct 2025 → Oct 2026 |
| Test MAE LightGBM | 20.1 / 20.9 / 21.2 µg/m³ (D+1/2/3) |
| Best simple forecast | 29.8 / 31.1 / 30.8 → about one third less error |
| CAMS | 57.8 → LightGBM ~65% less error (optimistic CAMS) |
| AQI category right (D+1) | 64% vs 52% persistence |
| Months won (walk-forward, test) | 13 / 13 |
| 80% range coverage (test) | 79.6 / 79.8 / 79.1% |
| Worst misses | 19 of 20 under-forecasts: day after Diwali, mid-Dec smog |
| Calm vs windy (Oct-Feb) | 220 vs 107 µg/m³ |
| Fires >500 with/without NW wind | 209 vs 162 µg/m³ |
| Diwali jump | 2.2× |
| CAMS in winter | ~80 µg/m³ too low, correlation 0.7 |
| First weekly retrain | 52.1 → 48.6 (promoted) |
| Tests | 131 |

---

## 7. The bugs we caught (great interview stories)

1. **Fake UTC timestamps:** CPCB files said `+0000` but were IST. Spotted because two sources that should
   match only correlated 0.74; a 5.5-hour shift made them identical. *Lesson: cross-check sources.*
2. **15-minute readings counted as hours:** a 4-hour day passed the 16-hour rule. *Lesson: check assumptions
   against real data, not the docs.*
3. **Zeros that aren't clean air:** offline sensors report 0. *Lesson: missing is not zero.* (It came up
   three times: PM2.5 zeros, the OpenAQ hole, the satellite outage.)
4. **A satellite outage looked like no fires** → use the higher of two satellites.
5. **Night fires on the wrong day** (UTC vs IST dates).
6. **"ITO" matched "monITOring"** → whole-word matching, caught by a test.
7. **Duplicate station ids** in OpenAQ → prefer still-reporting.
8. **Ranges too narrow (70%)** when fit once → monthly refit + calibration.
9. **Live timestamps** had to use the period *end* to match the archive.
10. **A retired sensor** at one station gave no live data → pick the sensor that reported last.
11. **Partial last days** in the history tables (e.g. fires on 10 Oct: 8 → really 75) → refetch an overlap.

---

## 8. Limitations, and what I'd do next

**Limitations (say these before the interviewer does):**
- Live weather is a *forecast*; training used actual weather → live accuracy will be a bit worse than test.
- Rare events (Diwali, sudden smog, dust storms) are under-forecast; only 5 Diwalis in the data.
- The Nov 2022 - Dec 2023 hole.
- 8 stations, one city.
- CAMS baseline is optimistic (best-available history, not as-issued).
- The festival calendar must be updated by hand each year.
- After the first week, the champion vs challenger check compares on only about a week of new days.

**Next steps:**
- Use the saved as-issued CAMS forecasts (`--snapshot`) for an honest CAMS baseline and feature.
- Add boundary-layer height (`blh_min`, how low the "lid" on the air is) and PM10.
- More cities with one shared model; test on a city the model never saw (generalisation).
- Report live accuracy monthly once a season of verified forecasts exists.

---

## 9. Interview questions, with short answers

**Why LightGBM and not deep learning?** Tabular data, ~10k rows per horizon: tree boosting is the strongest
family there, handles missing values, learns interactions, trains in seconds, and SHAP explains it. A deep
model would need far more data and be harder to explain.

**How did you avoid data leakage?** Every row is a forecast made at 6 AM; history features use only data
before 6 AM; weather/calendar/CAMS describe the target day because real forecasts exist for them at 6 AM.
Splits are by date. An automated test overwrites the future with 999 and checks the history features don't change.
Walk-forward folds leave a gap so training answers were known at issue time.

**Why predict PM2.5 and not AQI?** PM2.5 is the physical quantity and smooth; AQI is a stepwise man-made
conversion. Convert after predicting.

**Why the log transform?** PM2.5 is skewed: a few 500+ days would dominate the loss. Log evens it out, and
SHAP pushes become percentages.

**How do you know it works in real life?** Every forecast is saved before the day and scored after it; the
dashboard shows live misses next to persistence. First check: 17.5 vs 100.2 µg/m³.

**How do you know the 80% range is honest?** Quantile models plus conformal calibration on the last 90 days;
measured coverage 79-80% on the test year; live, the range recalibrates on real misses.

**What's the biggest weakness?** Rare spikes (Diwali, sudden smog) are under-forecast, and live accuracy
depends on weather-forecast quality.

**How does it handle a broken data source?** Each source is fetched separately; a failure becomes a note,
the forecast still runs (LightGBM handles missing values) and the run is marked degraded. Weekly retraining
keeps the old model if new data makes things worse.

**How do you retrain without making it worse?** Champion vs challenger on days neither model has seen;
promote only if not more than 2% worse; log every decision.

**Why did LightGBM beat linear regression so clearly?** Interactions: calm wind matters hugely in winter and
barely in monsoon. Trees learn that; a weighted sum can't.

**Why does persistence get worse from D+1 to D+3 but climatology doesn't?** Persistence copies today, which
says less and less about days further away; climatology ignores today entirely, so it's equally good (or bad) at any horizon.

**How would you scale to all of India?** More stations from OpenAQ, one shared model with station/city
features, move from SQLite to Postgres, run cities in parallel.

**What surprised you?** Fires only matter much when the wind blows from the north-west, and calm days are
twice as dirty as windy ones. Wind is the real switch.

**Why include CAMS if you have ML?** It's a professional baseline to beat, and a useful clue: it has the
right shape but the wrong level for Delhi, and the model learns the correction.

---

## 10. Where to find things

| You want… | Look at |
|---|---|
| The design | `docs/AQI_Forecaster_Guide.md` |
| Each step's story | `docs/LEARNING_LOG.md` |
| Every number | `docs/run_notes/` |
| Every setting | `config/settings.yaml` |
| The live models and their history | `models/live_meta.yaml`, `models/retrain_log.csv` |
| Every forecast and its score | `forecasts/forecasts.db` (`verification` view) |
| The robots | `.github/workflows/daily.yml`, `weekly.yml`; github.com/AHaadi29/aircast-delhi/actions |
| How to run it | `README.md`, `SETUP.md` |
