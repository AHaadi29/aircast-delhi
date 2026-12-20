# 📓 Learning Log: what we built, why, and what you learned

A running diary of the project. Each entry explains what was built, where it sits
in the architecture (guide Section 5) and the concept behind it. Read this before
interviews: it's the story of your project.

---

## Phase 0, Step 1: Project skeleton

**What:** Created the folder structure from guide Section 15.

**Why:** Each folder has one job:
- `src/`: reusable code, split by pipeline stage (`ingest` → `process` → `features` → `models` → `pipeline`)
- `data/raw` → `data/processed` → `data/features`: data moves left to right and is never edited in place
- `notebooks/`: exploration only; anything useful moves into `src/`
- `config/`: settings live in YAML files, not buried in code

The empty `__init__.py` files turn folders into Python **packages**, so we can write
`from src.utils.aqi import pm25_to_aqi`. The `.gitkeep` files let Git keep empty folders.

**Concept: separation of concerns.** When something breaks, you know exactly which folder to look in.

---

## Phase 0, Step 2: Secrets and dependencies

**Files:** `.gitignore`, `.env.example`, `requirements.txt`

- **`.env`** holds your real API keys. `.gitignore` makes sure Git never uploads it.
  `.env.example` is the safe template we *do* commit, so others know which keys they need.
- **`requirements.txt`** lists every package with a minimum version. Anyone can recreate
  your environment with one command. Each line has a comment saying why we need it.
- **Big data is git-ignored:** raw downloads can be hundreds of MB. We commit the *code
  that downloads them*, not the files.

**Concept: reproducibility.** Someone else (or you, on a new laptop) can rebuild everything.

**Interview check:** *"How do you keep API keys out of your repo?"* → `.env` + `.gitignore`,
and GitHub Secrets for automation (Phase 5).

---

## Phase 0, Step 3: Configuration files

**Files:** `config/settings.yaml`, `config/stations.yaml`, `src/config.py`

- `settings.yaml`: time zone, forecast horizons, the Punjab/Haryana fire box,
  cleaning rules, alert threshold. Change a number here, and it changes everywhere.
- `stations.yaml`: the 8 stations we'll forecast, and *why* each was picked
  (worst traffic, cleanest reference, industrial, first to get smoke on NW winds…).
  A mix like this lets us show the model learns local differences.
- `src/config.py`: the single place that loads these files and the `.env` keys.
  `get_key()` gives a clear error message if a key is missing, instead of a confusing crash later.

**Concept: configuration over hard-coding.**

---

## Phase 0, Step 4: Calendar data

**Files:** `data/calendar/festivals.csv`, `data/calendar/special_periods.csv`

Diwali, Dussehra, Holi and New Year's Eve dates for 2019–2026, with a "window" (Diwali ±2 days)
because firecracker smoke lingers. Also the 2020 COVID lockdown, when air was unusually clean.

**Why:** the model can't know a festival is coming unless we tell it. Without the lockdown flag,
the model could "learn" that spring 2020-style clean air is normal.

**Concept: domain knowledge as features.** This is knowledge you add that raw data alone doesn't contain.

---

## Phase 0, Step 5: PM2.5 → AQI conversion (+ tests)

**Files:** `src/utils/aqi.py`, `tests/test_aqi.py`

- Our model predicts **PM2.5**; people understand **AQI**. This converts between them using
  CPCB's bands and linear interpolation inside each band.
  Worked example: 136 µg/m³ → 300 + (136−120)×100/130 = **312 (Very Poor)**.
- Missing input returns `None`, not 0. A broken sensor must never show up as "Good air."
- **18 tests** check known values, every band edge, missing values, negative input, and that
  more pollution never gives a better AQI (a **property test**).

**Concept: unit testing.** Tests are small programs that check your code automatically.
If you change `aqi.py` later and break something, `pytest` tells you immediately.

**Interview check:** *"Why predict PM2.5 instead of AQI?"* → PM2.5 is the physical measurement;
AQI is a man-made, stepwise conversion. Models learn smoother patterns from raw values.

---

## Phase 0, Step 6: First ingestion script and a health check

**Files:** `src/ingest/weather.py`, `scripts/check_setup.py`

- `weather.py` downloads hourly Delhi weather from Open-Meteo (no key needed):
  history for training, forecasts for daily use. It requests IST directly,
  downloads one year at a time, and saves Parquet files to `data/raw/weather/`.
- `check_setup.py` checks Python, packages, keys and whether each API answers.

**Concept: an API** is a URL that returns data (JSON) instead of a web page. We send
parameters (location, dates, variables) and get back numbers.

---

## Phase 0, Step 7: Multi-city ready

**Files:** `config/stations.yaml`, `config/settings.yaml`, `src/config.py`,
`src/ingest/weather.py`, `tests/test_config.py`

**What changed:** `stations.yaml` now groups stations under cities (Delhi, plus
Mumbai, Bengaluru, Kolkata and Lucknow waiting with no stations yet).
`settings.yaml` has `active_cities: [delhi]`. Adding a city later means
picking its stations and adding it to that list. No code changes needed.

**Design decisions (interview gold):**
- **One shared model, not one model per city.** City and station become features.
  The model learns general physics (low wind traps pollution everywhere) plus each
  city's personality (Mumbai's sea breeze, Delhi's crop-fire smoke). More cities
  = more data = better general rules.
- **Weather per city, pollution per station.** Weather barely changes across one
  city, but pollution changes a lot from street to street (Anand Vihar vs Lodhi Road).
- **The killer experiment (later):** train on 4 cities, test on a 5th the model has
  never seen. If it still works, it learned real patterns, not one city's quirks.
  This is called testing **generalisation**.

**Concept: designing for change.** We made the cheap decision (config structure)
now, while the project is small, so expanding later is easy.

**Interview check:** *"Why one model for all cities instead of one per city?"*

---

## Phase 0, Step 8: Fixes found during setup

**Files:** `pytest.ini`, `SETUP.md`

Two things broke the first time Phase 0 was run end to end on Windows. Both are
worth understanding, because both are really about *how Python finds things*.

### 1. `pytest -q` could not import our own code

The documented command failed on both test files:

```
ModuleNotFoundError: No module named 'src'
```

The confusing part: `python -m pytest -q` worked perfectly. The difference is one
line in Python's rulebook:

- `python -m pytest` adds **the folder you are standing in** to `sys.path`
  (Python's list of places to look for code), so `from src.utils.aqi import ...` works.
- The bare `pytest` command does **not**. Pytest only adds the folder each *test*
  file lives in, which is `tests/` - and `src/` is not inside `tests/`.

So the tests were never broken; Python simply could not see our package. The fix is
`pytest.ini`, a settings file pytest reads automatically whenever you run it here:

```ini
[pytest]
pythonpath = .
testpaths = tests
```

- `pythonpath = .` means "also look in the project root", so both commands work now.
- `testpaths = tests` stops pytest from wandering into `.venv` or `notebooks`.

**Concept: `sys.path`.** An `import` can only find code that is on Python's search
path. Most "module not found" errors are not missing files - they are files Python
was never told to look for. Checking `sys.path` is usually the fastest way to tell
the two apart.

**Interview check:** *"Why would `pytest` fail while `python -m pytest` passes?"*
→ `-m` puts the current directory on `sys.path`; the bare command does not.

### 2. Python 3.14 was too new for our ML packages

This laptop's default `python` is 3.14, but the venv was built with `py -3.11`
instead, and SETUP.md now says so.

LightGBM and SHAP ship **wheels**: pre-built, ready-to-install packages, compiled
per Python version and per operating system. When a Python version is very new, those
wheels do not exist yet, so `pip` falls back to building from source - which needs a
C++ compiler most beginners do not have installed, and produces a wall of errors that
has nothing to do with your code.

Picking a slightly older Python (3.11) sidesteps all of it. The project only requires
3.10+, so nothing is lost.

**Concept: version pinning as risk management.** Newest is not safest. For a stack
you depend on rather than develop, choose the version your libraries already support.

**Interview check:** *"Why not just use the newest Python?"* → wheel availability;
the newest release often has no pre-built packages for the scientific stack yet.

---

## ✅ Your Phase 0 to-do (see SETUP.md)

- [ ] Create `.venv` and install `requirements.txt`
- [ ] Get the OpenAQ and NASA FIRMS keys, put them in `.env`
- [ ] `python scripts/check_setup.py` → all OK
- [ ] `pytest -q` → 22 passed
- [ ] `python -m src.ingest.weather` → prints Delhi weather
- [ ] `git init` and push to GitHub

**Next: Phase 1.** Find our stations' OpenAQ IDs, download PM2.5 history from the S3 archive,
download weather history, and make your first chart of Delhi's winter spikes.

---

# Phase 1: Get the data

## Phase 1, Step 1: Finding our stations in OpenAQ

**Files:** `src/ingest/openaq.py` (part 1), `scripts/find_openaq_stations.py`

**The problem:** our `stations.yaml` has station *names* and *rough* coordinates, but to
download data we need each station's **OpenAQ id** (a number like 2178).

**How it works:**
1. One API call: "every PM2.5 location within 25 km of Delhi's centre" (25 km is the API's maximum).
   The full list is saved to `config/openaq_candidates_delhi.csv`. Open it in VS Code to see
   every station that exists.
2. For each of our stations, `match_station()` picks the best candidate:
   - must be **within 2 km** (distance computed with the **haversine formula**, since the Earth is round,
     so you can't just subtract coordinates)
   - prefer a **name match** ("Anand Vihar" inside "Anand Vihar, New Delhi - DPCC")
   - then the **longest history** (earliest first reading), then still reporting recently
   - if nothing is close, return `None` instead of guessing. Wrong data is worse than no data.
3. With `--write`, the ids are written into `stations.yaml` by editing the text, not re-saving
   the YAML, because re-saving would delete all our comments.

**A bug the tests caught:** a simple "is this text inside that text" check would match
"ITO" inside "mon**ITO**ring". So we compare whole words, and only allow the
spaces-removed comparison ("RK Puram" vs "R K Puram") for multi-word names.

**Concept: defensive matching.** Real-world names are messy. Be strict, and show the human the result to check.

**Interview check:** *"How did you map your stations to the data source?"*

---

## Phase 1, Step 2: Downloading years of history

**Files:** `src/ingest/openaq.py` (part 2), `scripts/download_history.py`

**Where the data lives:** OpenAQ publishes everything on **AWS S3** (Amazon's file storage), in a public
bucket. No AWS account needed: we make "unsigned" requests. Files are organised as
`records/csv.gz/locationid=<ID>/year=<YYYY>/month=<MM>/`, **one small gzip CSV per station per day**.

**Making it fast and safe:**
- ~365 files per station per year → we download **16 at a time in parallel** (`ThreadPoolExecutor`).
- S3 lists at most 1,000 files per request → we use a **paginator** to get them all.
- Each finished year is saved as a **Parquet** file. Re-running **skips finished years**, so you can stop
  with Ctrl+C and resume. The current year is always refreshed because it keeps growing.
- All timestamps are converted to **IST**, so pollution and weather line up hour by hour.
- Weather comes from the script you built in Phase 0, now also skipping finished years.

**Concept: idempotent jobs.** Running a job twice gives the same result as running it once. It's essential
for anything that runs automatically every day (Phase 5).

---

## Phase 1, Step 3: First look at the data

**File:** `scripts/plot_pm25_history.py` → `docs/figures/`

- Quick cleaning: drop impossible values, and only trust a day's average if it has **≥ 16 valid hours**
  (rules from `settings.yaml`). Full cleaning comes in Phase 2.
- **City value = median of stations each day.** The median ignores one broken station; the mean wouldn't.
- Chart 1: daily PM2.5 over the years, a 30-day average line, faint AQI category bands, Diwali marked.
- Chart 2: average PM2.5 by month: the "winter problem" in one picture.
- Prints a **coverage report**: how many readings and good days per station. Always check this before
  modelling; a station with huge gaps can mislead the model.

**Concept: exploratory data analysis (EDA).** Look at the data before you model it. These charts go in your README.

---

## Phase 1, Step 4: What the real data taught us (run on 2026-10-10)

**Files:** `src/ingest/openaq.py`, `scripts/plot_pm25_history.py`, `tests/test_openaq_matching.py`,
`docs/run_notes/2026-10-10_phase1-download.md` (all the numbers)

Running the code against the real API and archive found three things the code had assumed wrongly:

1. **Duplicate stations.** OpenAQ lists Okhla twice: a dead entry (17 days of 2018 data) and the live one.
   Our "earliest start wins" rule picked the dead one. **Fix:** `match_station()` now prefers a station
   that is *still reporting* before it compares history length.
2. **The data is not hourly.** Most readings come every 15 minutes. The "≥ 16 valid hours per day" rule was
   counting *readings*, so a day with only 4 hours of data passed. **Fix:** `hourly_mean()` averages to
   clock hours first. Good-day counts dropped 5 to 17%.
3. **Huge gaps.** OpenAQ has no Indian government data from Nov 2022 to Feb 2025, and it splits each
   physical station across several ids, so three of our stations start only in Feb 2025. The first part
   can't be fixed from OpenAQ; the second can (download the sibling ids and stitch). **Chart fix:** the
   line now breaks at gaps instead of drawing a straight line across two missing years.

**Result:** winter is clearly visible. Average November is 221 µg/m³ against 38 in July (5.9x).

**Concept: validate your assumptions against real data.** "Hourly" and "one id per station" were both
written in the docs and both wrong. Tests only check what you thought to test; a coverage report checks reality.

**Interview check:** *"What data quality problems did you find, and how did you find them?"*

**Check question:** why would counting 15-minute readings as "hours" make a station look more reliable than it is?

---

## Phase 1, Step 5: A second source to fill the gap (2026-10-10)

**Files:** `src/ingest/cpcb.py`, `src/ingest/readings.py`, `scripts/download_cpcb_history.py`,
`tests/test_cpcb.py`, `config/stations.yaml` (new `opencity_resource` ids)

**What:** OpenAQ has nothing for Nov 2022 to Feb 2025. OpenCity republishes CPCB's own station files:
one CSV per station with 15-minute PM2.5 for all of 2024 and 2025. We download those 8 files, convert
them to the same table layout as OpenAQ, and join the two into one series per station.

**How we knew we could trust it:** both sources cover 2025, so we compared them reading by reading.
Seven stations are 100% identical and Lodhi Road is 98.9%. They are the same measurements, published twice.

**The trap we caught:** the file labels its times `+0000` (UTC), but the clock time is really IST.
Read as UTC, the two sources looked only loosely related (correlation 0.74). Shifted by 5.5 hours, they
matched exactly. The loader throws away the false label and marks the time as IST.

**Joining:** `load_station_readings()` reads both sources and drops readings for the same moment, keeping
OpenAQ's. Without that, every 2025 reading would be counted twice.

**Result (good days per station):** 2024 went from 0 to 300-366 at all 8 stations. Totals are now
872 to 1,445 good days per station (before: 519 to 1,014).

**Still missing:** Nov 2022 to Dec 2023. OpenCity's 2017-2023 files turned out to be the hourly AQI
*index* (capped at 500), not PM2.5, and an index can't be turned back into a concentration. We accepted
this hole for now. The model sees two full winters (2024-25, 2025-26) plus parts of 2019 to 2022.

**Concept: schema alignment.** Two sources describe the same thing in different layouts. Convert both to
one agreed layout at the door (ingestion), so nothing later needs to know where a reading came from.

**Concept: cross-validating sources.** Where two sources overlap, compare them. Agreement tells you the
new one is safe to use; a strange disagreement (like a clean 5.5-hour shift) points to a specific bug.

**Interview check:** *"Your main data source had a two-year hole. What did you do?"*

**Check question:** if we had kept the `+0000` label and converted to IST, each reading would be stamped
5.5 hours late. Why would that quietly damage the model even though no error appears?

---

## Phase 2, Step 1: Cleaning the data (2026-10-10)

**Files:** `src/process/clean.py`, `scripts/clean_data.py`, `tests/test_clean.py`,
`config/settings.yaml` (new rule `drop_zero_readings`)

**Where it sits:** box 2, CLEANING. Raw readings go in; a trusted hourly table and a trusted daily
average come out, saved to `data/processed/`. The daily average is the **target**, the number the
model will learn to predict, so these rules decide what counts as "the truth".

**The five steps, in order:**
1. **Drop impossible values:** below 0, above 1,000, or exactly 0.
2. **Average to hours:** the readings come every 15 minutes.
3. **Remove a stuck sensor:** the same value for 12+ hours in a row is a frozen sensor, not real air.
4. **Fill short gaps:** a gap of 3 hours or less is filled by **interpolation** (a straight line between
   the readings on either side). Longer gaps stay empty; we don't invent data.
5. **Daily average:** midnight to midnight IST, kept only if the day has **at least 16 valid hours**.

**What the real data showed:** every "stuck" run was the value 0.0. Sensors report zero when they are
offline. The 12-hour rule caught the long runs but 396 shorter zero-hours slipped through, nearly all at
ITO and Lodhi Road. Delhi's cleanest 1% of hours are still about 7 µg/m³, so exactly 0 is never real.
We added the rule `drop_zero_readings`.

**Result:** 9,788 good station-days. Daily PM2.5 runs from 5.7 (Okhla, a July monsoon day) to 688
(Punjabi Bagh, 18 Nov 2024). Numbers per station: `docs/run_notes/2026-10-10_phase2-cleaning.md`.

**Why order matters:** we remove bad values *before* filling gaps. The other way round, a frozen "0"
would be used as a neighbour to draw the straight line from, spreading the error into good hours.

**Concept: interpolation.** Estimating a missing value from its neighbours. Safe for short gaps, because
air changes gradually over an hour or two; unsafe for long ones.

**Concept: a "valid day" threshold.** Pollution peaks at night and dips in the afternoon. A day averaged
from only afternoon readings would look far cleaner than it was, so we refuse to average a thin day.

**Interview check:** *"How did you handle missing and bad sensor data?"*

**Check question:** why do we leave a 2-day gap empty instead of interpolating across it, when we happily
fill a 2-hour gap?

---

## Phase 1, Step 6: Crop-fire data from NASA (2026-10-10)

**Files:** `src/ingest/firms.py`, `src/process/fires.py`, `scripts/download_fires.py`, `tests/test_fires.py`

**What:** NASA's FIRMS service lists every fire its satellites detect. We download every "hotspot" inside
a box around Punjab and Haryana since 2019, then count them per day → `data/processed/fires_daily.parquet`.

**Three things the real data taught us:**

1. **A rate limit.** The key allows 5,000 "transactions" per 10 minutes, and one request over a big box
   costs about ten. Six years in, NASA started refusing requests. **Fix:** on a refusal the downloader
   asks how much quota is left; if it is used up it waits a minute and tries again, otherwise it stops
   with the real error.
2. **A satellite outage looks like "no fires".** The Suomi-NPP satellite reported nothing from 28 Apr to
   2 Jun 2026 and on 4-6 Nov 2024, in the middle of both burning seasons. A second satellite (NOAA-20)
   saw thousands of fires on those days. **Fix:** download both and use the **higher** count each day.
   Suomi-NPP was silent on 32 busy fire days; NOAA-20 covered all of them.
3. **UTC dates put night fires on the wrong day.** The satellite's night pass is about 20:00 UTC, which
   is 01:30 the *next* morning in India. We convert each hotspot's time to IST before counting.

We also skip "low confidence" hotspots, which are often sun glint or a hot roof.

**Concept: rate limiting and back-off.** Free APIs cap how fast you may ask. A good client notices,
waits and retries by itself, so a long download finishes unattended.

**Concept: missing is not zero.** A sensor that is off and a true reading of zero look the same in the
data. This is the third time it has come up (PM2.5 zeros, the OpenAQ hole, now satellites). Whenever a
value is 0, ask whether something was measured and found nothing, or nothing was measured.

**Security note:** the FIRMS key is part of the request URL, so the code never prints a URL or lets one
appear in an error message.

**Interview check:** *"How did you make your data downloads robust?"*

---

## Phase 2, Step 2: Exploring the data (2026-10-10)

**Files:** `notebooks/01_explore_pm25.ipynb`, `02_weather_vs_pollution.ipynb`, `03_fires_analysis.ipynb`,
`src/utils/plotting.py` (shared chart style) → charts in `docs/figures/`

**What:** before modelling we look for patterns. Each pattern becomes a feature in Phase 3.

| Finding | Number | Feature it becomes |
|---|---|---|
| Stations differ | Anand Vihar averages 64% more than Lodhi Road (128 vs 78) | station as a feature |
| Winter nights are worst | 252 at 11 PM vs 148 at 4 PM | recent hourly values |
| Diwali spike lasts 2 days | about 125 before, 278 on Diwali and the day after (2.2x) | festival flag with a window |
| Calm days are dirty | 220 under 4 km/h vs 107 over 13 km/h (Oct to Feb) | forecast wind speed |
| Rain cleans the air | 112 on rainy days vs 170 on dry ones (only 48 rainy days) | forecast rainfall |
| Two burning seasons | May and Oct-Nov | fire counts |
| Fires + north-west wind | over 500 fires: 209 with NW wind vs 162 without | fires × NW wind |

**Being honest about the fires result:** more fires go with dirtier air, but the link is moderate
(correlation 0.35) and the wind-direction effect is not consistent across groups. Fires also peak just
as the weather turns cold and still, so part of the pattern is the season, not the smoke.

**Concept: compare like with like.** We compared windy and calm days *inside* October to February. Mixing
in summer would have confused two things, wind and season. The same idea is why stations are compared
only on days when all eight reported.

**Concept: correlation is not causation.** Two things rising together doesn't prove one causes the other;
a third thing (here, November) can drive both.

**Concept: median vs mean.** The Diwali chart's "typical year" is the median of the years, so the odd
year (2020, when rain cleared the air in a day) doesn't drag the line.

**Interview check:** *"What did you learn from the data before you built the model?"*

**Check question:** we compared calm and windy days only within October to February. What wrong conclusion
might we have drawn if we had used the whole year?

---

## Phase 1, Step 2d: CAMS forecasts, the physics model to beat (2026-11-04)

**Files:** `src/ingest/cams.py`, `src/process/cams.py`, `scripts/download_cams.py`, `tests/test_cams.py`,
`cams:` block in `config/settings.yaml` → `data/raw/cams/delhi/`, `data/processed/cams_daily.parquet`

**What:** hourly PM2.5 and PM10 from CAMS (Copernicus's global physics model), from Open-Meteo, for each
of the 8 stations since August 2022, averaged to one value per station per IST day. The script also saves
today's live forecast (D+0 to D+3), tagged with the date it was issued.

**Why:** CAMS has two jobs (guide Sections 6.3 and 9):
1. **Baseline:** a professional forecaster to compare against. "Our model beats a physics model" is a
   much stronger claim than "our model beats guessing".
2. **Feature:** the model gets CAMS's opinion as one more clue (a *hybrid* of physics and ML).

**First look** (full tables in `docs/run_notes/2026-11-04_phase1-cams.md`): in winter CAMS rises and
falls with the real values (correlation 0.7) but is about **80 µg/m³ too low** on average. In monsoon it
is too high. So CAMS has the right shape but the wrong level for Delhi, and ML can learn that correction.

**Concept: physics model vs ML model.** CAMS simulates the atmosphere with equations for wind, chemistry
and emissions over a 45 km grid. It doesn't know a bus terminal is next to Anand Vihar. Our ML model
learns from each station's own history. Each has what the other lacks, so we use both.

**Concept: "as issued" vs "best available" forecasts.** Open-Meteo's history keeps the newest CAMS run
for each hour, so for a past day it is close to a same-day forecast. At 6 AM we only have older runs for
D+1 to D+3, which are less accurate. So the history is an *optimistic* baseline. To be honest, we label
it that way and start saving each day's live forecast now (`--snapshot`), which builds a true D+1..D+3
record over time.

**Concept: grid cells.** CAMS gives one value per 45 km square. Delhi's 8 stations fall in two squares,
so some stations get identical CAMS values. That's why CAMS alone can't tell stations apart.

**Interview check:** *"Why include a physics model like CAMS if you're building an ML model?"*

**Check question:** if we trained with Open-Meteo's CAMS history but at forecast time could only use a
3-day-old CAMS run, would the model trust CAMS too much or too little? Why?

---

## Phase 3: Features and baselines (2026-11-05)

**Files:** `src/features/build.py`, `src/models/baselines.py`, `scripts/score_baselines.py`,
`tests/test_features.py`, `tests/test_baselines.py`, `features:` and `splits:` in `config/settings.yaml`
→ `data/features/features.parquet`, `data/features/baseline_scores.csv`.
Numbers: `docs/run_notes/2026-11-05_phase3-features-baselines.md`.

**What:** a feature table with one row per station × issue date × horizon (D+1, D+2, D+3): 29,349 rows,
with pollution history, fires, weather, calendar, CAMS and the answer (`target`). Then three simple
forecasts scored on it:

| Test year (Oct 2025 → Oct 2026) | MAE D+1 | MAE D+2 | MAE D+3 |
|---|---|---|---|
| Persistence (tomorrow = last 24 h) | 29.8 | 32.7 | 34.4 |
| Climatology (usual for this station and week) | 31.1 | 31.1 | 30.8 |
| CAMS physics model | 57.8 | 58.0 | 58.5 |

**Why:** the model can only learn from a table of clues and answers. And without baselines, "MAE 25"
means nothing; next to "persistence gets 29.8" it means something.

**Concept: the 6 AM rule and leakage.** Each row is a forecast made at 6 AM. History features (PM2.5,
fires) may only use data from before then: "last 24 hours" means 6 AM yesterday to 6 AM today, and
fires use yesterday, not today. Weather, calendar and CAMS describe the target day, which is allowed
because real forecasts for them exist at 6 AM. **The no-leakage test** builds the table, then replaces
every value from 6 AM onwards with 999, builds it again, and checks the history features didn't move.
If one had moved, it would have been secretly reading the future.

**Concept: features from the guide** (Section 8): lags (yesterday, 2 and 3 days ago, 7-day average,
trend), wind as u/v components (so 359° and 1° look alike), months on a circle (sin/cos, so December
sits next to January), `nw_wind` (how hard the wind blows from Punjab's direction) and
`fires_x_nw_wind` (fires × that wind: an *interaction feature*).

**Concept: split by date.** Train up to Sep 2024, validation Oct 2024 → Sep 2025, test Oct 2025 onward.
Climatology for validation learns only from train; for test, from train + validation. Learning "normal"
from the test year itself would be leakage.

**Concept: fair comparison.** Every baseline is scored on exactly the same rows (where all three have a
value). Otherwise one model could look better just by skipping the hard days.

**What we learned:** persistence wins at D+1 but fades; climatology is flat and wins from D+2 on. A good
model should blend "today" with "normal for the season". Raw CAMS is the worst, even with its flattering
history. Winter errors are about 4x monsoon errors for every model.

**Honest caveat:** in training, weather is the *actual* weather of the target day and CAMS is Open-Meteo's
stitched history. Live, both are forecasts and slightly worse, so live accuracy will be a bit lower than test.

**Interview check:** *"How did you make sure your model wasn't cheating by looking at the future?"*

**Check question:** why does persistence get worse from D+1 to D+3, but climatology doesn't?

---

## Phase 4, Step 1: First ML models, linear regression and LightGBM (2026-11-06)

**Files:** `src/models/train.py`, `scripts/train_models.py`, `tests/test_train.py`, `models:` in
`config/settings.yaml`. Numbers: `docs/run_notes/2026-11-06_phase4-first-models.md`.

**What:** two ML models, one of each per horizon, trained on 2019 → Sep 2024 and scored on the validation
year (Oct 2024 → Sep 2025) on the same rows as the baselines:

| Validation | MAE D+1 | MAE D+2 | MAE D+3 |
|---|---|---|---|
| Best baseline | 32.8 | 36.9 | 37.0 |
| Linear regression | 38.7 | 39.3 | 40.7 |
| **LightGBM** | **25.4** | **27.1** | **27.9** |

LightGBM misses by about 25% less than the best baseline, and wins at every station and in winter
(43.0 vs 59.3).

**Why:** this is the core of the project, the step where the model learns from the clues.

**Concept: linear regression.** Prediction = a weighted sum of the features (w1 × wind + w2 × yesterday + ...).
It's simple and explainable, but it can't learn "low wind matters a lot in winter and barely in monsoon".
That's an *interaction*, and here it made linear worse than plain persistence.

**Concept: gradient boosting (LightGBM).** It builds many small decision trees ("if wind < 4 and month
is Dec, then ..."). Each new tree is trained on the mistakes the earlier trees still make. Trees learn
interactions naturally and handle missing values by themselves.

**Concept: log target.** We train on log(1 + PM2.5) and convert back with exp(x) − 1. Without it, a
few 500 µg/m³ days would dominate training.

**Concept: early stopping and overfitting.** Adding trees keeps improving the score on training data,
but past a point the model starts *memorising* it (overfitting). So we watch the validation score and
stop when it hasn't improved for 100 trees. D+1 stopped at 401 trees; D+3 at 146. D+3 is harder to
predict, so there is less real pattern to learn and the model starts memorising sooner.

**Concept: why the test year stays locked.** Every choice we make by looking at a score (trees,
settings, features) tunes the model a little to that data. Validation is for making choices; test is
looked at once at the end, so its number is honest.

**What the model relies on most** (gain importance, D+1): season (`doy_cos`, 41%), temperature range
(12%, a sign of night-time inversions), the last 24 hours (11%), then humidity and wind.

**Interview check:** *"Why did LightGBM beat linear regression so clearly on this problem?"*

**Check question:** early stopping chose the number of trees by watching the validation year. Why
does that make the validation score slightly too optimistic, and what do we do about it?

---

## Phase 4, Step 2: Tuning LightGBM with Optuna (2026-11-06)

**Files:** `src/models/tune.py`, `scripts/tune_lightgbm.py`, `tests/test_tune.py`, `models.tuning` in
`config/settings.yaml` → `config/lightgbm_tuned.yaml`. Numbers: `docs/run_notes/2026-11-06_phase4-tuning.md`.

**What:** Optuna tried 60 combinations of LightGBM settings per horizon and kept the best.

| Scoring months of validation | MAE D+1 | MAE D+2 | MAE D+3 |
|---|---|---|---|
| Best baseline | 35.8 | 38.6 | 38.6 |
| LightGBM, starting settings | 29.6 | 30.4 | 31.2 |
| **LightGBM, tuned** | **27.8** | **29.5** | **29.7** |

**Why:** the starting settings were a guess. Tuning finds settings that suit this data.

**Concept: hyperparameters.** Settings we choose *before* training, as opposed to what the model learns
from data. For example: how big each tree may grow (`num_leaves`), how many rows a leaf needs
(`min_data_in_leaf`), and how big a step each tree takes (`learning_rate`).

**Concept: Optuna.** Instead of trying every combination (far too many), it tries some, sees which
areas of the search space score well, and tries more there. 60 tries per horizon took about a minute each.

**Concept: keep stopping and scoring apart.** If the same days pick the number of trees *and* give the
score, the score flatters the model. So the validation year is split by month: Oct/Dec/Feb/Apr/Jun/Aug
pick the trees, Nov/Jan/Mar/May/Jul/Sep give the score. Alternating months puts every season in both halves.

**What we learned:** tuning gained 3-6%, much less than the 22-25% from moving from baselines to
LightGBM. Good features and the right model matter more than fine-tuning. Also, D+3 prefers simpler
trees: there's less real pattern that far ahead, so a complex model memorises noise.

**Interview check:** *"How did you tune your model without overfitting to your test set?"*

**Check question:** Optuna picked the best of 60 tries using the scoring months. Why is that best score
still a little optimistic, and which number will be the honest one?

---

## Phase 4, Step 3: Walk-forward validation (2026-11-06)

**Files:** `src/models/walk_forward.py`, `scripts/walk_forward.py`, `tests/test_walk_forward.py`;
`fit_lightgbm_fixed` in `src/models/train.py`, `tuned_params_and_trees` in `src/models/tune.py`.
Numbers: `docs/run_notes/2026-11-06_phase4-walk-forward.md`.

**What:** for each month of the validation year, retrain LightGBM on everything known before that month,
forecast the month, then move on one month. LightGBM beat the best baseline in 10, 11 and 10 of 12 months
(D+1, D+2, D+3). Whole-year MAE: 23.6 / 25.0 / 27.3 vs 32.5 / 35.0 / 36.3.

**Why:** one average can hide bad months. This also copies real use: the live model gets retrained as
new data arrives.

**Concept: walk-forward (expanding window).** Fold 1 trains on data up to Sep 2024 and tests October;
fold 2 adds October and tests November; and so on. The training window grows each month.

**Concept: the gap.** A D+3 forecast for 1 December is made on 28 November, when the answers for 28-30
November aren't known yet. So each fold's training stops before the first issue date of the month
being tested. A test checks this.

**What we learned:** the model wins almost every month. It only loses in monsoon, by about 1 µg/m³,
when the air is steady. November (smoke, Diwali) is the hardest month by far.

**Bug found:** climatology only learned from D+1 rows, so it returned nothing when given D+2 rows.
Now fixed, and a test runs every horizon.

**Interview check:** *"How do you know your model's accuracy is stable over time, not just good on average?"*

---

## Phase 4, Step 4: Uncertainty ranges (2026-11-08)

**Files:** `src/models/quantile.py`, `scripts/quantile_models.py`, `tests/test_quantile.py`;
`interval_predictions` and `calibrate_monthly` in `src/models/walk_forward.py`;
`config/lightgbm_quantile.yaml`; `models.quantiles` in `config/settings.yaml`.
Numbers: `docs/run_notes/2026-11-08_phase4-quantiles.md`.

**What:** every forecast now comes with a range, "likely between X and Y". Two extra LightGBM models per
horizon learn the 10th and 90th percentile, so the real value should be inside 80% of the time. In
walk-forward over the validation year it was: 79.4% / 79.9% / 80.3% (D+1 / D+2 / D+3).

**Why:** a single number hides how sure the model is. "180" on a calm monsoon-like day and "180" in
November smoke are very different promises. The alert and the dashboard can use the high end.

**Concept: quantile regression.** A normal model aims at the middle. A quantile model with alpha 0.9 is
punished 9 times more for being too low than too high, so it settles where only 1 day in 10 is above it.

**Concept: calibration (conformal).** Check how far real values fell outside past ranges and widen (or
narrow) both ends by the amount that makes 80% fit. Done on the last 90 days with known answers, so it
adapts to the season.

**What we learned:** a model fit once on old years gave ranges that were too narrow (about 70%), because
recent years are cleaner. Refitting every month and calibrating on recent misses fixed it. Fast-changing
months (March, July) still miss more often.

**Interview check:** *"How do you know your 80% range really covers 80%?"*

---

## Phase 4, Step 5: Final fit and the one-time test score (2026-11-08)

**Files:** `src/models/final.py`, `scripts/final_test.py`, `tests/test_final.py`; README results table.
Numbers: `docs/run_notes/2026-11-08_phase4-final-test.md`.

**What:** with every choice made, LightGBM (and linear, and the range models) were trained once on
train + validation and scored once on the locked test year (Oct 2025 to 6 Oct 2026).
Test MAE: **20.1 / 20.9 / 21.2 µg/m³** (D+1 / D+2 / D+3) vs 29.8 / 31.1 / 30.8 for the best simple
forecast. AQI category right 64% vs 52%. Refit monthly, it won all 13 test months and its 80% range
held the real value 79-80% of the time. The models are saved in `models/` for the daily pipeline.

**Why:** every earlier number helped choose something (features, settings, trees, calibration), so each
was a little optimistic. The test year was never looked at, so this is the honest number for the resume.

**What we learned:** the gain held up on unseen data (about a third less error than the best baseline),
and the test year was a bit easier than the validation year, for the baselines too. That's why we
compare against baselines on the same rows instead of quoting MAE alone.

**Interview check:** *"How do you know your reported accuracy isn't overfit to your own choices?"*

---

## Phase 4, Step 6: SHAP explanations and the worst days (2026-11-08)

**Files:** `src/models/explain.py`, `scripts/explain_test.py`, `tests/test_explain.py`;
`docs/figures/shap_importance.png`. Numbers: `docs/run_notes/2026-11-08_phase4-shap-worst-days.md`.

**What:** every forecast can now say why, in plain words: "up +44%: PM2.5 in the last 24 hours (376 µg/m³)".
We also looked at the 20 biggest misses of the test year.

**Why:** a number alone isn't trusted. The dashboard and Telegram alert will show these reasons, and the
worst-day study shows where the model is weak, which is a strong thing to talk about in an interview.

**Concept: SHAP.** Start from the model's average forecast (75 µg/m³) and give each feature a fair share of
the difference between that and this day's forecast. Our model works in log PM2.5, so the shares are
percentages that multiply together.

**What we learned:** time of year is the biggest driver (it carries the whole seasonal story), then recent
PM2.5 and temperature. The worst misses are almost all under-forecasts on a few city-wide smog days and the
day after Diwali: the model is cautious about extremes and has seen too few Diwalis to learn them.

**Interview check:** *"Where does your model fail, and why?"*

---

## Phase 5: The daily pipeline (2026-11-08)

**Files:** `src/pipeline/daily.py`, `live_data.py`, `forecast.py`, `store.py`, `retrain.py`;
`fetch_recent_readings` in `src/ingest/openaq.py`; `.github/workflows/daily.yml`; `requirements-daily.txt`;
`tests/test_pipeline.py`. Numbers: `docs/run_notes/2026-11-08_phase5-daily-pipeline.md`.

**What:** one command makes the morning forecast: fetch the last 10 days of PM2.5, the weather and CAMS
forecasts and recent fires; clean them; build features; forecast D+1..D+3 with a range and reasons; save
everything to `forecasts/forecasts.db`; and store yesterday's real values so old forecasts get scored.
A GitHub Actions file runs it every day at 06:15 IST once the project is on GitHub.

**Why:** a forecast nobody runs is just a notebook. Running daily and checking itself against reality
turns the project into a working system with a public track record.

**Concept: same code for training and live.** The live rows are built with the exact cleaning and feature
functions used for training. If live used different code, the model would see different clues than it
learned from ("training-serving skew").

**Concept: verification.** Each forecast is stored before the day happens. Later the real value is added
and the error computed. This can't be faked after the fact, so it's the most honest accuracy number.

**What we learned:** small details decide correctness: the live feed's timestamps had to match the
archive's (end of each 15-minute period), and readings after 6 AM must be cut off even if the job runs late.

**Interview check:** *"How do you make sure your live predictions are built the same way as in training?"*

---

## Phase 6: Dashboard and Telegram alerts (2026-11-08)

**Files:** `app/streamlit_app.py`, `app/views.py`, `src/dashboard/queries.py`, `app/data/backtest_test_year.csv`,
`scripts/export_backtest.py`, `src/alerts/telegram.py`, `src/alerts/bot.py`, `telegram_step` in
`src/pipeline/daily.py`, `tests/test_dashboard.py`, `tests/test_alerts.py`.
Numbers: `docs/run_notes/2026-11-08_phase6-dashboard-telegram.md`.

**What:** a 4-page web dashboard (Forecast with map, cards and reasons; Accuracy, live and test year;
Insights; About) and a Telegram bot that lets people pick a station and warns them when tomorrow will be
Poor or worse.

**Why:** this is how people (and interviewers) actually see the project. The accuracy page shows the
model's own track record next to the simple forecast, so the claim "it works" can be checked by anyone.

**Concept: Streamlit.** A Python script becomes a web page: each `st.` call draws one element, and the whole
script re-runs when someone clicks. `st.cache_data` keeps loaded data so re-runs are fast.

**Concept: alert fatigue.** If the bot messages every day, people mute it. So it only speaks when tomorrow
is Poor or worse, or much worse than today, and at most once per forecast day.

**Concept: personal data.** Telegram chat ids identify people, so they never go into the public repo.

**Interview check:** *"How would a user know whether to trust your forecast?"*

---

## Phase 7: GitHub, weekly retrain and polish (2026-12-16)

**Files:** `src/pipeline/history.py`, `src/pipeline/weekly.py`, `.github/workflows/weekly.yml`,
`models/retrain_log.csv`, `tests/test_weekly.py`, `app/requirements.txt`, `README.md`,
`docs/figures/dashboard_demo.gif`, `docs/linkedin_post.md`; `daily.yml` gained a manual issue-date box.
Numbers: `docs/run_notes/2026-12-16_phase7-weekly-retrain-polish.md`.

**What:** the project went onto GitHub (public) and runs there by itself: a daily job that forecasts and
scores, and a weekly job that tops up the history with last week's data, trains a challenger and replaces
the live model only if the challenger is at least as good. The README now explains the whole project in
two minutes, with a demo GIF and a diagram.

**Why:** the model was trained on data up to 6 Oct 2026. Air changes with the seasons, so a model that never
learns from new days slowly goes stale. But retraining blindly is risky too: one week of broken sensor data
could make the live model worse. The champion vs challenger check gets the benefit without the risk.

**Concept: champion vs challenger.** The model in use is the champion. A new candidate, the challenger,
is trained the same way but without the newest days, and both forecast those days. Neither has seen them,
so it's a fair race. The challenger replaces the champion only if it's no more than 2% worse (smaller
differences are noise). In the first race the challenger won: 48.6 vs 52.1 µg/m³ average miss.

**Concept: where data lives.** Code goes in git; data doesn't (it's large and changes). The history tables
are stored as a GitHub *release* file: outside git history, downloadable by the weekly job, and replaced
every week.

**Concept: data drift.** The patterns a model learned can shift (new sensors, fewer crop fires each year,
a new festival date). Regular retraining on fresh data is the simple defence; the retrain log shows when it helped.

**Interview check:** *"How do you retrain a model in production without risking making it worse?"*

## Phase 8: Mumbai, one model for two cities (2026-12-19)

**Files:** `config/stations.yaml` (8 Mumbai stations, `crop_fire_smoke`), `src/config.py` (`CITY_OF`,
`FIRE_CITIES`), `src/features/build.py`, `src/pipeline/{history,live_data,weekly,retrain,forecast}.py`,
`src/process/clean.py` (error codes), `src/models/explain.py`, `src/ingest/openaq.py` (retry),
`app/views.py`, `scripts/two_city_test.py`, `tests/test_multicity.py`.
Numbers: `docs/run_notes/2026-12-19_phase8-mumbai.md`.

**What:** AirCast now forecasts 8 Mumbai stations too. One LightGBM model learns from both cities; the station
name tells it where it is. Weather and CAMS are fetched per city, and the crop-fire clues are left empty for
Mumbai because Punjab's smoke doesn't get there. The 80% range gets its own calibration per city, and the
dashboard has a Delhi / Mumbai switch.

**Why:** a forecaster that works in only one city might just have memorised that city. Adding a very different
city (coastal, sea breeze, three times cleaner air) tests whether the recipe carries over.

**Concept: zero-shot vs transfer.** "Zero-shot" means using a model on a place it never saw. Delhi's model in
Mumbai missed by 19-24 µg/m³, worse than "same as yesterday", because it expects Delhi-sized numbers. Training
on both cities fixed that: the shared model beat persistence in Mumbai at every horizon (10.5 / 11.3 / 11.7 vs
11.3 / 12.9 / 14.0) and cost Delhi only 0.2-0.5 µg/m³.

**Concept: sensor error codes.** Instruments report faults as special numbers. Mumbai's sensors send exactly
985 (their ceiling) and 0, flipping between them within an hour. Those are not pollution readings. Cleaning
now drops every reading in an hour that contains an error code, because the "normal-looking" values next to them
can't be trusted either.

**Concept: calibrating per group.** One range margin for both cities was set mostly by Delhi's big swings, so
Mumbai's ranges were too narrow (75% instead of 80%). A margin per city brings both to about 80%. When groups
behave differently, check your uncertainty per group, not only overall.

**Interview check:** *"Your Delhi model works. How would you know whether it works in a new city, and what
would you change?"*

## Retries for the weather and CAMS downloads (2026-12-20)

**Files:** `src/ingest/open_meteo.py` (new), `src/ingest/{weather,cams}.py`, `config/settings.yaml`
(`open_meteo`), `tests/test_open_meteo.py`.

**What:** weather and CAMS requests now go through one helper that tries up to 3 times, waiting 10 s and then
20 s in between.

**Why:** on the first live two-city run (19 Dec) Mumbai's CAMS request timed out once, and all 8 Mumbai stations
were forecast without that clue. The run still finished and the dashboard showed a warning, as designed, but a
second try would probably have got the data.

**Concept: retry only what can pass by itself.** A timeout, a dropped connection, "too many requests" (429) or a
server fault (5xx) may be gone in ten seconds. A "bad request" (400) is our own mistake: it fails every time, so
we raise it at once. The waits grow so we don't hammer a server that is already struggling, and the number of
tries is limited so the daily job can't hang.

**Interview check:** *"An API your daily job depends on fails now and then. What do you do?"*
