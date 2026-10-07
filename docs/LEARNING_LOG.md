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
