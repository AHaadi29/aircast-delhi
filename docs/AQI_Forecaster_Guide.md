# 🌫️ AirCast Delhi: Hyperlocal AQI Forecaster

> **One line:** a system that collects Delhi's air pollution, weather and crop-fire data every day, trains a machine learning model on years of history, and forecasts air quality for the next 3 days for different parts of the city, explaining *why* the air will be bad and alerting people on Telegram.

This guide is your project bible. Read it once fully, then use it as a map while we build. By the end you should be able to explain every box in every diagram as if you designed it yourself, because you will have.

---

## Table of contents

1. [The problem we're solving](#1-the-problem-were-solving)
2. [What the finished project looks like](#2-what-the-finished-project-looks-like)
3. [Air pollution basics you must know](#3-air-pollution-basics-you-must-know)
4. [Machine learning basics for this project](#4-machine-learning-basics-for-this-project)
5. [Architecture: the big picture](#5-architecture-the-big-picture)
6. [Data sources: where everything comes from](#6-data-sources-where-everything-comes-from)
7. [The data flow, step by step](#7-the-data-flow-step-by-step)
8. [Feature engineering: turning data into clues](#8-feature-engineering-turning-data-into-clues)
9. [Models: from simple to smart](#9-models-from-simple-to-smart)
10. [Evaluation: proving it works](#10-evaluation-proving-it-works)
11. [Explainability: answering "why?"](#11-explainability-answering-why)
12. [Automation: making it run by itself](#12-automation-making-it-run-by-itself)
13. [Dashboard and Telegram alerts](#13-dashboard-and-telegram-alerts)
14. [Tech stack and why each tool](#14-tech-stack-and-why-each-tool)
15. [Folder structure](#15-folder-structure)
16. [Build plan: phase by phase](#16-build-plan-phase-by-phase)
17. [Common traps (and how we avoid them)](#17-common-traps-and-how-we-avoid-them)
18. [Resume, README and interview prep](#18-resume-readme-and-interview-prep)
19. [Glossary](#19-glossary)
20. [How we'll build this together](#20-how-well-build-this-together)

---

## 1. The problem we're solving

Every winter (roughly October to January), Delhi's air becomes some of the worst in the world. People check apps that tell them **what the AQI is right now**. That's useful, but it's like a weather app that only tells you it's raining *right now*.

People need to know **what tomorrow will be like**:

- Should I go for a morning run tomorrow or skip it?
- Should my kids' school plan outdoor activities on Thursday?
- Should my asthmatic parent keep their inhaler close this weekend?

Government agencies and some apps do publish forecasts, but they're usually city-wide, they don't tell you how accurate they've been, and they don't explain the reasons.

**Our project:**

1. **Forecasts** PM2.5 and AQI for tomorrow, the day after and day 3 (daily averages, the same basis as the official AQI)
2. **Hyperlocal:** separate forecasts for different monitoring stations (Anand Vihar ≠ Lodhi Road)
3. **Explains** each forecast ("low wind + many crop fires upwind")
4. **Is honest:** a public page compares past forecasts with what actually happened
5. **Runs itself:** collects data, retrains and forecasts every day without you touching it
6. **Alerts** subscribers on Telegram when bad air is coming

**Timing:** Diwali is on **8 November 2026**, and crop burning in Punjab and Haryana peaks in late October and November. If we get the system live in the next few weeks, your model will be forecasting during the most dramatic weeks of the year. That gives you a real story to tell in interviews.

---

## 2. What the finished project looks like

### What a user sees

**Dashboard (website):**

```
┌──────────────────────────────────────────────────────────────┐
│  AirCast Delhi                         Updated: 7 Oct, 06:00 │
├──────────────────────────────────────────────────────────────┤
│  [ Map of Delhi with coloured dots for each station ]        │
│                                                              │
│  Station: Anand Vihar ▼                                      │
│                                                              │
│   Today         Tomorrow        Day after                    │
│   AQI 268       AQI 312         AQI 290                      │
│   Poor 🟠       Very Poor 🔴     Poor 🟠                       │
│                                                              │
│  Why tomorrow looks bad:                                     │
│   ▲ Wind speed very low (4 km/h)          +38 AQI            │
│   ▲ 420 fire hotspots in Punjab/Haryana   +25 AQI            │
│   ▲ Yesterday's PM2.5 already high        +60 AQI            │
│   ▼ Light rain expected                   −12 AQI            │
│                                                              │
│  [ Chart: last 7 days forecast vs actual ]                   │
│  Model accuracy (last 30 days): 81% correct AQI category     │
└──────────────────────────────────────────────────────────────┘
```

**Telegram alert (every morning, only if it matters):**

```
🔴 AirCast Delhi: Tomorrow (Thu) AQI ~312, Very Poor
📍 Anand Vihar
Main reasons: very low wind, heavy crop burning upwind.
Tip: avoid outdoor exercise before 10 AM.
```

### What runs behind the scenes, every day at 6 AM

1. Download the latest pollution, weather and fire data
2. Clean it and store it
3. Build features
4. Make forecasts for each station
5. Save the forecasts (so we can check them later)
6. Compare yesterday's forecasts with what actually happened
7. Update the dashboard and send Telegram alerts
8. Once a week: retrain the model with the newest data

---

## 3. Air pollution basics you must know

You don't need to be an environmental scientist, but an interviewer *will* ask about the domain. Know these points.

### PM2.5: our main target

- **PM2.5** = particles smaller than 2.5 micrometres (about 30× thinner than a human hair). Measured in **µg/m³** (micrograms per cubic metre of air).
- They go deep into the lungs and bloodstream, making them the most harmful common pollutant.
- In Delhi winters, **PM2.5 is usually the pollutant that decides the AQI**, so we forecast PM2.5 and convert it to AQI.

### AQI: the number people understand

AQI (Air Quality Index) turns pollutant concentrations into a 0–500 scale with categories. India uses CPCB's **National AQI**. For PM2.5 (24-hour average):

| AQI category | AQI range | PM2.5 (µg/m³) | Colour |
|---|---|---|---|
| Good | 0–50 | 0–30 | 🟢 |
| Satisfactory | 51–100 | 31–60 | 🟡 |
| Moderate | 101–200 | 61–90 | 🟠 (light) |
| Poor | 201–300 | 91–120 | 🟠 |
| Very Poor | 301–400 | 121–250 | 🔴 |
| Severe | 401–500 | 250+ | 🟤 |

Within each band, AQI is calculated with a straight-line formula between the band's edges (we'll write a small function for this).

> **Why predict PM2.5 and not AQI directly?** PM2.5 is the raw physical measurement; AQI is a man-made, stepwise conversion. Models learn smoother patterns from raw values, and we can always convert afterwards. This is a good design decision to mention in interviews.

### Why Delhi's air gets so bad in winter

| Cause | How it affects the air | How our model "sees" it |
|---|---|---|
| **Low wind** | Pollution isn't blown away | Wind speed feature |
| **Temperature inversion / low boundary layer** | A lid of warm air traps pollution near the ground | Boundary layer height, temperature |
| **Crop burning (stubble)** | Smoke drifts in from Punjab and Haryana with north-westerly winds | NASA fire counts + wind direction |
| **Diwali firecrackers** | Huge spike for 1–3 days | Festival flag feature |
| **Vehicles, construction, industry** | Steady base pollution, worse on weekdays and rush hours | Day of week, hour of day |
| **Rain** | Washes particles out of the air | Precipitation feature |
| **Humidity, fog** | Particles grow and linger | Humidity feature |

The key idea: **pollution is mostly constant; weather decides whether it stays or leaves.** That's why weather features matter so much.

---

## 4. Machine learning basics for this project

Since you're new to ML, here's everything this project needs, explained simply.

### What "training a model" means

Imagine showing a student 50,000 old examples:

> "On this day: PM2.5 was 180, wind was 3 km/h, there were 300 fires, it was a Tuesday in November → **the next day, average PM2.5 was 240.**"

After seeing enough examples, the student learns patterns like "low wind + many fires → pollution goes up." Then you give them today's situation and they **predict** tomorrow.

- The inputs (PM2.5 now, wind, fires, day…) are called **features**, written `X`.
- The answer we want to predict (tomorrow's average PM2.5) is the **target** or **label**, written `y`.
- One example (one row) = one day at one station. About 7 years × 365 days × 10 stations ≈ **25,000 rows**, a nice size for learning.

### Regression vs. classification

- **Regression** = predicting a number (PM2.5 = 240). ← **This is what we do.**
- **Classification** = predicting a category (Very Poor). We get categories for free by converting our predicted number to AQI.

### Train / validation / test

We split our history into three parts:

```
2019 ─────────── 2024 ──── mid-2025 ──── 2026
   TRAINING          VALIDATION      TEST
 (model learns)    (we tune it)    (final exam, touch once)
```

- **Training set:** the model learns from this.
- **Validation set:** we use it to compare ideas and tune settings.
- **Test set:** the final exam. We look at it only at the end, so our score is honest.

⚠️ **For time data, we split by date, never randomly.** If we shuffle randomly, the model sees Nov 15 in training and gets tested on Nov 14. It "knows the future," which gives fake-good scores. This mistake is called **data leakage**. Avoiding it is one of the most important things in this project.

### Baseline

A **baseline** is the simplest possible prediction, e.g. "tomorrow's PM2.5 = today's PM2.5." Any real model must beat this, or it's useless. Always report "our model vs. baseline." Raw accuracy numbers mean nothing without that comparison.

### The model we'll mainly use: gradient boosting (LightGBM)

- A **decision tree** asks yes/no questions: "Is wind < 5 km/h? Is PM2.5 now > 150? → predict 230."
- **Gradient boosting** builds hundreds of small trees, where **each new tree fixes the mistakes of the previous ones**.
- **LightGBM** is a fast, popular library for this. It works extremely well on table-like data (rows and columns), which is exactly what we have. It's what most Kaggle winners use for tabular problems.

### Error metrics (how we score)

| Metric | Meaning | Example |
|---|---|---|
| **MAE** (Mean Absolute Error) | Average size of our mistake | "On average we're off by 28 µg/m³" |
| **RMSE** | Like MAE but punishes big mistakes more | Useful for catching missed spikes |
| **Category accuracy** | % of times we got the AQI category right | "81% correct category" |
| **Skill score** | How much better than the baseline | "25% lower MAE than persistence" |

---

## 5. Architecture: the big picture

### 5.1 Overview in one picture

```
                    ┌──────────────────────── DATA SOURCES ────────────────────────┐
                    │                                                              │
                    │  OpenAQ          Open-Meteo        Open-Meteo     NASA FIRMS │
                    │  (PM2.5 from     (weather:         (CAMS          (crop fire │
                    │   CPCB/DPCC       wind, temp,       pollution      hotspots) │
                    │   stations)       humidity, rain)   forecast)                │
                    └──────┬───────────────┬──────────────────┬─────────────┬──────┘
                           │               │                  │             │
                           ▼               ▼                  ▼             ▼
                    ┌──────────────────────────────────────────────────────────────┐
                    │  1. INGESTION   (src/ingest/*.py)                            │
                    │     download → save raw files, untouched                     │
                    └──────────────────────────────┬───────────────────────────────┘
                                                   ▼
                    ┌──────────────────────────────────────────────────────────────┐
                    │  2. CLEANING    (src/process/clean.py)                       │
                    │     fix time zones, remove bad sensor values, align hourly   │
                    └──────────────────────────────┬───────────────────────────────┘
                                                   ▼
                    ┌──────────────────────────────────────────────────────────────┐
                    │  3. FEATURES    (src/features/build.py)                      │
                    │     lags, rolling averages, wind u/v, fire counts, festivals │
                    └───────────────┬──────────────────────────────┬───────────────┘
                                    ▼                              ▼
                    ┌───────────────────────────┐   ┌──────────────────────────────┐
                    │ 4a. TRAINING (weekly)     │   │ 4b. FORECASTING (daily)      │
                    │  baselines vs LightGBM    │──▶│  load saved model → predict  │
                    │  evaluate → save model    │   │  D+1/D+2/D+3 per station     │
                    └───────────────────────────┘   └──────────────┬───────────────┘
                                                                   ▼
                    ┌──────────────────────────────────────────────────────────────┐
                    │  5. STORAGE   forecasts.db (SQLite) + Parquet files          │
                    │     every forecast is saved, so we can verify it later       │
                    └───────┬──────────────────────┬───────────────────┬───────────┘
                            ▼                      ▼                   ▼
                    ┌───────────────┐   ┌────────────────────┐  ┌──────────────────┐
                    │ 6. VERIFY     │   │ 7. DASHBOARD       │  │ 8. ALERTS        │
                    │ forecast vs   │   │ Streamlit: map,    │  │ Telegram bot     │
                    │ actual, daily │   │ charts, "why",     │  │ morning message  │
                    │ accuracy log  │   │ accuracy page      │  │ if AQI is bad    │
                    └───────────────┘   └────────────────────┘  └──────────────────┘

             ⏰ Everything above is triggered automatically by GitHub Actions (cron).
```

### 5.2 The same thing as a flow diagram

```mermaid
flowchart TD
    subgraph Sources["📡 Data sources"]
        A1[OpenAQ<br/>PM2.5 station data]
        A2[Open-Meteo<br/>weather history + forecast]
        A3[Open-Meteo<br/>CAMS pollution forecast]
        A4[NASA FIRMS<br/>fire hotspots]
    end

    subgraph Pipeline["⚙️ Daily pipeline (GitHub Actions, 6 AM IST)"]
        B[Ingest raw data] --> C[Clean + align to hourly]
        C --> D[Build features]
        D --> E{Monday?}
        E -- yes --> F[Retrain model<br/>+ evaluate vs baselines]
        F --> G[Save model file]
        E -- no --> H
        G --> H[Forecast D+1, D+2, D+3<br/>per station]
        H --> I[Explain with SHAP]
        I --> J[(Save forecasts<br/>SQLite)]
        J --> K[Verify yesterday's<br/>forecasts vs actual]
    end

    subgraph Outputs["📣 Outputs"]
        L[Streamlit dashboard]
        M[Telegram alerts]
        N[Public accuracy page]
    end

    A1 & A2 & A3 & A4 --> B
    J --> L
    J --> M
    K --> N
```

### 5.3 Two separate "modes"

This is an important design idea. The system has **two jobs that run at different times**:

| | Training mode | Forecasting (inference) mode |
|---|---|---|
| **When** | Once a week (and when we experiment) | Every day |
| **Input** | Years of history | Latest data only |
| **Output** | Saved model files (`model_d1.txt`, `model_d2.txt`, `model_d3.txt`) | Forecast numbers |
| **Speed** | Minutes | Seconds |
| **Analogy** | A student studying for months | The student answering one exam question |

Keeping these separate is how real ML systems work, and it's an interview talking point ("I separated training and inference pipelines").

### 5.4 Where the "hyperlocal" part comes from

Delhi has around 40 government monitoring stations (run by CPCB and DPCC). We start with **8–10 stations** in different areas (e.g. Anand Vihar, ITO, Lodhi Road, Punjabi Bagh, R.K. Puram, Dwarka, Rohini, Okhla), and the model forecasts each one separately. The station is also a feature, so one model learns both shared patterns (wind matters everywhere) and local ones (Anand Vihar is always worse because of the bus terminal and highway traffic).

---

## 6. Data sources: where everything comes from

All of these are **free**. Two need a free sign-up key.

### 6.1 OpenAQ: our "ground truth" pollution data

- **What:** an open platform that collects air quality readings from government stations worldwide, including India's CPCB/DPCC stations.
- **Why we use it:** this is the **real measured PM2.5** we want to predict.
- **Two ways to get data:**
  - **Live (recent hours):** the OpenAQ **API v3**. Needs a free API key (sign up at explore.openaq.org), sent in a header called `X-API-Key`.
  - **Bulk history (years):** OpenAQ publishes its full archive on **AWS S3** in a public bucket `openaq-data-archive`. No AWS account needed. Files are organised like `records/csv.gz/locationid=<ID>/year=<YYYY>/month=<MM>/`.
- **What we get:** location ID, timestamp, parameter (pm25, pm10, …), value.

> 🔁 **Backup source:** CPCB's real-time AQI is also published on **data.gov.in** (free key). It only gives current values, not history, so it's useful as a backup for live data.

### 6.2 Open-Meteo: weather (history and forecasts)

- **What:** a free weather API. **No key needed** for non-commercial use.
- **Historical weather:** `archive-api.open-meteo.com/v1/archive`, hourly data going back decades (ERA5 reanalysis). Note: the newest few days arrive with a delay of a few days.
- **Weather forecast:** `api.open-meteo.com/v1/forecast`, for the next days. **We need this for the future**: to forecast tomorrow's pollution, we use tomorrow's *forecasted* wind and temperature.
- **Variables we use:** `temperature_2m`, `relative_humidity_2m`, `wind_speed_10m`, `wind_direction_10m`, `precipitation`, plus boundary layer height if available.

### 6.3 Open-Meteo Air Quality (CAMS): a forecast to compete with

- **What:** Open-Meteo also serves pollution forecasts from **CAMS** (the European Copernicus atmosphere model), including `pm2_5`, `pm10` and `us_aqi`. Endpoint: `air-quality-api.open-meteo.com/v1/air-quality`. No key.
- **Why it's interesting:** CAMS is a **physics-based** global model, but coarse (about 45 km grid over India). So we can:
  1. **Use it as a baseline to beat:** "Our ML model beats a global physics model at station level." That's a very strong resume claim if it's true.
  2. **Use it as a feature:** give the model CAMS's opinion as one more clue. Combining physics and ML like this is called a **hybrid** approach.
- **Note:** CAMS output must be credited (attribution) on your dashboard.

### 6.4 NASA FIRMS: crop fire hotspots

- **What:** NASA satellites (VIIRS, MODIS) detect fires worldwide every day.
- **Access:** free **MAP_KEY** from the FIRMS website. Area API format:
  `/api/area/csv/[MAP_KEY]/[SOURCE]/[west,south,east,north]/[DAY_RANGE]/[DATE]`
  where `SOURCE` is e.g. `VIIRS_SNPP_NRT` (recent) or `VIIRS_SNPP_SP` (historical), and the day range is 1–5 days per request.
- **What we do:** count fire hotspots inside a box covering **Punjab and Haryana** (roughly longitude 73.8–77.6, latitude 27.6–32.6) each day.
- **Why:** stubble smoke is a major cause of Delhi's October–November spikes, especially when wind blows from the north-west.

### 6.5 Calendar data (we make this ourselves)

A small CSV with dates of Diwali, Holi, Dussehra and New Year's Eve for each year, plus the 2020 COVID lockdown period (pollution was unusually low then, which could confuse the model).

### Summary table

| Source | Gives us | Key needed? | Used for |
|---|---|---|---|
| OpenAQ (S3 archive) | Years of hourly PM2.5 | No | Training data |
| OpenAQ API v3 | Latest PM2.5 | Free key | Daily forecasting + verification |
| Open-Meteo archive | Past weather | No | Training data |
| Open-Meteo forecast | Future weather | No | Daily forecasting |
| Open-Meteo CAMS | Physics pollution forecast | No | Baseline + feature |
| NASA FIRMS | Fire hotspots | Free MAP_KEY | Feature |
| Our calendar CSV | Festivals, lockdowns | — | Feature |

---

## 7. The data flow, step by step

Let's follow **one forecast** from start to finish. Say it's **7 October, 6:00 AM**, and we want the **average PM2.5 for Anand Vihar on 8 October** (tomorrow, "D+1").

```mermaid
sequenceDiagram
    participant GH as ⏰ GitHub Actions
    participant ING as Ingest
    participant FE as Features
    participant M as Model (D+1)
    participant DB as SQLite
    participant TG as Telegram

    GH->>ING: 06:00 IST, start daily job
    ING->>ING: PM2.5 for last 7 days (OpenAQ)
    ING->>ING: Weather forecast for next 3 days (Open-Meteo)
    ING->>ING: Fire hotspots for last 3 days (FIRMS)
    ING->>FE: cleaned hourly table
    FE->>FE: lags, rolling means, wind u/v, fire counts, calendar
    FE->>M: one feature row per station
    M->>DB: PM2.5 = 136 µg/m³ → AQI 312 (Very Poor)
    M->>DB: + top reasons (SHAP)
    DB->>TG: AQI > 300? → send alert
    Note over DB: On 9 Oct we fetch the real 8 Oct average<br/>and store the error, so accuracy is public
```

### In words

1. **Trigger:** GitHub Actions starts our script at 6 AM.
2. **Ingest:** download the latest PM2.5 readings, the weather forecast for the next 3 days and fire counts for recent days. Save the raw files untouched (in case we need to reprocess).
3. **Clean:** convert all times to IST, drop impossible values (negative PM2.5, or 999 placeholder errors), fill tiny gaps, and line everything up hour by hour.
4. **Features:** build one row for Anand Vihar, issued 7 Oct 06:00, with all the clues (Section 8).
5. **Predict:** the D+1 model outputs an 8 Oct average of PM2.5 = 136 µg/m³. Convert → AQI 312 → "Very Poor." The D+2 and D+3 models do the same for 9 and 10 Oct.
6. **Explain:** SHAP says the biggest pushes were "PM2.5 now is high" and "forecast wind is very low."
7. **Save:** store the forecast with its timestamp, model version and reasons.
8. **Alert:** AQI above 300 → send the Telegram message.
9. **Verify (later):** once 8 Oct is over, the 9 Oct morning run fetches the *actual* 8 Oct average, compares it with our forecast and logs the error. Over time this becomes our public accuracy page.

---

## 8. Feature engineering: turning data into clues

**Features are the clues we give the model.** Good features matter more than a fancy model. This is where most of your thinking goes.

### 8.1 The "forecast moment" rule (the most important rule)

Every row in our table represents **a forecast issued at 6 AM on day D, for one station**. A feature is allowed **only if we would actually know it at 6 AM on day D**.

```
              we are HERE (6 AM, day D)
                       │
 ◀──── past: OK to use │ future: NOT allowed ────▶
                       │   (except weather FORECASTS,
                       │    which exist at 6 AM)
```

- ✅ PM2.5 from yesterday: known
- ✅ Tomorrow's *forecasted* wind: known (weather apps publish it)
- ❌ Tomorrow's *actual* PM2.5: that's the answer!
- ❌ A 7-day average that includes tomorrow: sneaky leakage

### 8.2 The target

**Target = the average PM2.5 over a whole calendar day** (midnight to midnight) at that station, for:

- **D+1** (tomorrow), **D+2** (day after) and **D+3**

Why a daily average? Because India's official AQI for PM2.5 is based on the **24-hour average**. So our forecast converts directly to the AQI people see in the news. We train **one model per horizon** (`model_d1`, `model_d2`, `model_d3`). This is called the **direct multi-horizon** strategy, and it's simple and robust.

### 8.3 Feature list

**A. Pollution history ("lag" features)**

| Feature | Meaning | Why it helps |
|---|---|---|
| `pm25_last24h` | Average PM2.5 over the 24 hours before 6 AM today | Pollution tomorrow strongly depends on pollution now |
| `pm25_yesterday` | Average of yesterday (calendar day) | Same idea |
| `pm25_lag2`, `pm25_lag3` | Average 2 and 3 days ago | Captures whether it's building up |
| `pm25_roll7` | Average of the last 7 days | The "background level" this week |
| `pm25_trend` | `pm25_yesterday − pm25_lag2` | Getting worse or better? |
| `pm25_max_last24h` | Highest hourly value in the last 24h | Detects spikes |
| `pm10_last24h` | PM10 average | Dust vs smoke differences |

**B. Weather for the target day (from the forecast)**

| Feature | Why it helps |
|---|---|
| `wind_speed_mean`, `wind_speed_min` | Low wind = pollution stays |
| `wind_u`, `wind_v` | Wind direction converted to components (see 8.4) |
| `temp_mean`, `temp_range` | A big day–night difference often means an inversion at night |
| `humidity_mean` | Fog and moisture trap particles |
| `rain_total` | Rain washes the air clean |
| `blh_min` (if available) | Low boundary layer = a lid on pollution |

**C. Fires (stubble burning)**

| Feature | Why it helps |
|---|---|
| `fires_last1d`, `fires_last3d` | Hotspot counts in the Punjab/Haryana box |
| `fires_x_nw_wind` (fires × how strongly the wind blows from the north-west) | Smoke only reaches Delhi if the wind carries it |

That last one is an **interaction feature**: two clues combined into one that's more meaningful than either alone. It's a great example to explain in interviews.

**D. Calendar**

| Feature | Why it helps |
|---|---|
| `day_of_week`, `is_weekend` | Traffic and industry patterns |
| `month_sin`, `month_cos`, `doy_sin`, `doy_cos` | Season, encoded as a circle (see 8.4) |
| `is_diwali_window` | Diwali day ±2 days |
| `is_festival` | Other festivals |
| `is_lockdown` | 2020 lockdown, so the model doesn't learn wrong patterns from it |

**E. Station and physics model**

| Feature | Why it helps |
|---|---|
| `station_id` (categorical) | Each area has its own "personality" |
| `cams_pm25_forecast` | What the CAMS physics model expects for that day |

### 8.4 Two clever tricks explained

**Trick 1: circular features (sin/cos).** Month 12 (December) and month 1 (January) are next to each other, but as numbers 12 and 1 look far apart. So we place months on a circle:

```
month_sin = sin(2π × month / 12)
month_cos = cos(2π × month / 12)
```

Now December and January are close together, just like on a clock.

**Trick 2: wind direction → u and v.** Wind direction is an angle: 359° and 1° are both almost "from the north," but the numbers look very different. So we convert speed + direction into two components:

```
u = −speed × sin(direction)     (east–west push)
v = −speed × cos(direction)     (north–south push)
```

This also combines speed and direction in one meaningful pair.

### 8.5 Missing data handling

Real sensors break. Our rules:

- Hourly gaps of **≤ 3 hours** → fill by **interpolation** (draw a straight line between neighbours).
- A day with **fewer than 16 valid hours** → its daily average isn't trusted, so it's marked missing.
- Rows where the **target** is missing → dropped from training (we can't learn without the answer).
- Missing **features** → LightGBM handles missing values on its own, which is one reason we picked it.
- **Outliers:** values below 0 or above ~1,000 µg/m³, or a reading stuck at the exact same value for 12+ hours (a frozen sensor), are removed.

---

## 9. Models: from simple to smart

We build models in order, from dumbest to smartest. Each one must beat the previous one, or it doesn't earn its place.

| # | Model | How it predicts | Why we include it |
|---|---|---|---|
| 0 | **Persistence** | Tomorrow = today (last 24h average) | The baseline every forecaster must beat |
| 1 | **Climatology** | Average PM2.5 for this station and week of the year | "Normal for this time of year" |
| 2 | **CAMS** | The physics model's forecast | A real-world professional competitor |
| 3 | **Linear regression** | Weighted sum of features | Simple, explainable ML |
| 4 | **LightGBM** ⭐ | Gradient-boosted trees | Our main model |
| 5 | *(Optional)* **LSTM** | Neural network for sequences | Shows you tried deep learning; it often won't beat #4, and reporting that honestly is a plus |

### Training details for LightGBM

- **Loss:** we train on `log(1 + PM2.5)` instead of raw PM2.5. Pollution values are skewed: most days are 50–150, a few are 400+. The log makes the model treat errors more evenly. We convert back with `exp(x) − 1` after predicting.
- **Hyperparameters** (the model's settings, e.g. number of trees, tree depth, learning rate): start with sensible defaults, then tune with **Optuna** (a library that tries many combinations automatically) on the validation set.
- **Early stopping:** keep adding trees until the validation score stops improving. This prevents **overfitting** (memorising the training data instead of learning general patterns).

### Prediction intervals (bonus)

Instead of just "AQI 312," say **"AQI 312 (likely between 270 and 350)."** We do this by training two extra LightGBM models with **quantile loss** (predicting the 10th and 90th percentile). This shows the uncertainty honestly, and very few student projects do it.

---

## 10. Evaluation: proving it works

### 10.1 Time-based split

```
2019 ─────────────────────── Sep 2024 │ Oct 2024 ─── Sep 2025 │ Oct 2025 ─── now
              TRAIN                   │       VALIDATION       │       TEST
                                      │  (tuning, choosing     │ (final report,
                                      │   features)            │  includes Diwali
                                      │                        │  2025 + crop season)
```

The test period includes a full winter, so we're tested on the hardest conditions.

### 10.2 Walk-forward validation (more robust)

Instead of one split, we repeat: train on everything up to month M, test on month M+1, then move forward one month. This simulates how the model is really used, and shows whether accuracy is stable over time.

```
Fold 1: [train ████████]  [test ▒]
Fold 2: [train █████████] [test ▒]
Fold 3: [train ██████████][test ▒]
...
```

### 10.3 The results table we'll produce

This goes in your README (numbers below are placeholders until we run it):

| Model | MAE D+1 (µg/m³) | MAE D+2 | MAE D+3 | AQI category accuracy D+1 |
|---|---|---|---|---|
| Persistence | ? | ? | ? | ? |
| Climatology | ? | ? | ? | ? |
| CAMS | ? | ? | ? | ? |
| Linear regression | ? | ? | ? | ? |
| **LightGBM** | **?** | **?** | **?** | **?** |

Plus:

- **Per-season results:** winter vs summer vs monsoon. Winter is hardest.
- **Per-station results:** where are we best and worst, and why?
- **"Severe day" hit rate:** of all days that were really Severe, how many did we warn about? This matters most for health.

### 10.4 Error analysis

After evaluating, we look at the **worst 20 predictions** and ask why. For example: "We missed a sudden spike on Diwali 2025 because firecracker intensity varies year to year." Writing this up in the README shows maturity, and interviewers love it.

### 10.5 The "perfect weather forecast" caveat

In training we use *actual* historical weather for the target day, because archived weather *forecasts* are harder to get. In real use, we use *forecasted* weather, which is a bit less accurate. So **live accuracy will be slightly worse than test accuracy**. We measure this honestly with our daily verification log. Mentioning this caveat yourself in an interview shows you understand your system deeply.

---

## 11. Explainability: answering "why?"

We use **SHAP** (SHapley Additive exPlanations). For any single prediction, SHAP tells us how much each feature pushed the prediction up or down from the average.

```
Average prediction (all days):           70 µg/m³
  + pm25_last24h is high (125)           +38
  + wind_speed_mean is low (4 km/h)      +20
  + fires_x_nw_wind is high              +15
  + is_weekend = 0                        +2
  − rain_total = 2 mm                     −9
                                        ─────
Final prediction:                        136 µg/m³ → AQI 312
```

We turn the top 3 positive and top 1 negative contributions into plain English using a small mapping table (`wind_speed_mean` → "very low wind"). This powers the "Why tomorrow looks bad" box on the dashboard and the Telegram alert.

We also produce **global** SHAP plots (which features matter most overall) for the README.

---

## 12. Automation: making it run by itself

### 12.1 GitHub Actions

**GitHub Actions** lets GitHub run our code on a schedule for free (within generous limits for public repos). We write a YAML file that says "every day at 00:30 UTC (6:00 AM IST), run `python -m src.pipeline.daily`."

```yaml
# .github/workflows/daily.yml (simplified)
on:
  schedule:
    - cron: "30 0 * * *"      # 00:30 UTC = 06:00 IST
  workflow_dispatch:          # also lets us run it manually
jobs:
  forecast:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.11" }
      - run: pip install -r requirements.txt
      - run: python -m src.pipeline.daily
        env:
          OPENAQ_API_KEY: ${{ secrets.OPENAQ_API_KEY }}
          FIRMS_MAP_KEY: ${{ secrets.FIRMS_MAP_KEY }}
          TELEGRAM_BOT_TOKEN: ${{ secrets.TELEGRAM_BOT_TOKEN }}
      # then commit the updated forecasts back to the repo
```

- **Secrets:** API keys are never written in code. They're stored in GitHub's encrypted "Secrets" settings.
- **Note:** scheduled runs can start a few minutes late. That's fine for us.

### 12.2 Weekly retraining

A second workflow runs on Mondays: rebuild the training set with the newest data, retrain, evaluate on the most recent month, and **only replace the live model if the new one is at least as good**. This "champion vs challenger" check is a real MLOps practice.

### 12.3 Monitoring

If a data source fails (an API is down), the job doesn't crash silently. It logs the problem, uses the latest available data, and marks the forecast as "lower confidence." If the whole job fails, GitHub emails you.

---

## 13. Dashboard and Telegram alerts

### 13.1 Streamlit dashboard

**Streamlit** turns Python scripts into web apps with no HTML or JavaScript. Pages:

1. **Forecast:** map of stations (coloured by tomorrow's AQI), 3-day forecast cards, "why" box, uncertainty range
2. **Accuracy:** forecast vs actual chart for the last 30–90 days, rolling MAE, category accuracy
3. **Insights:** global SHAP plot, fires vs PM2.5 chart, "what makes Delhi's air bad" findings
4. **About:** data sources (with required credits), method, limitations

Hosted free on **Streamlit Community Cloud**, connected to the GitHub repo. When the daily job commits new forecasts, the dashboard shows them.

### 13.2 Telegram bot

- Create a bot with Telegram's **@BotFather** (free, takes 2 minutes) to get a bot token.
- Users send `/start` and pick their station → we store their chat ID and station.
- The daily job sends a message **only when tomorrow is Poor or worse**, or the category jumps sharply. No spam, otherwise people unsubscribe.
- Commands: `/today`, `/tomorrow`, `/station`, `/stop`.

---

## 14. Tech stack and why each tool

| Layer | Tool | Why this one |
|---|---|---|
| Language | **Python 3.11** | The standard for data and ML |
| Data handling | **pandas** | Tables, time series, resampling |
| HTTP requests | **requests** (+ `boto3` for the S3 archive) | Calling APIs |
| Storage (data) | **Parquet** files | Compressed, fast, keeps data types |
| Storage (forecasts) | **SQLite** | A database in a single file, no server needed |
| ML | **scikit-learn**, **LightGBM** | Baselines, metrics, main model |
| Tuning | **Optuna** | Automatic hyperparameter search |
| Explainability | **SHAP** | Per-forecast explanations |
| Charts | **Plotly** | Interactive charts |
| Map | **Folium** / `streamlit-folium` | Station map |
| Dashboard | **Streamlit** | Fast to build, free hosting |
| Alerts | **python-telegram-bot** | Telegram messages |
| Automation | **GitHub Actions** | Free scheduled runs |
| Experiment tracking | **MLflow** *(optional)* | Records every training run |
| Testing | **pytest** | Tests for cleaning and feature code |
| Notebooks | **Jupyter** | Exploration and charts |

**Cost: ₹0.** Everything runs on free tiers.

---

## 15. Folder structure

```
aircast-delhi/
├── README.md                     # The shop window: demo GIF, results, architecture
├── requirements.txt
├── .env.example                  # Template for API keys (real .env is never committed)
├── config/
│   ├── stations.yaml             # Station IDs, names, coordinates
│   └── settings.yaml             # Fire bounding box, horizons, thresholds
├── data/                         # (mostly git-ignored)
│   ├── raw/                      # Downloads exactly as received
│   ├── processed/                # Cleaned hourly tables (Parquet)
│   ├── features/                 # Final training tables
│   └── calendar/festivals.csv    # Diwali, Holi, lockdown dates
├── models/                       # Saved models: model_d1.txt, model_d2.txt, ...
├── forecasts/
│   └── forecasts.db              # Every forecast + actuals + errors
├── notebooks/
│   ├── 01_explore_pm25.ipynb     # First look at the data
│   ├── 02_weather_vs_pollution.ipynb
│   ├── 03_fires_analysis.ipynb
│   └── 04_model_results.ipynb
├── src/
│   ├── ingest/
│   │   ├── openaq.py             # S3 history + live API
│   │   ├── weather.py            # Open-Meteo archive + forecast
│   │   ├── cams.py               # Open-Meteo air quality
│   │   └── firms.py              # NASA fire hotspots
│   ├── process/
│   │   └── clean.py              # Time zones, outliers, gaps
│   ├── features/
│   │   └── build.py              # All features from Section 8
│   ├── models/
│   │   ├── baselines.py          # Persistence, climatology, CAMS
│   │   ├── train.py              # LightGBM training + tuning
│   │   ├── evaluate.py           # Metrics, walk-forward, reports
│   │   └── explain.py            # SHAP → plain English
│   ├── utils/
│   │   └── aqi.py                # PM2.5 → AQI conversion
│   ├── pipeline/
│   │   ├── daily.py              # Ingest → features → forecast → save → alert
│   │   └── weekly_retrain.py     # Champion vs challenger
│   └── alerts/
│       └── telegram_bot.py
├── app/
│   └── streamlit_app.py          # Dashboard
├── tests/
│   ├── test_aqi.py
│   ├── test_clean.py
│   └── test_features_no_leakage.py   # Checks no feature uses future data
└── .github/workflows/
    ├── daily.yml
    └── weekly_retrain.yml
```

**Why this structure?** Each folder has one job. Notebooks are for exploring; `src/` holds clean, reusable code. Interviewers notice when a project is organised like real software and not one giant notebook.

---

## 16. Build plan: phase by phase

Each phase ends with something that **works**. You'll learn each concept at the moment you need it.

### Phase 0: Setup (Day 1)

- Install Python 3.11, VS Code and Git; create the GitHub repo and folder structure
- Sign up for the OpenAQ API key and NASA FIRMS MAP_KEY
- **You learn:** virtual environments, Git basics, `.env` secrets
- ✅ **Done when:** `python -c "import pandas, lightgbm"` works and the repo is on GitHub

### Phase 1: Get the data (Days 2–5)

- Pick 8–10 Delhi stations and find their OpenAQ location IDs
- Download hourly PM2.5 history (2019 → now) from the OpenAQ S3 archive
- Download matching hourly weather from Open-Meteo, fire counts from FIRMS and CAMS forecasts
- Build `festivals.csv`
- **You learn:** APIs, JSON, HTTP requests, S3, Parquet
- ✅ **Done when:** `data/raw/` has years of data for every source

### Phase 2: Clean and explore (Days 6–9)

- Write `clean.py`: time zones, outliers, gaps, daily averages
- Notebooks: plot PM2.5 over years, see the winter peaks, Diwali spikes, wind vs PM2.5, fires vs PM2.5
- **You learn:** pandas, resampling, plotting, data quality
- ✅ **Done when:** you have 5–6 charts that tell the story of Delhi's air (these go in your README)

### Phase 3: Features + baselines (Days 10–13)

- Write `build.py` (Section 8) and the no-leakage test
- Write `aqi.py` + tests
- Implement persistence, climatology and CAMS baselines and score them
- **You learn:** feature engineering, leakage, evaluation metrics
- ✅ **Done when:** the results table has baseline numbers filled in

### Phase 4: Train the real model (Days 14–19)

- Linear regression, then LightGBM, then Optuna tuning
- Walk-forward validation, per-station and per-season results
- Quantile models for uncertainty ranges
- SHAP explanations and error analysis of the worst days
- **You learn:** gradient boosting, overfitting, tuning, explainability
- ✅ **Done when:** LightGBM clearly beats all baselines and you can explain *why*

### Phase 5: Make it live (Days 20–24)

- `daily.py` pipeline + `forecasts.db`
- GitHub Actions daily job with secrets
- Verification step (yesterday's forecast vs actual)
- **You learn:** automation, cron, MLOps basics
- ✅ **Done when:** forecasts appear every morning without you doing anything

### Phase 6: Dashboard + alerts (Days 25–30)

- Streamlit dashboard (4 pages), deployed publicly
- Telegram bot; invite friends and family
- **You learn:** web apps, deployment, bots
- ✅ **Done when:** you can send someone a link and a bot handle

### Phase 7: Polish (Days 31–35)

- Weekly retraining with champion vs challenger
- README with demo GIF, architecture diagram, results table, findings and limitations
- A short LinkedIn post with your most interesting finding
- ✅ **Done when:** a stranger can understand and try your project in 2 minutes

> **Target:** live before Diwali (8 Nov 2026). Phases 0–5 are the priority; the dashboard can be simple at first and improved later.

---

## 17. Common traps (and how we avoid them)

| Trap | What goes wrong | Our protection |
|---|---|---|
| **Random train/test split** | Model "sees the future," scores look amazing, fail in real life | Time-based splits only |
| **Leaky features** | e.g. a rolling average that includes tomorrow | Forecast-moment rule + an automated test |
| **Time zones** | APIs return UTC, India is UTC+5:30; days get misaligned | Convert everything to IST at cleaning |
| **Bad sensor values** | Frozen or broken sensors poison training | Outlier and stuck-value filters |
| **COVID 2020** | Unusually clean air teaches wrong patterns | `is_lockdown` flag (or exclude that period) |
| **Perfect-weather optimism** | Live accuracy is lower than test accuracy | Daily verification log, reported honestly |
| **Only reporting accuracy** | "92% accuracy" means nothing alone | Always compare with baselines |
| **Giant messy notebook** | Hard to run daily, hard to read | Clean `src/` modules + tests |
| **Committing API keys** | Keys leak publicly on GitHub | `.env` + GitHub Secrets, `.env` in `.gitignore` |
| **Missing attribution** | Data licences require credit | Credits on the dashboard "About" page |

---

## 18. Resume, README and interview prep

### Resume bullets (fill in real numbers at the end)

- *Built AirCast Delhi, a self-updating PM2.5/AQI forecaster for 10 Delhi stations, combining OpenAQ, Open-Meteo weather, CAMS and NASA FIRMS fire data.*
- *LightGBM model cut next-day forecast error by **X%** vs persistence and **Y%** vs the CAMS physics model; **Z%** correct AQI category on a held-out winter including Diwali.*
- *Automated daily ingestion, forecasting, verification and weekly retraining with GitHub Actions; SHAP-based explanations; Telegram alerts for **N** users.*

### README must-haves

1. One-line description + **live dashboard link** + Telegram bot handle
2. **Demo GIF** (dashboard + an alert)
3. Architecture diagram (from Section 5)
4. Results table vs baselines
5. 3–4 findings with charts ("crop fires explain X% of variance in November")
6. Limitations (honest section)
7. How to run it locally

### Interview questions you should be able to answer

| Question | Key points of your answer |
|---|---|
| Why LightGBM and not deep learning? | Tabular data, small dataset (~25k rows), handles missing values, fast, explainable; I tested an LSTM and it didn't beat it |
| How did you avoid data leakage? | Time-based splits, forecast-moment rule, automated leakage test |
| Why predict PM2.5 instead of AQI? | AQI is a stepwise man-made conversion; PM2.5 is the physical quantity and smoother to model |
| Why log-transform the target? | Skewed distribution; spikes otherwise dominate the loss |
| How do you know it works in real life? | Daily verification log comparing live forecasts with actual values |
| What's the biggest weakness? | Depends on weather forecast quality; sudden events (firecrackers, dust storms) are hard; sensor gaps |
| How does it handle a broken data source? | Fallback to latest data, low-confidence flag, failure alerts |
| How would you scale it to all of India? | More stations from OpenAQ, station metadata features, one global model, move from SQLite to Postgres |
| What did you find surprising? | (Your real finding from Phase 2/4, e.g. how strongly wind direction controls fire impact) |

---

## 19. Glossary

| Term | Simple meaning |
|---|---|
| **AQI** | Air Quality Index, a 0–500 score with categories |
| **PM2.5** | Tiny harmful particles, measured in µg/m³ |
| **CPCB / DPCC** | Central / Delhi Pollution Control boards; they run monitoring stations |
| **CAMS** | Copernicus Atmosphere Monitoring Service, a physics-based global pollution forecast |
| **Boundary layer** | The lowest layer of air; when it's shallow, pollution is trapped |
| **Feature** | An input clue for the model |
| **Target / label** | The answer the model predicts |
| **Lag feature** | A past value used as a clue (yesterday's PM2.5) |
| **Baseline** | The simplest prediction the model must beat |
| **Data leakage** | Accidentally letting the model see information from the future |
| **Overfitting** | Memorising training data instead of learning patterns |
| **Gradient boosting** | Many small decision trees, each fixing the previous ones' mistakes |
| **Hyperparameters** | Model settings we choose (tree depth, learning rate) |
| **MAE** | Average absolute error |
| **Walk-forward validation** | Repeated train-then-test moving forward in time |
| **Quantile regression** | Predicting a range (low and high estimates), not just one number |
| **SHAP** | A method that explains each prediction feature by feature |
| **Inference** | Using a trained model to make predictions |
| **Cron** | A schedule format for running jobs automatically |
| **MLOps** | Practices for running ML systems reliably in production |
| **Parquet** | A fast, compressed file format for tables |

---

## 20. How we'll build this together

You asked to understand this project as if you built it alone. So at every step, I'll explain:

1. **What** we're building right now, and where it sits in the architecture diagram
2. **Why** we're doing it this way (and what the alternatives were)
3. **How** the code works, line by line where it matters
4. **What concept** you just learned, in plain words
5. **A check question** for you, the kind an interviewer might ask

**One request:** type or run the code yourself as we go, and ask whenever something doesn't click. "Why?" is always a good question.

### Next step: Phase 0

We'll set up your machine, create the GitHub repo and folder structure, and get your free API keys. Then in Phase 1 we'll download the first year of Delhi PM2.5 data and plot it. Seeing the winter spikes in your own chart is a great start.

---

### Data source references

- OpenAQ API keys: https://docs.openaq.org/using-the-api/api-key
- OpenAQ AWS archive: https://docs.openaq.org/aws/quick-start
- Open-Meteo historical weather: https://open-meteo.com/en/docs/historical-weather-api
- Open-Meteo air quality (CAMS): https://open-meteo.com/en/docs/air-quality-api
- NASA FIRMS area API: https://firms.modaps.eosdis.nasa.gov/api/area/
- CPCB real-time AQI on data.gov.in: https://data.gov.in/resource/real-time-air-quality-index-various-locations
