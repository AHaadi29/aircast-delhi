# Setup (Windows), Phase 0

Run these in VS Code's terminal (**Terminal → New Terminal**, or Ctrl + `),
from inside the `aircast-delhi` folder.

## 1. Create a virtual environment

A virtual environment ("venv") is a private box of Python packages just for this
project, so it can't clash with your other projects.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
```

We ask for **3.11** on purpose: LightGBM and SHAP don't publish ready-made Windows
packages ("wheels") for Python 3.14 yet, so a 3.14 venv tries to build them from
source and fails.

You should now see `(.venv)` at the start of the terminal line.
If PowerShell blocks the activate script, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Then tell VS Code to use it: **Ctrl+Shift+P → "Python: Select Interpreter" → .venv**.

## 2. Install the packages

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

This takes a few minutes (LightGBM, SHAP and Streamlit are big).

## 3. Get your two free API keys

| Key | Where | Time |
|---|---|---|
| `OPENAQ_API_KEY` | Sign up at https://explore.openaq.org/register, then copy the key from your account page | 2 min |
| `FIRMS_MAP_KEY` | https://firms.modaps.eosdis.nasa.gov/api/map_key/ (enter your email; the key arrives by email) | 2 min |

Then:

```powershell
copy .env.example .env
```

Open `.env` and paste both keys after the `=` signs. **Never share or commit `.env`.**

## 4. Check everything works

```powershell
python scripts/check_setup.py
pytest -q
python -m src.ingest.weather
```

- `check_setup.py` should show `[ OK ]` for Python, the packages, both keys and the APIs.
- `pytest` should say **22 passed**.
- The weather script should print a few hours of Delhi weather from November 2024.

## 5. Put it on GitHub

```powershell
git init -b main
git add .
git commit -m "Phase 0: project structure, config, AQI conversion + tests"
```

Then create an empty repo called `aircast-delhi` on github.com and follow the
"push an existing repository" commands it shows you.
