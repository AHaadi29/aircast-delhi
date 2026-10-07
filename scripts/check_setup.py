"""
Phase 0 health check. Run from the project folder:

    python scripts/check_setup.py

It checks: Python version, installed packages, API keys in .env,
and whether each data source answers.
"""

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

OK, FAIL, WARN = "[ OK ]", "[FAIL]", "[WARN]"


def check_python():
    v = sys.version_info
    status = OK if v >= (3, 10) else FAIL
    print(f"{status} Python {v.major}.{v.minor}.{v.micro} (need 3.10+)")


def check_packages():
    for pkg in ["pandas", "pyarrow", "requests", "yaml", "dotenv",
                "sklearn", "lightgbm", "shap", "streamlit", "pytest"]:
        try:
            importlib.import_module(pkg)
            print(f"{OK} package {pkg}")
        except ImportError:
            print(f"{FAIL} package {pkg} missing -> pip install -r requirements.txt")


def check_keys():
    import os
    from src.config import ROOT  # also loads .env
    if not (ROOT / ".env").exists():
        print(f"{WARN} no .env file yet -> copy .env.example to .env")
    for key in ["OPENAQ_API_KEY", "FIRMS_MAP_KEY"]:
        print(f"{OK if os.getenv(key) else WARN} {key} "
              f"{'set' if os.getenv(key) else 'not set yet'}")


def check_apis():
    import os
    import requests
    tests = {
        "Open-Meteo weather": ("https://api.open-meteo.com/v1/forecast"
                               "?latitude=28.61&longitude=77.21&hourly=temperature_2m"
                               "&forecast_days=1", {}),
        "Open-Meteo air quality (CAMS)": ("https://air-quality-api.open-meteo.com/v1/air-quality"
                                          "?latitude=28.61&longitude=77.21&hourly=pm2_5"
                                          "&forecast_days=1", {}),
    }
    if os.getenv("OPENAQ_API_KEY"):
        tests["OpenAQ API"] = ("https://api.openaq.org/v3/locations?limit=1",
                               {"X-API-Key": os.getenv("OPENAQ_API_KEY")})
    for name, (url, headers) in tests.items():
        try:
            r = requests.get(url, headers=headers, timeout=20)
            print(f"{OK if r.ok else FAIL} {name} (HTTP {r.status_code})")
        except Exception as e:  # network problems, etc.
            print(f"{FAIL} {name}: {e}")


if __name__ == "__main__":
    check_python()
    check_packages()
    check_keys()
    check_apis()
