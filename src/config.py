"""
One place to load settings, station lists and API keys.

Every other module does `from src.config import SETTINGS, STATIONS, get_key`
instead of reading files itself, so paths and keys are handled consistently.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

# Project root = the folder that contains src/ (works on Windows, Mac, Linux)
ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FEATURES_DIR = DATA_DIR / "features"
CALENDAR_DIR = DATA_DIR / "calendar"
MODELS_DIR = ROOT / "models"
FORECASTS_DIR = ROOT / "forecasts"

# Reads key=value pairs from .env into environment variables
load_dotenv(ROOT / ".env")


def _load_yaml(name: str) -> dict:
    with open(ROOT / "config" / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


SETTINGS: dict = _load_yaml("settings.yaml")

# Every city we know about (active or not), keyed by city key, e.g. "delhi"
CITIES: dict[str, dict] = _load_yaml("stations.yaml")["cities"]

# Only the cities the pipeline should run for right now
ACTIVE_CITIES: list[str] = SETTINGS["active_cities"]

unknown = [c for c in ACTIVE_CITIES if c not in CITIES]
if unknown:
    raise ValueError(f"active_cities lists unknown cities: {unknown}")

# One flat list of stations across all active cities. Each station also
# carries its city key, so later code can group or filter by city.
STATIONS: list[dict] = [
    {**station, "city": city_key}
    for city_key in ACTIVE_CITIES
    for station in CITIES[city_key]["stations"]
]


# Which city each station belongs to, for every known city (active or not), e.g.
# CITY_OF["colaba"] == "mumbai". Station keys are unique across cities.
CITY_OF: dict[str, str] = {
    station["key"]: city_key
    for city_key, city in CITIES.items()
    for station in city.get("stations") or []
}

# Cities that get crop-fire smoke from the Punjab/Haryana box (settings: fire_bbox).
# For the others the fire features are left empty: the smoke never reaches them.
FIRE_CITIES: set[str] = {key for key, city in CITIES.items() if city.get("crop_fire_smoke")}


def get_city(city_key: str) -> dict:
    """Return one city's settings (name, centre lat/lon, stations)."""
    if city_key not in CITIES:
        raise KeyError(f"Unknown city '{city_key}'. Known: {list(CITIES)}")
    return CITIES[city_key]


def get_key(name: str) -> str:
    """Return an API key from the environment, with a helpful error if missing."""
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(
            f"{name} is not set. Copy .env.example to .env and paste your key."
        )
    return value
