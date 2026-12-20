"""
One careful request to Open-Meteo, shared by weather.py and cams.py.

Where this sits in the architecture: box 1, INGESTION.
A free server is sometimes slow or busy for a moment. Trying again a little later usually
works, so one slow answer doesn't cost us a whole input for the day.
"""

from __future__ import annotations

import time

import requests

from src.config import SETTINGS


def get_json(url: str, params: dict) -> dict:
    """GET `url`, trying again after a timeout, a dropped connection, "too many requests"
    (429) or a server fault (5xx). Other errors (e.g. 400, a bad request) are our own
    mistake and would fail every time, so they are raised at once."""
    rules = SETTINGS["open_meteo"]
    for attempt in range(1, rules["tries"] + 1):
        last = attempt == rules["tries"]
        try:
            response = requests.get(url, params=params, timeout=rules["timeout_s"])
        except (requests.Timeout, requests.ConnectionError):
            if last:
                raise
        else:
            busy = response.status_code == 429 or response.status_code >= 500
            if last or not busy:
                response.raise_for_status()  # turns HTTP errors into Python errors
                return response.json()
        time.sleep(rules["retry_wait_s"] * attempt)  # wait longer each time
