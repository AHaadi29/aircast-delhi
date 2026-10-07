"""
Convert PM2.5 concentrations into India's National AQI (CPCB).

Why this file exists
--------------------
Our model predicts PM2.5 (a physical measurement in µg/m³). People understand
AQI (a 0-500 score with categories). This module is the bridge between the two.

How CPCB's AQI works for PM2.5 (24-hour average)
------------------------------------------------
The scale is split into bands. Inside each band we draw a straight line
between the band's edges (linear interpolation):

    AQI = AQI_low + (PM - PM_low) * (AQI_high - AQI_low) / (PM_high - PM_low)

Example: PM2.5 = 136 falls in the 120-250 band, which maps to AQI 300-400:
    AQI = 300 + (136 - 120) * (400 - 300) / (250 - 120) = 312.3 -> 312
"""

from __future__ import annotations

import math

# (PM_low, PM_high, AQI_low, AQI_high)
# CPCB lists the top band as "250+". To draw a line we need an upper edge;
# we use 380 µg/m³ -> AQI 500, and cap anything higher at 500.
PM25_BREAKPOINTS: list[tuple[float, float, int, int]] = [
    (0, 30, 0, 50),        # Good
    (30, 60, 50, 100),     # Satisfactory
    (60, 90, 100, 200),    # Moderate
    (90, 120, 200, 300),   # Poor
    (120, 250, 300, 400),  # Very Poor
    (250, 380, 400, 500),  # Severe
]

# (highest AQI in the category, name, colour for the dashboard)
AQI_CATEGORIES: list[tuple[int, str, str]] = [
    (50, "Good", "#55A84F"),
    (100, "Satisfactory", "#A3C853"),
    (200, "Moderate", "#FFF833"),
    (300, "Poor", "#F29C33"),
    (400, "Very Poor", "#E93F33"),
    (500, "Severe", "#AF2D24"),
]


def pm25_to_aqi(pm25: float) -> int | None:
    """Turn a 24-hour average PM2.5 value (µg/m³) into an AQI number (0-500).

    Returns None for missing input, so a missing reading stays missing
    instead of silently becoming 0 ("Good"), which would be dangerous.
    """
    if pm25 is None or (isinstance(pm25, float) and math.isnan(pm25)):
        return None
    if pm25 < 0:
        raise ValueError(f"PM2.5 cannot be negative, got {pm25}")

    for pm_lo, pm_hi, aqi_lo, aqi_hi in PM25_BREAKPOINTS:
        if pm25 <= pm_hi:
            aqi = aqi_lo + (pm25 - pm_lo) * (aqi_hi - aqi_lo) / (pm_hi - pm_lo)
            return round(aqi)
    return 500  # above the last band: cap at the top of the scale


def aqi_category(aqi: int | None) -> str | None:
    """Return the category name (e.g. 'Very Poor') for an AQI number."""
    if aqi is None:
        return None
    for upper, name, _colour in AQI_CATEGORIES:
        if aqi <= upper:
            return name
    return "Severe"


def aqi_colour(aqi: int | None) -> str | None:
    """Return the hex colour used on the dashboard for an AQI number."""
    if aqi is None:
        return None
    for upper, _name, colour in AQI_CATEGORIES:
        if aqi <= upper:
            return colour
    return AQI_CATEGORIES[-1][2]
