"""Tests for src/utils/aqi.py. Run with:  pytest -q"""

import math

import pytest

from src.utils.aqi import aqi_category, pm25_to_aqi


@pytest.mark.parametrize(
    "pm25, expected_aqi",
    [
        (0, 0),       # cleanest possible air
        (30, 50),     # top of "Good"
        (60, 100),    # top of "Satisfactory"
        (90, 200),    # top of "Moderate"
        (120, 300),   # top of "Poor"
        (136, 312),   # the worked example from the guide
        (250, 400),   # top of "Very Poor"
        (380, 500),   # top of the scale
        (900, 500),   # beyond the scale is capped at 500
    ],
)
def test_pm25_to_aqi_known_values(pm25, expected_aqi):
    assert pm25_to_aqi(pm25) == expected_aqi


def test_missing_value_stays_missing():
    assert pm25_to_aqi(None) is None
    assert pm25_to_aqi(math.nan) is None


def test_negative_pm25_is_rejected():
    with pytest.raises(ValueError):
        pm25_to_aqi(-5)


@pytest.mark.parametrize(
    "aqi, name",
    [(40, "Good"), (100, "Satisfactory"), (150, "Moderate"),
     (250, "Poor"), (312, "Very Poor"), (450, "Severe")],
)
def test_categories(aqi, name):
    assert aqi_category(aqi) == name


def test_aqi_never_decreases_as_pm25_rises():
    """More pollution must never give a *better* AQI."""
    values = [pm25_to_aqi(x) for x in range(0, 500)]
    assert values == sorted(values)
