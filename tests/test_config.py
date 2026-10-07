"""Sanity checks for config/*.yaml. Run with:  pytest -q"""

from src.config import ACTIVE_CITIES, CITIES, SETTINGS, STATIONS


def test_active_cities_exist_and_have_stations():
    for city in ACTIVE_CITIES:
        assert city in CITIES
        assert CITIES[city]["stations"], f"{city} is active but has no stations"


def test_every_city_has_centre_coordinates_inside_india():
    for key, city in CITIES.items():
        assert 6 <= city["lat"] <= 37, key
        assert 68 <= city["lon"] <= 98, key


def test_station_keys_are_unique_and_tagged_with_city():
    keys = [s["key"] for s in STATIONS]
    assert len(keys) == len(set(keys)), "two stations share the same key"
    assert all(s["city"] in ACTIVE_CITIES for s in STATIONS)


def test_fire_box_is_west_south_east_north():
    west, south, east, north = SETTINGS["fire_bbox"]
    assert west < east and south < north
