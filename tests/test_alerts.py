"""Offline tests for Telegram alerts and commands: Telegram itself is faked."""

import pandas as pd
import pytest

from src.alerts import telegram
from src.pipeline import daily as daily_job
from src.pipeline import store

ISSUE = pd.Timestamp("2026-11-07")


def _forecasts(aqi_by_station: dict, last24h: float = 100.0) -> pd.DataFrame:
    rows = []
    for station, aqi in aqi_by_station.items():
        for h in (1, 2, 3):
            rows.append({"issue_date": ISSUE, "station": station, "horizon": h,
                         "target_date": ISSUE + pd.Timedelta(days=h), "pm25": 150.0, "low": 100.0, "high": 220.0,
                         "lo_log": 4.6, "hi_log": 5.4, "margin_log": 0.1, "aqi": aqi,
                         "category": "Very Poor" if aqi > 300 else "Moderate", "persistence": last24h,
                         "reasons": ["up +40%: time of year"], "model_version": "test"})
    return pd.DataFrame(rows)


@pytest.fixture
def dbs(tmp_path):
    fconn = store.connect(tmp_path / "f.db")
    sconn = telegram.connect_subscribers(tmp_path / "s.db")
    store.save_forecasts(fconn, _forecasts({"rohini": 340, "lodhi_road": 150}))
    return fconn, sconn


@pytest.fixture
def outbox(monkeypatch):
    sent = []
    monkeypatch.setattr(telegram, "send", lambda chat_id, text: sent.append((chat_id, text)))
    return sent


def test_find_station_by_number_or_loose_name():
    assert telegram.find_station("1") == telegram.STATION_LIST[0][0]
    assert telegram.find_station("Rohini") == "rohini"
    assert telegram.find_station("rk puram") == "rk_puram"
    assert telegram.find_station("99") is None and telegram.find_station("mumbai") is None


def test_commands_subscribe_pick_station_and_answer(dbs):
    fconn, sconn = dbs
    assert "Pick your station" in telegram.handle("/start", 7, sconn, fconn)
    assert "Pick a station first" in telegram.handle("/today", 7, sconn, fconn)
    assert "Rohini" in telegram.handle("/station rohini", 7, sconn, fconn)
    today = telegram.handle("/today", 7, sconn, fconn)
    assert today.count("AQI") == 3
    tomorrow = telegram.handle("/tomorrow@AirCastBot", 7, sconn, fconn)
    assert tomorrow.count("AQI") == 1 and "Why:" in tomorrow
    assert "Stopped" in telegram.handle("/stop", 7, sconn, fconn)
    assert telegram.station_of(sconn, 7) is None


def test_alert_rule_poor_or_worse_or_a_two_step_jump():
    assert telegram.should_alert(201, 150)
    assert not telegram.should_alert(150, 70)        # Moderate after Moderate: quiet
    assert telegram.should_alert(150, 25)            # Good -> Moderate is a 2-step jump
    assert not telegram.should_alert(150, None)


def test_alerts_go_only_to_bad_stations_and_only_once(dbs, outbox):
    fconn, sconn = dbs
    telegram.subscribe(sconn, 1, "rohini")
    telegram.subscribe(sconn, 2, "lodhi_road")
    telegram.subscribe(sconn, 3)                     # no station picked yet
    assert telegram.send_alerts(fconn, sconn) == 1
    assert outbox[0][0] == 1 and "alert" in outbox[0][1]
    assert telegram.send_alerts(fconn, sconn) == 0   # same morning again: nothing new


def test_poll_answers_messages_and_moves_the_offset(dbs, outbox, monkeypatch):
    fconn, sconn = dbs
    updates = [{"update_id": 10, "message": {"chat": {"id": 5}, "text": "/start"}},
               {"update_id": 11, "message": {"chat": {"id": 5}, "text": "/station 1"}}]
    calls = []

    def fake_call(method, **params):
        calls.append(params.get("offset"))
        return updates if params.get("offset") == 0 else []
    monkeypatch.setattr(telegram, "call", fake_call)
    assert telegram.poll_updates(sconn, fconn) == 2
    assert len(outbox) == 2
    assert telegram.poll_updates(sconn, fconn) == 0
    assert calls == [0, 12]


def test_daily_telegram_step_skips_without_a_token(dbs, monkeypatch, capsys):
    fconn, _ = dbs
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    daily_job.telegram_step(fconn)
    assert "skipped" in capsys.readouterr().out


def test_daily_telegram_step_never_fails_the_run(dbs, monkeypatch, tmp_path, capsys):
    fconn, _ = dbs
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "fake")
    monkeypatch.setattr(telegram, "call", lambda method, **p: (_ for _ in ()).throw(RuntimeError("down")))
    daily_job.telegram_step(fconn, subscribers_db=tmp_path / "s2.db")
    assert "down" in capsys.readouterr().out
