"""
Telegram alerts and bot commands (guide Section 13.2).

Where this sits in the architecture: box 8, ALERTS. It reads the forecasts the daily job
just saved and messages subscribers when tomorrow looks bad.

How people use it
  /start            welcome + the list of stations
  /station <name>   pick your station (number or name), e.g. /station 3 or /station rohini
  /today            the latest 3-day forecast for your station
  /tomorrow         tomorrow's forecast with the reasons
  /stop             no more alerts
Alerts go out only when tomorrow is Poor or worse (settings: alert_aqi_threshold), or the
category jumps by 2+ steps from today: no daily spam.

Subscribers' chat ids are personal data, so they live in forecasts/subscribers.db, which
is NOT committed (GitHub Actions keeps it between runs in its cache).

Two ways to run it:
  - the daily job calls `poll_updates` (answers any messages sent since yesterday) and
    `send_alerts`: free, but replies wait until the next morning
  - `python -m src.alerts.bot` keeps polling, so replies are instant (run it on any PC)
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
import requests

from src.config import ACTIVE_CITIES, CITIES, ROOT, SETTINGS, STATIONS, get_key
from src.utils.aqi import AQI_CATEGORIES, aqi_category, pm25_to_aqi

SUBSCRIBERS_DB = ROOT / "forecasts" / "subscribers.db"
API = "https://api.telegram.org"
THRESHOLD = SETTINGS["alert_aqi_threshold"]
CATEGORIES = [name for _, name, _ in AQI_CATEGORIES]
STATION_LIST = [(s["key"], s["name"]) for s in STATIONS]

SCHEMA = """
CREATE TABLE IF NOT EXISTS subscribers (
    chat_id    INTEGER PRIMARY KEY,
    station    TEXT,
    active     INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS sent (issue_date TEXT, chat_id INTEGER, PRIMARY KEY (issue_date, chat_id));
"""


# ---------------------------------------------------------------- Telegram API

def call(method: str, **params) -> dict:
    """One Bot API call. The token is part of the URL, so errors never show the URL."""
    url = f"{API}/bot{get_key('TELEGRAM_BOT_TOKEN')}/{method}"
    try:
        response = requests.post(url, json=params, timeout=params.get("timeout", 0) + 30)
    except requests.RequestException as error:
        raise RuntimeError(f"Telegram {method} failed ({type(error).__name__})") from None
    body = response.json() if response.headers.get("content-type", "").startswith("application/json") else {}
    if not body.get("ok"):
        raise RuntimeError(f"Telegram {method} refused: {body.get('description', response.status_code)}")
    return body["result"]


def send(chat_id: int, text: str) -> None:
    call("sendMessage", chat_id=chat_id, text=text)


# ---------------------------------------------------------------- subscribers

def connect_subscribers(path: Path | str = SUBSCRIBERS_DB) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    return conn


def subscribe(sconn, chat_id: int, station: str | None = None) -> None:
    now = pd.Timestamp.now(tz=SETTINGS["timezone"]).isoformat(timespec="seconds")
    sconn.execute("INSERT INTO subscribers (chat_id, station, active, created_at) VALUES (?, ?, 1, ?) "
                  "ON CONFLICT(chat_id) DO UPDATE SET active = 1, station = COALESCE(?, station)",
                  (chat_id, station, now, station))
    sconn.commit()


def unsubscribe(sconn, chat_id: int) -> None:
    sconn.execute("UPDATE subscribers SET active = 0 WHERE chat_id = ?", (chat_id,))
    sconn.commit()


def station_of(sconn, chat_id: int) -> str | None:
    row = sconn.execute("SELECT station FROM subscribers WHERE chat_id = ? AND active = 1", (chat_id,)).fetchone()
    return row[0] if row else None


def find_station(text: str) -> str | None:
    """'3', 'rohini', 'R.K. Puram', 'rk puram' -> station key."""
    t = text.strip().lower()
    if t.isdigit() and 1 <= int(t) <= len(STATION_LIST):
        return STATION_LIST[int(t) - 1][0]
    squash = lambda s: "".join(ch for ch in s.lower() if ch.isalnum())  # noqa: E731
    for key, name in STATION_LIST:
        if squash(t) and squash(t) in (squash(key), squash(name)):
            return key
    return None


# ---------------------------------------------------------------- messages

def latest_forecasts(fconn, station: str | None = None) -> pd.DataFrame:
    """The newest run's forecasts (optionally one station)."""
    q = ("SELECT * FROM forecasts WHERE issue_date = (SELECT MAX(issue_date) FROM forecasts)"
         + (" AND station = ?" if station else "") + " ORDER BY station, horizon")
    f = pd.read_sql_query(q, fconn, params=(station,) if station else ())
    f["reasons"] = f["reasons"].map(lambda r: json.loads(r or "[]"))
    return f


def _name(key: str) -> str:
    return dict(STATION_LIST).get(key, key)


def format_day(r) -> str:
    day = pd.Timestamp(r["target_date"]).strftime("%a %d %b")
    return (f"{day}: AQI {r['aqi']} ({r['category']}), PM2.5 {r['pm25']:.0f} µg/m³, "
            f"likely {r['low']:.0f}-{r['high']:.0f}")


def format_forecast(f: pd.DataFrame, with_reasons: bool = False) -> str:
    lines = [f"AirCast forecast for {_name(f['station'].iloc[0])}"]
    lines += [format_day(r) for _, r in f.iterrows()]
    if with_reasons:
        lines += ["", "Why:"] + [f"• {x}" for x in f.iloc[0]["reasons"]]
    return "\n".join(lines)


def stations_text() -> str:
    return "\n".join(f"{i}. {name}" for i, (_, name) in enumerate(STATION_LIST, start=1))


def handle(text: str, chat_id: int, sconn, fconn) -> str:
    """Reply to one message. Pure apart from the subscriber table, so it's easy to test."""
    cmd, _, arg = (text or "").strip().partition(" ")
    cmd = cmd.split("@")[0].lower()
    if cmd in ("/start", "/help"):
        if cmd == "/start":
            subscribe(sconn, chat_id)
        return (f"AirCast forecasts tomorrow's air quality for {len(STATION_LIST)} stations in "
                f"{' and '.join(CITIES[c]['name'] for c in ACTIVE_CITIES)} and warns you "
                "when it will be Poor or worse.\n\nPick your station with /station and its number:\n"
                f"{stations_text()}\n\n/today  3-day forecast\n/tomorrow  tomorrow with reasons\n/stop  no more alerts")
    if cmd == "/station":
        key = find_station(arg) if arg else None
        if key is None:
            return f"Which station? Send /station and a number, e.g. /station 1\n{stations_text()}"
        subscribe(sconn, chat_id, key)
        return f"Done: you'll get alerts for {_name(key)} when tomorrow looks Poor or worse."
    if cmd in ("/today", "/tomorrow"):
        key = station_of(sconn, chat_id)
        if key is None:
            return "Pick a station first: /station and its number.\n" + stations_text()
        f = latest_forecasts(fconn, key)
        if f.empty:
            return "No forecast yet. They're made every morning at 6 AM."
        return format_forecast(f.head(1) if cmd == "/tomorrow" else f, with_reasons=cmd == "/tomorrow")
    if cmd == "/stop":
        unsubscribe(sconn, chat_id)
        return "Stopped. Send /start any time to come back."
    return "Sorry, I don't know that one. Try /help."


def poll_updates(sconn, fconn, timeout: int = 0) -> int:
    """Answer every message sent to the bot since the last poll. Returns how many."""
    row = sconn.execute("SELECT value FROM state WHERE key = 'offset'").fetchone()
    offset = int(row[0]) if row else 0
    updates = call("getUpdates", offset=offset, timeout=timeout, allowed_updates=["message"])
    for u in updates:
        msg = u.get("message") or {}
        if "text" in msg:
            send(msg["chat"]["id"], handle(msg["text"], msg["chat"]["id"], sconn, fconn))
        sconn.execute("INSERT OR REPLACE INTO state VALUES ('offset', ?)", (str(u["update_id"] + 1),))
        sconn.commit()
    return len(updates)


# ---------------------------------------------------------------- daily alerts

def should_alert(aqi_tomorrow: int, last24h_pm25: float | None, threshold: int = THRESHOLD) -> bool:
    """Poor or worse tomorrow, or a jump of 2+ categories from the last 24 hours."""
    if aqi_tomorrow >= threshold:
        return True
    if last24h_pm25 is None or pd.isna(last24h_pm25):
        return False
    now = CATEGORIES.index(aqi_category(pm25_to_aqi(last24h_pm25)))
    return CATEGORIES.index(aqi_category(aqi_tomorrow)) - now >= 2


def alerts_to_send(fconn, sconn) -> list[tuple[int, str, str]]:
    """(chat_id, issue_date, message) for each active subscriber whose station needs an alert
    and who hasn't had today's alert yet."""
    f = latest_forecasts(fconn)
    if f.empty:
        return []
    issue = f["issue_date"].iloc[0]
    subs = pd.read_sql_query(
        "SELECT chat_id, station FROM subscribers WHERE active = 1 AND station IS NOT NULL "
        "AND chat_id NOT IN (SELECT chat_id FROM sent WHERE issue_date = ?)", sconn, params=(issue,))
    out = []
    for s in subs.itertuples():
        mine = f[f["station"] == s.station]
        d1 = mine[mine["horizon"] == 1]
        if d1.empty or not should_alert(int(d1["aqi"].iloc[0]), d1["persistence"].iloc[0]):
            continue
        text = "⚠️ Air-quality alert\n" + format_forecast(mine, with_reasons=True)
        text += "\n\nLimit time outdoors, especially for children, older people and anyone with asthma."
        out.append((int(s.chat_id), issue, text))
    return out


def send_alerts(fconn, sconn) -> int:
    sent = 0
    for chat_id, issue, text in alerts_to_send(fconn, sconn):
        try:
            send(chat_id, text)
        except RuntimeError as error:
            if "blocked" in str(error).lower():      # the user blocked the bot
                unsubscribe(sconn, chat_id)
            continue
        sconn.execute("INSERT OR IGNORE INTO sent VALUES (?, ?)", (issue, chat_id))
        sconn.commit()
        sent += 1
    return sent
