"""
forecasts.db: every forecast we make, the real values once they're known, and the errors.

Where this sits in the architecture: box 6, STORAGE (guide Section 7, steps 7 and 9).
One small SQLite file (no server needed), committed by the daily job, so the dashboard
and the public accuracy page can read it.

Tables
  runs       one row per daily run: when, which model, what went wrong (notes)
  forecasts  one row per (issue date, station, horizon): forecast, range, AQI, reasons
  actuals    one row per (station, day): the real daily PM2.5, refreshed for recent days
  cams       the live CAMS forecast as issued each day (an honest CAMS archive)
  verification (view) forecasts joined with actuals: error, inside the range, category right
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd

from src.config import ROOT, SETTINGS

DB_PATH = ROOT / SETTINGS["pipeline"]["db"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    issue_date    TEXT PRIMARY KEY,
    created_at    TEXT NOT NULL,
    model_version TEXT NOT NULL,
    status        TEXT NOT NULL,          -- ok | degraded
    notes         TEXT                    -- JSON list of problems (a source that failed, ...)
);
CREATE TABLE IF NOT EXISTS forecasts (
    issue_date    TEXT NOT NULL,
    station       TEXT NOT NULL,
    horizon       INTEGER NOT NULL,
    target_date   TEXT NOT NULL,
    pm25          REAL NOT NULL,
    low           REAL,
    high          REAL,
    lo_log        REAL,                   -- raw range in log units, for later calibration
    hi_log        REAL,
    margin_log    REAL,
    aqi           INTEGER,
    category      TEXT,
    persistence   REAL,                   -- the simple forecast, to compare live
    reasons       TEXT,                   -- JSON list of plain-English lines
    model_version TEXT NOT NULL,
    PRIMARY KEY (issue_date, station, horizon)
);
CREATE TABLE IF NOT EXISTS actuals (
    station     TEXT NOT NULL,
    date        TEXT NOT NULL,
    pm25        REAL,
    valid_hours INTEGER,
    updated_at  TEXT NOT NULL,
    PRIMARY KEY (station, date)
);
CREATE TABLE IF NOT EXISTS cams (
    issue_date TEXT NOT NULL,
    station    TEXT NOT NULL,
    date       TEXT NOT NULL,
    lead_days  INTEGER NOT NULL,
    cams_pm25  REAL,
    PRIMARY KEY (issue_date, station, date)
);
CREATE VIEW IF NOT EXISTS verification AS
SELECT f.issue_date, f.station, f.horizon, f.target_date, f.pm25 AS forecast, a.pm25 AS actual,
       f.pm25 - a.pm25 AS error, ABS(f.pm25 - a.pm25) AS abs_error,
       f.persistence, ABS(f.persistence - a.pm25) AS persistence_abs_error,
       f.low, f.high, (a.pm25 >= f.low AND a.pm25 <= f.high) AS inside_range,
       f.lo_log, f.hi_log, f.category, f.model_version
FROM forecasts f JOIN actuals a ON a.station = f.station AND a.date = f.target_date
WHERE a.pm25 IS NOT NULL;
"""


def connect(path: Path | str = DB_PATH) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    return conn


def _day(v) -> str:
    return pd.Timestamp(v).strftime("%Y-%m-%d")


def save_run(conn, issue_date, model_version: str, notes: list[str], created_at=None) -> None:
    created_at = created_at or pd.Timestamp.now(tz=SETTINGS["timezone"]).isoformat(timespec="seconds")
    conn.execute("INSERT OR REPLACE INTO runs VALUES (?, ?, ?, ?, ?)",
                 (_day(issue_date), created_at, model_version, "degraded" if notes else "ok", json.dumps(notes, ensure_ascii=False)))
    conn.commit()


def save_forecasts(conn, forecasts: pd.DataFrame) -> int:
    """Replace this issue date's forecasts (re-running a day overwrites it, never duplicates)."""
    cols = ["issue_date", "station", "horizon", "target_date", "pm25", "low", "high", "lo_log", "hi_log",
            "margin_log", "aqi", "category", "persistence", "reasons", "model_version"]
    df = forecasts[cols].copy()
    df["issue_date"] = df["issue_date"].map(_day)
    df["target_date"] = df["target_date"].map(_day)
    df["reasons"] = df["reasons"].map(lambda r: json.dumps(r, ensure_ascii=False))
    df = df.astype(object).where(df.notna(), None)
    for d in df["issue_date"].unique():
        conn.execute("DELETE FROM forecasts WHERE issue_date = ?", (d,))
    conn.executemany(f"INSERT INTO forecasts VALUES ({','.join('?' * len(cols))})", df.itertuples(index=False))
    conn.commit()
    return len(df)


def upsert_actuals(conn, daily: pd.DataFrame, updated_at=None) -> int:
    """Store real daily means (station, date, pm25, valid_hours). Recent days are
    refreshed every run, so a day that was incomplete yesterday gets fixed today."""
    updated_at = updated_at or pd.Timestamp.now(tz=SETTINGS["timezone"]).isoformat(timespec="seconds")
    rows = [(r.station, _day(r.date), None if pd.isna(r.pm25) else float(r.pm25), int(r.valid_hours), updated_at)
            for r in daily.itertuples()]
    conn.executemany("INSERT OR REPLACE INTO actuals VALUES (?, ?, ?, ?, ?)", rows)
    conn.commit()
    return len(rows)


def save_cams(conn, issue_date, cams: pd.DataFrame) -> None:
    d = _day(issue_date)
    rows = [(d, r.station, _day(r.date), (pd.Timestamp(r.date) - pd.Timestamp(d)).days,
             None if pd.isna(r.cams_pm25) else float(r.cams_pm25)) for r in cams.itertuples()]
    conn.executemany("INSERT OR REPLACE INTO cams VALUES (?, ?, ?, ?, ?)", rows)
    conn.commit()


def read(conn, query: str, params=()) -> pd.DataFrame:
    return pd.read_sql_query(query, conn, params=params)


def verification(conn) -> pd.DataFrame:
    v = read(conn, "SELECT * FROM verification")
    for c in ("issue_date", "target_date"):
        v[c] = pd.to_datetime(v[c])
    return v
