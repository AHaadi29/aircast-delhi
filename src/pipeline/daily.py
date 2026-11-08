"""
The daily job: fetch -> features -> forecast -> explain -> save -> verify.

    python -m src.pipeline.daily                      # today's 6 AM forecast
    python -m src.pipeline.daily --issue-date 2026-11-07 --allow-early
    python -m src.pipeline.daily --dry-run            # print, don't save

Where this sits in the architecture: the whole loop of guide Section 7, run every
morning by GitHub Actions (.github/workflows/daily.yml). It needs only the committed
files (models/, config/, data/calendar/) and the API keys, no history downloads.

Each run also stores the real daily PM2.5 of the last week ("actuals"), so earlier
forecasts get their error filled in: that's the verification step.
"""

from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

from src.config import SETTINGS
from src.models import final
from src.pipeline import forecast, live_data, retrain, store

TZ = SETTINGS["timezone"]


def run(issue_date=None, db_path=store.DB_PATH, dry_run: bool = False, allow_early: bool = False,
        fetch=live_data.fetch_all) -> pd.DataFrame:
    now = pd.Timestamp.now(tz=TZ)
    issue = pd.Timestamp(issue_date or now.date())
    if now < live_data.issue_moment(issue) and not allow_early:
        raise SystemExit(f"It's before {live_data.ISSUE_HOUR}:00 IST on {issue:%Y-%m-%d}: the last-24-hours "
                         "window isn't complete yet. Wait, or pass --allow-early.")

    meta = retrain.load_meta()
    models = {h: final.load_models(h) for h in SETTINGS["horizons"]}
    data = fetch(issue)
    notes = list(data["notes"])
    if issue.date() < now.date():
        notes.append("backfill: weather/CAMS forecasts are from the run day, not the issue day")

    conn = None if dry_run else store.connect(db_path)
    if conn is not None:
        store.upsert_actuals(conn, data["daily"].dropna(subset=["pm25"]))
        verified = store.verification(conn)
    else:
        verified = None

    table, model_notes = forecast.make_forecasts(issue, data, models, meta, verified)
    print(f"AirCast daily run, issued {issue:%Y-%m-%d} 06:00 IST, model {meta['model_version']}")
    for n in notes + model_notes:
        print("  note:", n)
    if table.empty:
        print("No forecasts could be made.")
        if conn is not None:
            store.save_run(conn, issue, meta["model_version"], notes + ["no forecasts made"])
        return table

    show = table.pivot_table(index="station", columns="horizon", values="pm25").round(0)
    show.columns = [f"D+{h}" for h in show.columns]
    print(show.to_string())
    if conn is not None:
        store.save_forecasts(conn, table)
        store.save_cams(conn, issue, data["cams"][data["cams"]["date"] > issue])
        store.save_run(conn, issue, meta["model_version"], notes)
        v = store.verification(conn)
        if not v.empty:
            recent = v[v["target_date"] >= issue - pd.Timedelta(days=30)]
            print(f"Verified forecasts so far: {len(v)}; last 30 days MAE {recent['abs_error'].mean():.1f} "
                  f"(simple forecast {recent['persistence_abs_error'].mean():.1f})")
        telegram_step(conn)
        conn.close()
    return table


def telegram_step(fconn, subscribers_db=None) -> None:
    """Answer messages sent to the bot since yesterday, then send today's alerts.
    Skipped quietly if no bot token is set; a Telegram problem never fails the run."""
    if not os.getenv("TELEGRAM_BOT_TOKEN", "").strip():
        print("Telegram: no TELEGRAM_BOT_TOKEN, alerts skipped")
        return
    from src.alerts import telegram
    sconn = telegram.connect_subscribers(subscribers_db or telegram.SUBSCRIBERS_DB)
    try:
        answered = telegram.poll_updates(sconn, fconn)
        sent = telegram.send_alerts(fconn, sconn)
        print(f"Telegram: answered {answered} message(s), sent {sent} alert(s)")
    except RuntimeError as error:
        print(f"Telegram: {error}")
    finally:
        sconn.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--issue-date", help="YYYY-MM-DD (default: today in IST)")
    ap.add_argument("--dry-run", action="store_true", help="print the forecasts, save nothing")
    ap.add_argument("--allow-early", action="store_true", help="run before 6 AM IST (incomplete window)")
    args = ap.parse_args(argv)
    table = run(args.issue_date, dry_run=args.dry_run, allow_early=args.allow_early)
    return 0 if not table.empty else 1


if __name__ == "__main__":
    sys.exit(main())
