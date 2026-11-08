"""
Run the Telegram bot so it answers commands straight away.

    .venv\\Scripts\\python -m src.alerts.bot

Without this, the daily job still answers messages, but only once a morning. This
loop uses Telegram's "long polling": each request waits up to 50 seconds for new
messages, so it costs almost nothing. Stop it with Ctrl+C. It also sends the morning
alerts as soon as a new forecast appears in forecasts.db (each only once).

Use it on the same machine that runs the daily job (it reads that forecasts.db and keeps
its own subscribers.db). With the GitHub Actions setup, the daily job does both steps
itself, so this script isn't needed: replies then come once a morning.
"""

from __future__ import annotations

import time

from src.alerts import telegram
from src.pipeline import store


def main() -> None:
    sconn = telegram.connect_subscribers()
    print("AirCast bot running. Ctrl+C to stop.", flush=True)
    while True:
        fconn = store.connect()          # re-open: the daily job may have written new forecasts
        try:
            n = telegram.poll_updates(sconn, fconn, timeout=50)
            sent = telegram.send_alerts(fconn, sconn)
            if n or sent:
                print(f"answered {n} message(s), sent {sent} alert(s)", flush=True)
        except RuntimeError as error:
            print(error, flush=True)
            time.sleep(10)
        finally:
            fconn.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
