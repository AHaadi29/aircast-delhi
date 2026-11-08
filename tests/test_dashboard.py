"""Offline tests for what the dashboard reads."""

import pandas as pd

from src.dashboard import queries as q
from src.pipeline import store
from tests.test_alerts import ISSUE, _forecasts


def test_latest_run_and_its_forecasts(tmp_path):
    conn = store.connect(tmp_path / "f.db")
    assert q.latest_run(conn) is None
    store.save_forecasts(conn, _forecasts({"rohini": 340}))
    store.save_run(conn, ISSUE, "test", ["one note"])
    run = q.latest_run(conn)
    assert run["notes"] == ["one note"] and run["status"] == "degraded"
    f = q.forecasts_for(conn, run["issue_date"])
    assert len(f) == 3 and f["name"].iloc[0] == "Rohini"
    assert f["lat"].notna().all() and f["colour"].str.startswith("#").all()
    assert isinstance(f["reasons"].iloc[0], list)


def test_accuracy_summary_and_rolling_mae():
    v = pd.DataFrame({"horizon": [1, 1, 2], "target_date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-01"]),
                      "forecast": [100.0, 200.0, 50.0], "actual": [110.0, 180.0, 50.0],
                      "persistence": [130.0, 150.0, 80.0]})
    s = q.accuracy_summary(v).set_index("horizon")
    assert s.loc[1, "mae"] == 15 and s.loc[1, "persistence_mae"] == 25 and s.loc[2, "n"] == 1
    r = q.rolling_mae(v, 1, window=2)
    assert list(r.columns) == ["target_date", "model", "persistence"] and r["model"].iloc[-1] == 15
    assert q.accuracy_summary(v.iloc[:0]).empty


def test_backtest_file_is_in_the_repo_and_readable():
    b = q.load_backtest()
    assert set(b["horizon"]) == {1, 2, 3}
    assert b["target_date"].min() >= pd.Timestamp("2025-10-01")      # test year only
    assert b[["actual", "forecast"]].notna().all().all()


def test_every_page_runs_with_live_verified_forecasts(tmp_path, monkeypatch):
    """Run the real Streamlit app on a small database that already has checked forecasts."""
    from streamlit.testing.v1 import AppTest

    db = tmp_path / "f.db"
    conn = store.connect(db)
    for d in range(5):
        issue = ISSUE + pd.Timedelta(days=d)
        f = _forecasts({"rohini": 340, "lodhi_road": 150}).assign(
            issue_date=issue, target_date=lambda x: issue + pd.to_timedelta(x["horizon"], unit="D"))
        store.save_forecasts(conn, f)
        store.save_run(conn, issue, "test", [])
    actual = pd.DataFrame([{"station": s, "date": ISSUE + pd.Timedelta(days=d), "pm25": 140.0, "valid_hours": 24}
                           for s in ("rohini", "lodhi_road") for d in range(1, 6)])
    store.upsert_actuals(conn, actual)
    conn.close()
    monkeypatch.setattr(store, "DB_PATH", db)

    for page in ("page_forecast", "page_accuracy", "page_insights", "page_about"):
        at = AppTest.from_function(_run_page, args=(page,), default_timeout=60)
        at.run()
        assert not at.exception, f"{page}: {at.exception}"
        assert at.title, f"{page} shows nothing"
    # the live-accuracy section appears once forecasts are checked
    at = AppTest.from_function(_run_page, args=("page_accuracy",), default_timeout=60).run()
    assert any("D+1 average miss" in m.label for m in at.metric)


def _run_page(name):
    """Runs inside Streamlit's test runner: import the views and draw one page."""
    import sys
    from pathlib import Path
    root = Path.cwd()
    sys.path.insert(0, str(root))
    from app import views
    getattr(views, name)()
