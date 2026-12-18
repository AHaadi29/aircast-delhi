"""
Weekly retrain with a champion vs challenger check (guide 12.2).

Where this sits in the architecture: box 4, MODELS, kept fresh. Every Monday:
  1. top up the history tables with last week's data   (src/pipeline/history.py)
  2. rebuild the feature table with the SAME build_features as training
  3. champion = the live models in models/. challenger = the same recipe (today's code
     and settings) fit on everything before the "holdout": the newest days the champion
     has never seen (at most `holdout_max_days`).
  4. score both on the holdout. The challenger wins if its average miss (MAE, over the
     three horizons) is no more than `tolerance` worse than the champion's.
  5. winner = challenger: refit on ALL rows (holdout included) and replace the live models.
     winner = champion: keep the live models, so a bad week of data can't break them.
Every decision is appended to models/retrain_log.csv.

Run:  python -m src.pipeline.weekly           (needs the history tables in data/processed)
      python -m src.pipeline.weekly --dry-run (decide, but don't save anything)
"""

from __future__ import annotations

import argparse
import csv
import sys

import pandas as pd

from src.config import CALENDAR_DIR, FEATURES_DIR, MODELS_DIR, SETTINGS
from src.features.build import build_features
from src.models import final
from src.models.train import fit_lightgbm_fixed, predict_lightgbm
from src.models.tune import tuned_params_and_trees
from src.pipeline import history, retrain

W = SETTINGS["weekly_retrain"]
LOG_PATH = MODELS_DIR / "retrain_log.csv"


def feature_table(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Rows with an answer, up to the last day every target-day source covers
    (a row with missing weather only because the archive lags would teach the model nonsense)."""
    rows = build_features(
        hourly=tables["pm25_hourly"], daily=tables["pm25_daily"],
        weather_daily=tables["weather_daily"], fires=tables["fires_daily"], cams=tables["cams_daily"],
        festivals=pd.read_csv(CALENDAR_DIR / "festivals.csv"),
        periods=pd.read_csv(CALENDAR_DIR / "special_periods.csv"),
    )
    # the newest day that EVERY city's weather and CAMS reach
    covered = min(pd.Timestamp(tables["weather_daily"].groupby("city")["date"].max().min()),
                  pd.Timestamp(tables["cams_daily"].groupby("city")["date"].max().min()))
    rows = rows[rows["target"].notna() & (rows["target_date"] <= covered)]
    return rows.reset_index(drop=True)


def holdout_start(rows: pd.DataFrame, champion_until: pd.Timestamp) -> pd.Timestamp:
    """First target day of the holdout: after everything the champion learned from,
    and no more than `holdout_max_days` before the newest answer."""
    newest = rows["target_date"].max()
    return max(champion_until + pd.Timedelta(days=1), newest - pd.Timedelta(days=W["holdout_max_days"] - 1))


def mae(actual: pd.Series, pred: pd.Series) -> float:
    return float((pred - actual).abs().mean())


def compare(features: pd.DataFrame, champions: dict, champion_until: dict,
            fit=fit_lightgbm_fixed, settings=tuned_params_and_trees) -> dict:
    """Score champion and challenger per horizon on the holdout. `champions[h]` is the
    live point model for horizon h, `champion_until[h]` the last answer it learned."""
    result = {"horizons": {}}
    for h in SETTINGS["horizons"]:
        rows = features[features["horizon"] == h]
        start = holdout_start(rows, champion_until[h])
        hold, before = rows[rows["target_date"] >= start], rows[rows["target_date"] < start]
        entry = {"holdout_from": f"{start:%Y-%m-%d}", "holdout_rows": len(hold)}
        if len(hold) >= W["min_holdout_rows"]:
            params, trees = settings(h)
            challenger = fit(before, params, trees)
            entry["champion_mae"] = round(mae(hold["target"], predict_lightgbm(champions[h], hold)), 2)
            entry["challenger_mae"] = round(mae(hold["target"], predict_lightgbm(challenger, hold)), 2)
        result["horizons"][h] = entry
    scored = [e for e in result["horizons"].values() if "champion_mae" in e]
    if len(scored) < len(SETTINGS["horizons"]):
        result.update(decision="keep champion", reason=f"fewer than {W['min_holdout_rows']} new verified "
                      "rows for some horizon: nothing reliable to compare on")
        return result
    champ = sum(e["champion_mae"] for e in scored) / len(scored)
    chall = sum(e["challenger_mae"] for e in scored) / len(scored)
    result.update(champion_mae=round(champ, 2), challenger_mae=round(chall, 2))
    if chall <= champ * (1 + W["tolerance"]):
        result.update(decision="promote challenger",
                      reason=f"challenger MAE {chall:.1f} vs champion {champ:.1f} (allowed up to "
                             f"{champ * (1 + W['tolerance']):.1f})")
    else:
        result.update(decision="keep champion",
                      reason=f"challenger MAE {chall:.1f} is worse than champion {champ:.1f} by more "
                             f"than {W['tolerance']:.0%}")
    return result


def append_log(entry: dict, path=LOG_PATH) -> None:
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(entry))
        if new:
            w.writeheader()
        w.writerow(entry)


def log_row(run_date, champion_version: str, result: dict, data_until: dict, new_version: str | None) -> dict:
    row = {"run_date": f"{pd.Timestamp(run_date):%Y-%m-%d}", "champion": champion_version,
           "decision": result["decision"], "live_model": new_version or champion_version,
           "champion_mae": result.get("champion_mae", ""), "challenger_mae": result.get("challenger_mae", "")}
    for h, e in result["horizons"].items():
        row[f"d{h}_holdout_from"] = e["holdout_from"]
        row[f"d{h}_rows"] = e["holdout_rows"]
        row[f"d{h}_champion"] = e.get("champion_mae", "")
        row[f"d{h}_challenger"] = e.get("challenger_mae", "")
    row["pm25_until"] = data_until["pm25_daily"]
    row["weather_until"] = data_until["weather_daily"]
    row["reason"] = result["reason"]
    return row


def run(dry_run: bool = False, refresh: bool = True, today=None) -> dict:
    today = pd.Timestamp(today or pd.Timestamp.now(tz=SETTINGS["timezone"]).date())
    tables = history.load_tables()
    notes: list[str] = []
    if refresh:
        tables, notes = history.refresh_all(tables, today.date())
    until = history.last_days(tables)
    print("History now ends:", ", ".join(f"{k} {v}" for k, v in until.items()), flush=True)
    for n in notes:
        print("  note:", n, flush=True)

    features = feature_table(tables)
    meta = retrain.load_meta()
    champions = {h: final.load_models(h)["lightgbm"] for h in SETTINGS["horizons"]}
    champion_until = {h: pd.Timestamp(meta["horizons"][f"d{h}"]["answers_until"]) for h in SETTINGS["horizons"]}
    result = compare(features, champions, champion_until)
    for h, e in result["horizons"].items():
        scores = (f"champion {e['champion_mae']:.1f}, challenger {e['challenger_mae']:.1f}"
                  if "champion_mae" in e else "not scored")
        print(f"D+{h}: holdout from {e['holdout_from']} ({e['holdout_rows']} rows): {scores}", flush=True)
    print(f"Decision: {result['decision']} ({result['reason']})", flush=True)

    if dry_run:
        return result
    history.save_tables(tables)
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    features.to_parquet(FEATURES_DIR / "features.parquet", index=False)
    new_version = None
    if result["decision"] == "promote challenger":
        new_version = retrain.retrain_live(features, today=today)["model_version"]
    append_log(log_row(today, meta["model_version"], result, until, new_version))
    result["notes"] = notes
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Weekly retrain: champion vs challenger")
    ap.add_argument("--dry-run", action="store_true", help="decide but save nothing")
    ap.add_argument("--no-refresh", action="store_true", help="use the history tables as they are")
    args = ap.parse_args(argv)
    run(dry_run=args.dry_run, refresh=not args.no_refresh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
