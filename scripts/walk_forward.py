"""
Phase 4, step 3: walk-forward validation over the validation year (Oct 2024 - Sep 2025).

    .venv\\Scripts\\python scripts/walk_forward.py

For each month and horizon: retrain tuned LightGBM on everything known before that
month, forecast the month, and compare with persistence and climatology.
The test year is not used. Saves data/features/walk_forward.csv.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import FEATURES_DIR, SETTINGS  # noqa: E402
from src.models import walk_forward  # noqa: E402
from src.models.tune import tuned_params_and_trees  # noqa: E402


def main() -> None:
    features = pd.read_parquet(FEATURES_DIR / "features.parquet")
    months = walk_forward.months_of(features[features["split"] == "validation"])

    parts = []
    for h in SETTINGS["horizons"]:
        params, trees = tuned_params_and_trees(h)
        parts.append(walk_forward.run(features, h, months, params, trees))
        print(f"D+{h}: {len(months)} months done", flush=True)
    res = pd.concat(parts, ignore_index=True)
    res["best_baseline"] = res[["persistence", "climatology"]].min(axis=1)
    res["lightgbm_gain_%"] = 100 * (1 - res["lightgbm"] / res["best_baseline"])
    res.to_csv(FEATURES_DIR / "walk_forward.csv", index=False)

    for h, g in res.groupby("horizon"):
        print(f"\n===== D+{h}: MAE per month =====")
        print(g.set_index("month")[["rows", "lightgbm", "persistence", "climatology", "lightgbm_gain_%"]]
              .round(1).to_string())
        wins = (g["lightgbm"] < g["best_baseline"]).sum()
        print(f"LightGBM beats the best baseline in {wins} of {len(g)} months; "
              f"monthly MAE ranges {g['lightgbm'].min():.1f} to {g['lightgbm'].max():.1f}")

    w = res.assign(err=lambda d: d["lightgbm"] * d["rows"], base=lambda d: d["best_baseline"] * d["rows"])
    summary = w.groupby("horizon").apply(lambda g: pd.Series({
        "lightgbm": g["err"].sum() / g["rows"].sum(),
        "best_baseline_per_month": g["base"].sum() / g["rows"].sum(),
        "months_won": f"{(g['lightgbm'] < g['best_baseline']).sum()}/{len(g)}",
    }))
    print("\nWhole year (row-weighted MAE):")
    print(summary.to_string())


if __name__ == "__main__":
    main()
