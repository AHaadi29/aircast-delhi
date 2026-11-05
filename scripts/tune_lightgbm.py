"""
Phase 4, step 2: tune LightGBM with Optuna, per horizon.

    .venv\\Scripts\\python scripts/tune_lightgbm.py [--trials 60]

For each horizon: try many settings, keep the best, and compare it with the step 1
starting settings on the same scoring months. Writes config/lightgbm_tuned.yaml.
The test year is not used.
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import FEATURES_DIR, SETTINGS  # noqa: E402
from src.models.baselines import persistence, climatology, fit_climatology  # noqa: E402
from src.models.train import fit_lightgbm  # noqa: E402
from src.models.tune import TUNING, mae, save_tuned, split_validation, tune_horizon  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=TUNING["n_trials"])
    args = parser.parse_args()

    features = pd.read_parquet(FEATURES_DIR / "features.parquet")
    clim = fit_climatology(features[features["split"] == "train"])
    results, table = {}, []

    for h in SETTINGS["horizons"]:
        f = features[features["horizon"] == h]
        train, valid = f[f["split"] == "train"], f[f["split"] == "validation"]
        stop, score = split_validation(valid)

        start = time.time()
        study = tune_horizon(train, valid, n_trials=args.trials)
        default = fit_lightgbm(train, stop)                  # step 1 settings, same fair split
        best = study.best_trial
        print(f"D+{h}: {args.trials} trials in {time.time() - start:.0f}s, best trial #{best.number}")

        results[h] = {**best.params, "trees": best.user_attrs["trees"],
                      "validation_mae_scoring_months": round(best.value, 2)}
        table.append({
            "horizon": f"D+{h}",
            "persistence": (persistence(score) - score["target"]).abs().mean(),
            "climatology": (climatology(clim, score) - score["target"]).abs().mean(),
            "lightgbm_default": mae(default, score),
            "lightgbm_tuned": best.value,
            "trees_default": default.best_iteration,
            "trees_tuned": best.user_attrs["trees"],
            "rows": len(score),
        })

    save_tuned(results)
    print("\nMAE on the validation SCORING months (Nov, Jan, Mar, May, Jul, Sep):")
    print(pd.DataFrame(table).set_index("horizon").round(1).to_string())
    print("\nBest settings:")
    print(pd.DataFrame(results).round(4).to_string())
    print("\nSaved config/lightgbm_tuned.yaml")


if __name__ == "__main__":
    main()
