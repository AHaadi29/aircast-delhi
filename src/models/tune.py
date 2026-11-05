"""
Tune LightGBM's settings ("hyperparameters") with Optuna (guide Section 9).

Where this sits in the architecture: box 4, MODELS. Step 1 used sensible starting
settings. Here Optuna tries many combinations and keeps the one with the lowest
error on the validation year.

Fairness rule: early stopping (choosing how many trees) and scoring must not use the
same days. So the validation year is split by month (settings.yaml -> models.tuning):
half the months decide when to stop adding trees, the other half give the score.
The test year is never used here.
"""

from __future__ import annotations

import optuna
import pandas as pd
import yaml

from src.config import ROOT, SETTINGS
from src.models.train import fit_lightgbm, predict_lightgbm

TUNING = SETTINGS["models"]["tuning"]
TUNED_PATH = ROOT / "config" / "lightgbm_tuned.yaml"


def split_validation(valid: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(stopping rows, scoring rows), by the month of the target date."""
    stop = valid["target_date"].dt.month.isin(TUNING["stopping_months"])
    return valid[stop], valid[~stop]


def suggest_params(trial: optuna.Trial) -> dict:
    """The search space: the range Optuna may pick each setting from."""
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),  # step size per tree
        "num_leaves": trial.suggest_int("num_leaves", 7, 63),                         # tree size
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 10, 200),           # rows per leaf
        "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),        # features per tree
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),        # rows per tree
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),          # penalty on big leaves
    }


def mae(model, rows: pd.DataFrame) -> float:
    return float((predict_lightgbm(model, rows) - rows["target"]).abs().mean())


def tune_horizon(train: pd.DataFrame, valid: pd.DataFrame, n_trials: int = TUNING["n_trials"],
                 seed: int = TUNING["seed"], max_trees: int | None = None) -> optuna.Study:
    """Run Optuna for one horizon. Each trial: fit on train, stop early on the stopping
    months, score MAE (µg/m³) on the scoring months. Lower is better."""
    stop, score = split_validation(valid)
    extra = {} if max_trees is None else {"max_trees": max_trees}

    def objective(trial: optuna.Trial) -> float:
        model = fit_lightgbm(train, stop, params=suggest_params(trial), **extra)
        trial.set_user_attr("trees", model.best_iteration)
        return mae(model, score)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return study


def save_tuned(results: dict[int, dict]) -> None:
    """Write the best settings per horizon to config/lightgbm_tuned.yaml (committed, so the
    daily pipeline and the final fit use exactly these)."""
    header = ("# Written by scripts/tune_lightgbm.py. Best LightGBM settings per horizon, chosen on the\n"
              "# validation year (scoring months). Don't edit by hand: re-run the script.\n")
    with open(TUNED_PATH, "w", encoding="utf-8") as f:
        f.write(header)
        yaml.safe_dump({f"d{h}": r for h, r in results.items()}, f, sort_keys=False)


def load_tuned(horizon: int) -> dict:
    with open(TUNED_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)[f"d{horizon}"]


def tuned_params_and_trees(horizon: int) -> tuple[dict, int]:
    """Split the saved entry into LightGBM settings and the tree count."""
    saved = dict(load_tuned(horizon))
    trees = saved.pop("trees")
    saved.pop("validation_mae_scoring_months", None)
    return saved, trees
