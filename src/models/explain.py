"""
Explain each forecast with SHAP (guide Section 11): "why does tomorrow look bad?"

Where this sits in the architecture: box 4 -> box 6. SHAP splits one prediction into
a push from every feature, starting from the model's average.

The model predicts log(1 + PM2.5), so SHAP pushes add up in log space. In µg/m³ that
means they MULTIPLY: a push of +0.3 is "×1.35, i.e. +35%". We report pushes as % so
they are exact: (prediction + 1) = (average + 1) × (1 + push1) × (1 + push2) × ...

Related features are grouped (all time-of-year columns become "time of year"); SHAP
values can be added within a group, so the groups are still exact.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ACTIVE_CITIES, CITY_OF, FIRE_CITIES
from src.models.train import _x

# group -> (columns, column whose value is shown, plain name, unit)
GROUPS = {
    "recent_pm25": (["pm25_last24h", "pm25_max_last24h"], "pm25_last24h",
                    "PM2.5 in the last 24 hours", "µg/m³"),
    "pm25_days": (["pm25_yesterday", "pm25_lag2", "pm25_lag3", "pm25_roll7", "pm25_trend"], "pm25_roll7",
                  "PM2.5 over the past week", "µg/m³"),
    "time_of_year": (["month_sin", "month_cos", "doy_sin", "doy_cos"], None, "time of year", ""),
    "wind_speed": (["wind_speed_mean", "wind_speed_min"], "wind_speed_mean", "wind speed", "km/h"),
    "wind_direction": (["wind_u", "wind_v", "nw_wind"], "nw_wind", "north-west wind", "km/h"),
    "fires": (["fires_last1d", "fires_last3d", "fires_x_nw_wind"], "fires_last1d",
              "farm fires in Punjab/Haryana yesterday", "fires"),
    "temperature": (["temp_mean", "temp_range"], "temp_mean", "temperature", "°C"),
    "humidity": (["humidity_mean"], "humidity_mean", "humidity", "%"),
    "rain": (["rain_total"], "rain_total", "rain", "mm"),
    "day_of_week": (["day_of_week", "is_weekend"], None, "day of the week", ""),
    "festival": (["is_diwali_window", "is_festival"], None, "festival days", ""),
    "lockdown": (["is_lockdown"], None, "lockdown", ""),
    "cams": (["cams_pm25"], "cams_pm25", "CAMS physics forecast", "µg/m³"),
    "station": (["station"], None, "this station", ""),
}


def shap_log(model, rows: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Per-row, per-feature SHAP values (log units) and the base value (model average)."""
    x = _x(rows)
    x["station"] = x["station"].cat.set_categories(model.pandas_categorical[0])
    contrib = model.predict(x, pred_contrib=True)          # LightGBM's built-in TreeSHAP
    values = pd.DataFrame(contrib[:, :-1], columns=x.columns, index=rows.index)
    return values, float(contrib[0, -1])


def group_shap(values: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({g: values[cols].sum(axis=1) for g, (cols, *_) in GROUPS.items()})


def as_percent(log_push):
    """Log-space push -> % change of (PM2.5 + 1)."""
    return 100 * (np.exp(log_push) - 1)


def global_importance(grouped: pd.DataFrame) -> pd.Series:
    """Mean |push| per group (log units): how much each group moves forecasts on average."""
    return grouped.abs().mean().sort_values(ascending=False)


def reasons(row: pd.Series, grouped_row: pd.Series, n_up: int = 3, n_down: int = 1,
            min_percent: float = 1.0) -> list[str]:
    """Top pushes up and down for one forecast, as plain English lines.
    Pushes smaller than `min_percent` are left out."""
    grouped_row = grouped_row[as_percent(grouped_row).abs().round() >= min_percent]
    def line(group: str) -> str:
        _, col, name, unit = GROUPS[group]
        pct = as_percent(grouped_row[group])
        value = f" ({row[col]:.0f} {unit})".replace(" )", ")") if col and pd.notna(row[col]) else ""
        return f"{'up' if pct > 0 else 'down'} {pct:+.0f}%: {name}{value}"

    ups = grouped_row[grouped_row > 0].sort_values(ascending=False).head(n_up).index
    downs = grouped_row[grouped_row < 0].sort_values().head(n_down).index
    return [line(g) for g in ups] + [line(g) for g in downs]


def explain(model, rows: pd.DataFrame, **kw) -> pd.DataFrame:
    """For each row: the model's average (µg/m³), the forecast, and its reasons."""
    values, base = shap_log(model, rows)
    grouped = group_shap(values)
    # Cities the crop-fire smoke doesn't reach (Mumbai) have no fire clues; the model's push
    # for "no fire data" is really "this is that city", so it goes to the station group.
    no_smoke = ~rows["station"].astype(str).map(CITY_OF).fillna(ACTIVE_CITIES[0]).isin(FIRE_CITIES)
    grouped.loc[no_smoke, "station"] += grouped.loc[no_smoke, "fires"]
    grouped.loc[no_smoke, "fires"] = 0.0
    out = pd.DataFrame(index=rows.index)
    out["average"] = np.expm1(base)
    out["forecast"] = np.expm1(base + values.sum(axis=1))
    out["reasons"] = [reasons(rows.loc[i], grouped.loc[i], **kw) for i in rows.index]
    return out


def tree_explainer_check(model, rows: pd.DataFrame) -> float:
    """Largest gap between LightGBM's built-in SHAP and the shap library's TreeExplainer
    (they should agree; used once in the script as a sanity check)."""
    import shap   # only here: the daily job uses LightGBM's own SHAP and skips this import
    x = _x(rows)
    x["station"] = x["station"].cat.set_categories(model.pandas_categorical[0])
    lib = shap.TreeExplainer(model).shap_values(x)
    own, _ = shap_log(model, rows)
    return float(np.abs(np.asarray(lib) - own.to_numpy()).max())
