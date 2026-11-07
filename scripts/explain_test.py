"""
Phase 4, step 6: SHAP explanations and the 20 worst forecasts of the test year.

    .venv\\Scripts\\python scripts/explain_test.py

Needs models/test_fit/ and data/features/test_predictions.parquet (scripts/final_test.py).
Writes docs/figures/shap_importance.png and data/features/worst_days.csv.
Explains only; nothing is refit or tuned.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import FEATURES_DIR, SETTINGS  # noqa: E402
from src.models import explain, final  # noqa: E402
from src.models.baselines import category_of  # noqa: E402
from src.utils import plotting  # noqa: E402

N_WORST = 20


def importance_chart(share: pd.Series) -> Path:
    names = [explain.GROUPS[g][2] for g in share.index][::-1]
    fig, ax = plotting.new_chart(8, 5)
    ax.barh(names, share.to_numpy()[::-1], color=plotting.ACCENT)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=plotting.GRID, linewidth=0.8)
    ax.set_xlabel("share of the average push (%)", color=plotting.INK_2, fontsize=9)
    plotting.title(ax, "What moves the D+1 forecast (SHAP, test year)")
    return plotting.save(fig, "shap_importance")


def main() -> None:
    rows = pd.read_parquet(FEATURES_DIR / "test_predictions.parquet")
    pd.set_option("display.width", 200, "display.max_colwidth", 200)

    shares, explained = {}, []
    for h in SETTINGS["horizons"]:
        model = final.load_models(h, folder=final.TEST_FIT_DIR)["lightgbm"]
        r = rows[rows["horizon"] == h]
        if h == 1:
            print(f"SHAP check vs shap library, max gap: {explain.tree_explainer_check(model, r.head(200)):.2e}")
        values, base = explain.shap_log(model, r)
        imp = explain.global_importance(explain.group_shap(values))
        shares[f"D+{h}"] = 100 * imp / imp.sum()
        explained.append(r.join(explain.explain(model, r)))
        print(f"D+{h}: model average {np.expm1(base):.0f} µg/m³")
    shares = pd.DataFrame(shares).round(1).sort_values("D+1", ascending=False)
    print("\n===== What moves forecasts: share of average |SHAP push| (%) =====")
    print(shares.rename(index=lambda g: explain.GROUPS[g][2]).to_string())
    print("Chart:", importance_chart(shares["D+1"]))

    d1 = pd.concat(explained)
    d1 = d1[d1["horizon"] == 1].copy()

    print("\n===== Example: the highest D+1 forecast of the test year =====")
    ex = d1.loc[d1["lightgbm"].idxmax()]
    print(f"{ex['station']}, {ex['target_date']:%d %b %Y}: model average {ex['average']:.0f}, forecast "
          f"{ex['lightgbm']:.0f}, actual {ex['target']:.0f} µg/m³")
    for line in ex["reasons"]:
        print("   ", line)

    d1["miss"] = d1["lightgbm"] - d1["target"]
    worst = d1.reindex(d1["miss"].abs().sort_values(ascending=False).index).head(N_WORST)
    worst = worst.assign(
        date=worst["target_date"].dt.strftime("%Y-%m-%d"),
        actual=worst["target"].round(0), forecast=worst["lightgbm"].round(0), miss=worst["miss"].round(0),
        last24h=worst["pm25_last24h"].round(0), category_ok=category_of(worst["target"]) == category_of(worst["lightgbm"]),
        why=worst["reasons"].map(" | ".join),
    )
    cols = ["date", "station", "actual", "forecast", "miss", "last24h", "fires_last1d",
            "wind_speed_mean", "rain_total", "is_diwali_window", "is_festival", "category_ok", "why"]
    print(f"\n===== The {N_WORST} worst D+1 misses of the test year =====")
    print(worst[cols].round(1).to_string(index=False))
    worst[cols].to_csv(FEATURES_DIR / "worst_days.csv", index=False)

    print("\nPatterns:")
    print(f"  forecast too low: {(worst['miss'] < 0).sum()} of {N_WORST}; too high: {(worst['miss'] > 0).sum()}")
    print("  by month:", worst["target_date"].dt.strftime("%b %Y").value_counts().to_dict())
    print("  dates with several stations:", worst["date"].value_counts()[lambda s: s > 1].to_dict())
    print("  by station:", worst["station"].value_counts().to_dict())
    print(f"  AQI category still right on {worst['category_ok'].sum()} of {N_WORST}")
    big = d1["miss"].abs() > 100
    print(f"  D+1 misses over 100 µg/m³: {big.sum()} of {len(d1)} forecasts ({100 * big.mean():.1f}%)")


if __name__ == "__main__":
    main()
