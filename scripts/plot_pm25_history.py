"""
Phase 1, step 3: your first look at the data.

    .venv\\Scripts\\python scripts/plot_pm25_history.py

Prints a data-coverage report and saves two charts to docs/figures/:
  1. pm25_history_<city>.png : daily PM2.5 across the years, with AQI bands and Diwali marked
  2. pm25_by_month_<city>.png: average PM2.5 per month (the "winter problem" in one picture)

The cleaning here is deliberately quick and simple. Proper cleaning
(outliers, stuck sensors, gap filling) is Phase 2, in src/process/clean.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # draw straight to files, no window needed
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import ACTIVE_CITIES, CALENDAR_DIR, ROOT, SETTINGS, STATIONS, get_city  # noqa: E402
from src.ingest.openaq import hourly_mean  # noqa: E402
from src.ingest.readings import load_station_readings  # noqa: E402
from src.utils.aqi import AQI_CATEGORIES  # noqa: E402

FIG_DIR = ROOT / "docs" / "figures"

# Chart colours (from a colour-blind-checked palette): one accent, neutral greys
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
ACCENT, DAILY = "#2a78d6", "#b9b8b1"

# PM2.5 values (µg/m³) where each AQI category ends, matching src/utils/aqi.py
PM25_BAND_TOPS = [30, 60, 90, 120, 250]


def load_daily_pm25(city_key: str) -> pd.DataFrame:
    """Hourly readings -> one daily average per station (needs >= 16 valid hours)."""
    rules = SETTINGS["cleaning"]
    frames = []
    for s in [s for s in STATIONS if s["city"] == city_key]:
        df = load_station_readings(s["key"])      # OpenAQ + CPCB, duplicates removed
        if df.empty:
            print(f"  ! no data for {s['name']}")
            continue
        df = df[(df["parameter"] == "pm25") & df["value"].between(rules["pm25_min"], rules["pm25_max"])]
        # Readings come every 15 minutes, so average to hours first; otherwise
        # "16 valid hours" would really mean 16 readings = only 4 hours.
        hourly = hourly_mean(df)
        daily = hourly.groupby(hourly.index.date).agg(["mean", "count"])
        daily = daily[daily["count"] >= rules["min_valid_hours_per_day"]]
        daily = daily.rename(columns={"mean": s["key"]})[[s["key"]]]
        print(f"  {s['name']:<18} {len(hourly):>7,} valid hours  {len(daily):>5,} good days  "
              f"({daily.index.min()} -> {daily.index.max()})")
        frames.append(daily)
    out = pd.concat(frames, axis=1).sort_index()
    out.index = pd.to_datetime(out.index)
    return out


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_history(city_name: str, daily: pd.DataFrame, city_key: str) -> Path:
    # typical station each day; asfreq("D") puts back the missing dates as
    # empty, so a long gap shows as a break instead of a misleading straight line
    city_daily = daily.median(axis=1).asfreq("D")
    smooth = city_daily.rolling(30, min_periods=20, center=True).mean()

    fig, ax = plt.subplots(figsize=(12, 5), facecolor=SURFACE)
    style(ax)

    # Faint AQI bands in the background, labelled on the right
    bottom = 0
    top_y = max(300, city_daily.quantile(0.995) * 1.1)
    for (upper_aqi, name, colour), band_top in zip(AQI_CATEGORIES, PM25_BAND_TOPS + [top_y]):
        ax.axhspan(bottom, min(band_top, top_y), color=colour, alpha=0.10, linewidth=0)
        ax.text(1.005, (bottom + min(band_top, top_y)) / 2, name, transform=ax.get_yaxis_transform(),
                fontsize=8, color=INK_2, va="center")
        bottom = band_top

    ax.plot(city_daily.index, city_daily.values, color=DAILY, linewidth=0.8, label="Daily average")
    ax.plot(smooth.index, smooth.values, color=ACCENT, linewidth=2, label="30-day average")

    # Mark Diwali each year
    fest = pd.read_csv(CALENDAR_DIR / "festivals.csv", parse_dates=["date"])
    for d in fest.loc[fest["event"] == "diwali", "date"]:
        if city_daily.index.min() <= d <= city_daily.index.max():
            ax.axvline(d, color=INK_2, linewidth=0.8, linestyle=":")
            ax.text(d, top_y * 0.97, " Diwali", fontsize=8, color=INK_2, va="top")

    ax.set_ylim(0, top_y)
    ax.set_ylabel("PM2.5 (µg/m³)", color=INK_2, fontsize=9)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK_2)
    ax.set_title(f"{city_name}: daily PM2.5, median of {daily.shape[1]} stations",
                 loc="left", color=INK, fontsize=13, pad=12)

    path = FIG_DIR / f"pm25_history_{city_key}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_by_month(city_name: str, daily: pd.DataFrame, city_key: str) -> Path:
    monthly = daily.median(axis=1).groupby(lambda d: d.month).mean()
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    fig, ax = plt.subplots(figsize=(9, 4.5), facecolor=SURFACE)
    style(ax)
    ax.bar([names[m - 1] for m in monthly.index], monthly.values, color=ACCENT, width=0.6)

    # Label only the worst and the cleanest month (not every bar)
    for m in (monthly.idxmax(), monthly.idxmin()):
        ax.text(names[m - 1], monthly[m] + monthly.max() * 0.02, f"{monthly[m]:.0f}",
                ha="center", fontsize=9, color=INK)

    ax.set_ylabel("Average PM2.5 (µg/m³)", color=INK_2, fontsize=9)
    ax.set_title(f"{city_name}: average PM2.5 by month", loc="left", color=INK, fontsize=13, pad=12)
    path = FIG_DIR / f"pm25_by_month_{city_key}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for city_key in ACTIVE_CITIES:
        city_name = get_city(city_key)["name"]
        print(f"\n=== {city_name}: data coverage ===")
        daily = load_daily_pm25(city_key)
        city_daily = daily.median(axis=1)

        worst = city_daily.idxmax()
        nov = city_daily[city_daily.index.month == 11].mean()
        jul = city_daily[city_daily.index.month == 7].mean()
        print(f"\nWorst day: {worst.date()} with {city_daily.max():.0f} µg/m³")
        print(f"Average November: {nov:.0f} µg/m³ vs July: {jul:.0f} µg/m³ ({nov / jul:.1f}x worse)")

        for p in (plot_history(city_name, daily, city_key), plot_by_month(city_name, daily, city_key)):
            print(f"Saved {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
