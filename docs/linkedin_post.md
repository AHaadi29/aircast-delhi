# LinkedIn post (draft)

Write it in your own voice before posting: change anything that doesn't sound like you.
Attach `docs/figures/dashboard_demo.gif` (or a screenshot of the Forecast page) and
`docs/figures/pm25_by_fires_and_wind.png`.

---

Delhi's air gets worse every winter, and everyone blames the crop fires in Punjab and Haryana.
I built a forecaster to see how much that's true, and to predict the next 3 days.

🌫️ AirCast forecasts the daily PM2.5 and AQI at 8 Delhi and 8 Mumbai monitoring stations, 1 to 3 days
ahead, and says why.

What surprised me most: **fires only matter when the wind brings them.** In October and November, after
a day with 500+ fires, Delhi averaged 209 µg/m³ when the wind came from the north-west, and 162 when it
didn't. Calm air matters even more: under 4 km/h of wind, 220 µg/m³; over 13 km/h, 107.

How it does on a full year it never saw:
• next-day average miss of 20 µg/m³, vs 30 for "same as yesterday" and 58 for the CAMS physics model
• 13 of 13 months better than the best simple forecast
• an "80% likely" range that really held the real value 80% of the time

Adding Mumbai taught me something too: my Delhi model, used as-is in Mumbai, was worse than just
guessing "same as yesterday". It expected Delhi-sized pollution. One model trained on both cities beat
that simple guess in Mumbai on every horizon, and cost Delhi almost nothing.

Its worst misses are honest ones: the day after Diwali and sudden smog episodes. It has only seen
a handful of Diwalis.

Under the hood:
• Python, LightGBM, Optuna, SHAP, Streamlit, SQLite
• data from OpenAQ, Open-Meteo, NASA FIRMS and CAMS
• features built so that nothing after 6 AM on the forecast day can leak in (and a test that checks it)
• a GitHub Actions job that forecasts every morning and scores yesterday's forecasts in public
• a weekly retrain that only replaces the live model if the new one is at least as good (champion vs challenger)

Dashboard: https://aircast-india.streamlit.app
Code: https://github.com/AHaadi29/aircast-delhi

#MachineLearning #AirQuality #Delhi #DataScience #Python
