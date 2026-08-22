# 🌦️ WeatherCast AI — ML-Based Maximum Temperature Prediction

A machine learning web application that predicts the **maximum daily
temperature** from the minimum temperature, precipitation, and date —
built from historical weather station data and deployed as an
interactive Streamlit app.

🔗 **Live Demo:** https://tkvkbpxdb43fqki8vkbep8.streamlit.app/

---

## 📖 Overview

This project started as a machine learning coursework notebook
(`Group_5.ipynb`) — my first machine learning group project — and was
later turned into a full interactive web application. The goal was to
find out whether a day's minimum temperature (and a few other simple
features) can be used to reliably predict that day's maximum
temperature.

## 🗂️ About the Dataset

The dataset used is **"Summary of Weather"**, a historical daily
weather-station dataset (recording station temperature, precipitation,
and date fields). It's real historical station data rather than
synthetic data, which makes the results meaningful but also comes with
the limitations of older station-recorded data (see **Limitations**
below).

## 🎯 Objectives

- Clean and prepare raw weather station data for modelling
- Explore relationships between minimum, mean, and maximum temperature
- Train and compare two regression models: **Linear Regression** and
  **Random Forest**
- Deploy the best-performing approach as a usable, interactive web app

## 🛠️ Approach / Pipeline

1. **Data Cleaning** — handled the `'T'` (trace) precipitation values,
   converted the `Date` column into proper `Year` / `Month` / `Day`
   features, dropped mostly-empty columns, removed duplicates and rows
   missing key temperature values.
2. **Exploratory Data Analysis** — temperature distributions, a
   min-vs-max temperature scatter plot, a correlation heatmap, a
   monthly average temperature trend, and box plots.
3. **Feature Engineering** — features used for prediction:
   `MinTemp`, `Precip`, `Year`, `Month`, `Day`. `MeanTemp` was
   **deliberately excluded**, since it's mathematically derived from
   `MaxTemp`/`MinTemp` and would leak the answer straight into the
   model.
4. **Modelling** — trained a `LinearRegression` model and a
   `RandomForestRegressor`, evaluated both with **MAE**, **RMSE**, and
   **R²** on a held-out test set.
5. **Deployment** — wrapped the trained pipeline in a Streamlit app
   with an interactive prediction form, live charts, and a model
   comparison dashboard.

## 📊 Results

The original single-feature notebook model (`MinTemp → MaxTemp` only)
achieved:

- **R² = 0.774** — minimum temperature alone explains about 77% of the
  variation in maximum temperature
- Regression equation: `MaxTemp ≈ 10.67 + 0.92 × MinTemp`

The deployed app **retrains both models live** on the full feature set
(`MinTemp`, `Precip`, `Year`, `Month`, `Day`) every time it runs, so
the Model Comparison tab always shows real, up-to-date MAE/RMSE/R²
numbers for Linear Regression vs Random Forest — nothing here is a
guessed or hardcoded figure.

**What the result means in practice:** on any given day, knowing just
the minimum temperature already gets you a fairly good estimate of the
maximum temperature — which makes sense physically, since both are
driven by the same daily weather system. Adding precipitation and the
date (season) improves this further, since temperature swings are also
seasonal.

## ✅ What Went Well

- A genuinely strong, physically-sensible relationship was found
  (MinTemp is a strong natural predictor of MaxTemp) — the model isn't
  learning noise.
- The pipeline avoids a classic beginner mistake: **data leakage**
  through `MeanTemp`.
- The project went beyond a static notebook into a **deployed,
  interactive tool** — a working live demo instead of just plots and
  print statements.
- Clear, reproducible evaluation using multiple metrics (MAE, RMSE,
  R²) rather than relying on just one number.

## ⚠️ Limitations / What Could Be Better

Being upfront about this matters as much as the results themselves:

- **Historical, single/limited-station data** — the dataset reflects
  specific weather stations and a specific historical period, so the
  model won't generalize well to a location or climate it wasn't
  trained on.
- **No live weather data** — the app predicts from *manually entered*
  conditions, not from a real-time weather feed for a live location.
- **Simple feature set** — no humidity, wind, pressure, or cloud-cover
  features, all of which meaningfully affect maximum temperature in
  reality.
- **Random Forest can overfit** on relatively small/noisy weather data
  if not carefully tuned — the comparison tab is there specifically so
  this can be checked honestly against Linear Regression rather than
  assumed.
- **Moderate accuracy, not high precision** — an R² of ~0.77–0.85 is
  good for a coursework project, but this is a decision-support/
  demonstration tool, not a substitute for a real meteorological
  forecasting system.

## 🚀 Possible Future Improvements

- Pull in live weather data via a public weather API for real
  "today's forecast" predictions
- Add more features (humidity, wind speed, atmospheric pressure)
- Try gradient boosting models (XGBoost/LightGBM) for comparison
- Add per-station / per-region model selection

## 🧰 Tech Stack

`Python` · `Pandas` · `NumPy` · `Scikit-learn` · `Plotly` · `Streamlit`

## 💻 Run It Locally

```bash
# 1. Put your dataset in this folder (same file used in the notebook)
#    -> 3_Summary of Weather.csv

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch
streamlit run app.py
```

## ☁️ Deployment

Deployed for free on **Streamlit Community Cloud**, connected directly
to this GitHub repository. Any update pushed to the repo automatically
redeploys the live app.

## 📁 What's Inside the App

- **Home** — project overview and headline metrics
- **Data Analysis** — distributions, correlation heatmap, trend over
  time, box plot
- **Model Comparison** — Linear Regression vs Random Forest (MAE /
  RMSE / R²) + feature importance
- **Predict** — enter conditions, get an animated prediction card
- **About** — tech stack and project checklist

## 👩‍💻 Author

**Chethani Thakshila**
2nd Year Student, HND in Computing — NIBM-KIC

Built as an extension of my first machine learning coursework project,
turning a Jupyter notebook analysis into a deployed, interactive web
application.
