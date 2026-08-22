# WeatherCast AI

Machine-learning web app that predicts maximum temperature from minimum
temperature, precipitation and date — built on top of the analysis in
`Group_5.ipynb`.

## 1. Run it locally

```bash
# 1. Put your dataset in this folder (same file used in the notebook)
#    -> 3_Summary of Weather.csv

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch
streamlit run app.py
```

Your browser will open at `http://localhost:8501`.

## 2. Put it live (free, for your LinkedIn post)

1. Create a new GitHub repo and push these files to it:
   - `app.py`
   - `requirements.txt`
   - `3_Summary of Weather.csv`
   - `README.md`
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **New app**, pick your repo/branch, and set the main file to `app.py`.
4. Click **Deploy**. In a minute or two you'll get a public URL like
   `https://your-app-name.streamlit.app` — that's your live demo link.

> If your CSV is large, check GitHub's file-size limits. If it's an issue,
> commit a compressed/sampled version, or host the CSV externally and load
> it with `pd.read_csv(url)` in `load_data()`.

## 3. What's inside

- **Home** — project overview and headline metrics
- **Data Analysis** — distributions, correlation heatmap, trend over time, box plot
- **Model Comparison** — Linear Regression vs Random Forest (MAE / RMSE / R²) + feature importance
- **Predict** — enter conditions, get an animated prediction card
- **About** — tech stack and project checklist

`MeanTemp` is deliberately left out of the model features because it's
derived directly from `MaxTemp`/`MinTemp` — including it would leak the
answer into the model.

## 4. Suggested LinkedIn post structure

1. Hook: "Can machine learning predict tomorrow's temperature?"
2. The data: cleaning, feature engineering
3. What you found: strong MinTemp → MaxTemp relationship (R² ≈ 0.77 baseline)
4. Model comparison: Linear Regression vs Random Forest
5. The upgrade: turned it into a deployed interactive app
6. Live demo link + GitHub repo link
7. A short screen recording (10–20s) showing an input → prediction is far
   more engaging than a static screenshot.
