"""
WeatherCast AI — Machine Learning Based Maximum Temperature Prediction
------------------------------------------------------------------------
A professional, weather-themed Streamlit web app built on top of the
data-cleaning + modelling pipeline from Group_5.ipynb.

Run locally:
    1) Put your "3_Summary of Weather.csv" file in this same folder
    2) pip install -r requirements.txt
    3) streamlit run app.py

Deploy for free (to get a live link for LinkedIn):
    - Push this folder (app.py, requirements.txt, the csv, README.md) to a
      GitHub repo, then deploy on https://share.streamlit.io (Streamlit
      Community Cloud) pointing at app.py. See README.md for details.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

DATA_PATH = "3_Summary of Weather.csv"
FEATURES = ["MinTemp", "Precip", "Year", "Month", "Day"]
TARGET = "MaxTemp"

st.set_page_config(
    page_title="WeatherCast AI",
    page_icon="\u26c5",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ----------------------------------------------------------------------
# THEME / CSS  (pure CSS animations — no external assets required)
# ----------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap');

    html, body, [class*="css"]  { font-family: 'Poppins', sans-serif; }

    #MainMenu, footer, header {visibility: hidden;}

    .stApp {
        background: linear-gradient(180deg, #4facfe 0%, #a1c4fd 45%, #e6f3ff 100%);
    }

    /* ---------- Hero banner ---------- */
    .hero {
        position: relative;
        overflow: hidden;
        border-radius: 22px;
        padding: 46px 32px 60px 32px;
        margin-bottom: 22px;
        background: linear-gradient(135deg, #2b7fe0 0%, #6db3f2 60%, #a8d8ff 100%);
        box-shadow: 0 12px 30px rgba(30, 90, 160, 0.25);
    }
    .hero h1 {
        color: #ffffff;
        font-size: 2.6rem;
        font-weight: 700;
        margin: 0 0 6px 0;
        text-shadow: 0 2px 8px rgba(0,0,0,0.15);
    }
    .hero p {
        color: #eaf5ff;
        font-size: 1.05rem;
        max-width: 640px;
        margin: 0;
    }

    .sun {
        position: absolute;
        top: -30px; right: 40px;
        width: 110px; height: 110px;
        border-radius: 50%;
        background: radial-gradient(circle at 35% 35%, #fff6cf, #ffd35c 60%, #ffb703 100%);
        box-shadow: 0 0 45px 18px rgba(255, 214, 92, 0.55);
        animation: pulse 3.5s ease-in-out infinite;
    }
    @keyframes pulse {
        0%, 100% { transform: scale(1); }
        50% { transform: scale(1.08); }
    }

    .cloud {
        position: absolute;
        background: rgba(255,255,255,0.85);
        border-radius: 50px;
        opacity: 0.9;
    }
    .cloud:before, .cloud:after {
        content: "";
        position: absolute;
        background: rgba(255,255,255,0.85);
        border-radius: 50%;
    }
    .c1 { width: 90px; height: 32px; top: 30px; left: -100px; animation: drift 18s linear infinite; }
    .c1:before { width: 46px; height: 46px; top: -22px; left: 10px; }
    .c1:after  { width: 36px; height: 36px; top: -16px; left: 46px; }
    .c2 { width: 60px; height: 22px; top: 90px; left: -160px; animation: drift 26s linear infinite 4s; opacity:0.7;}
    .c2:before { width: 30px; height: 30px; top: -14px; left: 8px; }
    .c2:after  { width: 24px; height: 24px; top: -10px; left: 30px; }
    @keyframes drift {
        0% { transform: translateX(0); }
        100% { transform: translateX(900px); }
    }

    /* ---------- Metric / glass cards ---------- */
    .glass {
        background: rgba(255,255,255,0.55);
        backdrop-filter: blur(6px);
        border-radius: 16px;
        padding: 18px 20px;
        border: 1px solid rgba(255,255,255,0.6);
        box-shadow: 0 6px 18px rgba(30,90,160,0.10);
    }

    .result-card {
        text-align: center;
        border-radius: 20px;
        padding: 34px 20px;
        background: linear-gradient(135deg, #ffdf8e 0%, #ffb347 100%);
        box-shadow: 0 10px 28px rgba(255,150,50,0.35);
        animation: pop 0.5s ease;
    }
    @keyframes pop {
        0% { transform: scale(0.85); opacity: 0; }
        100% { transform: scale(1); opacity: 1; }
    }
    .result-card .temp {
        font-size: 3.2rem;
        font-weight: 700;
        color: #7a3b00;
    }

    .rain { position: relative; height: 40px; overflow: hidden; }
    .drop {
        position: absolute; top: -20px; width: 2px; height: 16px;
        background: rgba(70,130,220,0.55); border-radius: 2px;
        animation: fall 1.1s linear infinite;
    }
    @keyframes fall { 0% { transform: translateY(-20px);} 100% { transform: translateY(60px); opacity:0;} }

    .badge {
        display: inline-block; padding: 5px 14px; margin: 3px;
        border-radius: 20px; background: rgba(43,127,224,0.12);
        color: #1a5fb4; font-weight: 600; font-size: 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def hero(title: str, subtitle: str) -> None:
    clouds = "".join(f'<div class="cloud c{i}"></div>' for i in (1, 2))
    st.markdown(
        f"""
        <div class="hero">
            <div class="sun"></div>
            {clouds}
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------
# DATA + MODELS  (mirrors the cleaning steps used in Group_5.ipynb)
# ----------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["Precip"] = df["Precip"].replace("T", 0)
    df["Precip"] = pd.to_numeric(df["Precip"], errors="coerce")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    df = df.dropna(subset=["MaxTemp", "MinTemp", "MeanTemp", "Precip"])
    return df


@st.cache_resource(show_spinner=False)
def train_models(df: pd.DataFrame):
    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    results = {}

    lr = LinearRegression().fit(X_train, y_train)
    rf = RandomForestRegressor(n_estimators=300, max_depth=12, random_state=42).fit(
        X_train, y_train
    )

    for name, mdl in [("Linear Regression", lr), ("Random Forest", rf)]:
        pred = mdl.predict(X_test)
        results[name] = {
            "model": mdl,
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
            "R2": r2_score(y_test, pred),
        }

    # baseline: the original single-feature notebook model, for reference
    Xb = df[["MinTemp"]]
    Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(
        Xb, y, test_size=0.2, random_state=42
    )
    base = LinearRegression().fit(Xb_tr, yb_tr)
    base_pred = base.predict(Xb_te)
    results["Baseline (MinTemp only)"] = {
        "model": base,
        "MAE": mean_absolute_error(yb_te, base_pred),
        "RMSE": np.sqrt(mean_squared_error(yb_te, base_pred)),
        "R2": r2_score(yb_te, base_pred),
    }

    return results


# Try to load the real dataset; if it's missing, run the app in demo mode
data_error = None
try:
    df = load_data()
    results = train_models(df)
    DEMO_MODE = False
except FileNotFoundError:
    data_error = (
        f'Could not find "{DATA_PATH}" in this folder. Add your dataset file '
        "(the same one used in Group_5.ipynb) next to app.py, then restart the app."
    )
    DEMO_MODE = True

# ----------------------------------------------------------------------
# NAVIGATION
# ----------------------------------------------------------------------
tab_home, tab_eda, tab_model, tab_predict, tab_about = st.tabs(
    ["\U0001F3E0 Home", "\U0001F4CA Data Analysis", "\U0001F916 Model Comparison",
     "\U0001F321\uFE0F Predict", "\u2139\uFE0F About"]
)

# ---------------- HOME ----------------
with tab_home:
    hero(
        "WeatherCast AI",
        "Machine learning based maximum temperature prediction — trained on real "
        "historical weather station data, deployed as an interactive web app.",
    )

    if DEMO_MODE:
        st.warning(data_error)
    else:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(
                f'<div class="glass"><b>Rows used</b><br>'
                f'<span style="font-size:1.6rem;font-weight:700;">{len(df):,}</span></div>',
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f'<div class="glass"><b>Best R\u00b2</b><br>'
                f'<span style="font-size:1.6rem;font-weight:700;">'
                f'{max(r["R2"] for r in results.values()):.3f}</span></div>',
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f'<div class="glass"><b>Models trained</b><br>'
                f'<span style="font-size:1.6rem;font-weight:700;">2</span></div>',
                unsafe_allow_html=True,
            )
        with c4:
            st.markdown(
                f'<div class="glass"><b>Features used</b><br>'
                f'<span style="font-size:1.6rem;font-weight:700;">{len(FEATURES)}</span></div>',
                unsafe_allow_html=True,
            )

        st.write("")
        st.markdown(
            "### How it works\n"
            "1. **Clean & prepare** historical station weather data (dates, precipitation, missing values)\n"
            "2. **Explore** temperature distributions, trends and correlations\n"
            "3. **Train & compare** a Linear Regression model against a Random Forest\n"
            "4. **Predict** tomorrow's maximum temperature from today's conditions\n\n"
            "_Note: `MeanTemp` is intentionally excluded from the model features to avoid "
            "data leakage, since it is derived directly from `MaxTemp`/`MinTemp`._"
        )

# ---------------- DATA ANALYSIS ----------------
with tab_eda:
    st.subheader("Exploratory Data Analysis")
    if DEMO_MODE:
        st.info(data_error)
    else:
        colA, colB = st.columns(2)
        with colA:
            fig = px.histogram(
                df, x="MaxTemp", nbins=30, color_discrete_sequence=["#ff8a65"],
                title="Distribution of Maximum Temperature",
            )
            st.plotly_chart(fig, use_container_width=True)
        with colB:
            fig = px.histogram(
                df, x="MinTemp", nbins=30, color_discrete_sequence=["#4fc3f7"],
                title="Distribution of Minimum Temperature",
            )
            st.plotly_chart(fig, use_container_width=True)

        colC, colD = st.columns(2)
        with colC:
            fig = px.scatter(
                df, x="MinTemp", y="MaxTemp", opacity=0.35,
                color_discrete_sequence=["#43a047"],
                title="Min Temp vs Max Temp",
                trendline="ols",
            )
            st.plotly_chart(fig, use_container_width=True)
        with colD:
            corr_cols = ["MaxTemp", "MinTemp", "MeanTemp", "Precip", "Year", "Month", "Day"]
            corr = df[corr_cols].corr()
            fig = px.imshow(
                corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                title="Correlation Matrix",
            )
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Temperature trend over time")
        trend = (
            df.groupby(df["Date"].dt.to_period("M"))[["MinTemp", "MaxTemp"]]
            .mean()
            .reset_index()
        )
        trend["Date"] = trend["Date"].dt.to_timestamp()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=trend["Date"], y=trend["MaxTemp"], name="Max Temp", line=dict(color="#ff7043")))
        fig.add_trace(go.Scatter(x=trend["Date"], y=trend["MinTemp"], name="Min Temp", line=dict(color="#42a5f5")))
        fig.update_layout(title="Monthly Average Temperature Trend")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Box plot")
        fig = px.box(df.melt(value_vars=["MaxTemp", "MinTemp", "MeanTemp"]), x="variable", y="value",
                     color="variable", title="Temperature Spread")
        st.plotly_chart(fig, use_container_width=True)

# ---------------- MODEL COMPARISON ----------------
with tab_model:
    st.subheader("Model Comparison")
    if DEMO_MODE:
        st.info(data_error)
    else:
        rows = []
        for name in ["Baseline (MinTemp only)", "Linear Regression", "Random Forest"]:
            r = results[name]
            rows.append({"Model": name, "MAE": round(r["MAE"], 3),
                         "RMSE": round(r["RMSE"], 3), "R\u00b2": round(r["R2"], 3)})
        table = pd.DataFrame(rows)
        st.dataframe(table, use_container_width=True, hide_index=True)

        fig = go.Figure()
        for metric, color in [("MAE", "#ffb74d"), ("RMSE", "#e57373"), ("R\u00b2", "#64b5f6")]:
            fig.add_trace(go.Bar(name=metric, x=table["Model"], y=table[metric], marker_color=color))
        fig.update_layout(barmode="group", title="Model Performance Comparison")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Feature importance (Random Forest)")
        importances = pd.Series(
            results["Random Forest"]["model"].feature_importances_, index=FEATURES
        ).sort_values()
        fig = px.bar(importances, orientation="h", title="Which features drive the prediction?",
                     labels={"value": "Importance", "index": "Feature"},
                     color_discrete_sequence=["#26a69a"])
        st.plotly_chart(fig, use_container_width=True)

# ---------------- PREDICT ----------------
with tab_predict:
    st.subheader("Predict Tomorrow's Maximum Temperature")
    if DEMO_MODE:
        st.info(data_error)
    else:
        left, right = st.columns([1, 1])
        with left:
            with st.form("predict_form"):
                min_temp = st.slider("Minimum Temperature (\u00b0C)", -10.0, 45.0, 20.0, 0.5)
                precip = st.number_input("Precipitation (mm)", 0.0, 200.0, 0.0, 0.5)
                month = st.selectbox(
                    "Month",
                    list(range(1, 13)),
                    format_func=lambda m: pd.Timestamp(2024, m, 1).strftime("%B"),
                    index=6,
                )
                day = st.slider("Day of month", 1, 31, 15)
                year = st.number_input("Year", 1940, 2035, 2026, 1)
                model_choice = st.radio("Model", ["Random Forest", "Linear Regression"], horizontal=True)
                submitted = st.form_submit_button("\u2600\uFE0F Predict Maximum Temperature")

        with right:
            if submitted:
                mdl = results[model_choice]["model"]
                X_new = pd.DataFrame(
                    [[min_temp, precip, year, month, day]], columns=FEATURES
                )
                pred = mdl.predict(X_new)[0]

                icon = "\u2600\uFE0F" if pred >= 28 else ("\u26c5" if pred >= 18 else "\u2744\uFE0F")
                drops = "".join(
                    f'<div class="drop" style="left:{i*8}%; animation-delay:{i*0.1}s;"></div>'
                    for i in range(12)
                ) if precip > 0 else ""

                st.markdown(
                    f"""
                    <div class="result-card">
                        <div style="font-size:2.4rem;">{icon}</div>
                        <div class="temp">{pred:.1f}\u00b0C</div>
                        <div>Predicted Maximum Temperature</div>
                    </div>
                    <div class="rain">{drops}</div>
                    """,
                    unsafe_allow_html=True,
                )
                st.caption(
                    f"Model used: **{model_choice}**  •  "
                    f"R\u00b2 on test set: {results[model_choice]['R2']:.3f}  •  "
                    f"MAE: {results[model_choice]['MAE']:.2f}\u00b0C"
                )
            else:
                st.markdown(
                    '<div class="glass" style="text-align:center;">'
                    "Fill in the conditions on the left and press <b>Predict</b>."
                    "</div>",
                    unsafe_allow_html=True,
                )

# ---------------- ABOUT ----------------
with tab_about:
    st.subheader("About this project")
    st.markdown(
        "**WeatherCast AI** turns a data-analysis notebook into a deployed, "
        "interactive machine-learning application.\n\n"
        "**Pipeline:** data cleaning \u2192 feature engineering \u2192 model training "
        "\u2192 evaluation \u2192 deployment.\n\n"
        "**Tech stack**"
    )
    for badge in ["Python", "Pandas", "NumPy", "Scikit-learn", "Plotly", "Streamlit"]:
        st.markdown(f'<span class="badge">{badge}</span>', unsafe_allow_html=True)
    st.write("")
    st.markdown(
        "**Checklist**\n"
        "- [x] Data preprocessing\n"
        "- [x] Exploratory data analysis\n"
        "- [x] Feature engineering (leakage-safe: `MeanTemp` excluded)\n"
        "- [x] Linear Regression\n"
        "- [x] Random Forest Regression\n"
        "- [x] MAE / RMSE / R\u00b2 evaluation\n"
        "- [x] Model comparison\n"
        "- [x] Interactive prediction\n"
        "- [x] Deployable web app\n"
    )
