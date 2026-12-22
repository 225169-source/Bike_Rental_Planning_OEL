"""Streamlit website for hourly bicycle rental planning."""
from pathlib import Path

import pandas as pd
import streamlit as st
from joblib import load

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "models.joblib"

st.set_page_config(page_title="Bike Rental Planner", page_icon="🚲", layout="centered")
st.title("Bike Rental Planner")
st.write("Estimate hourly bike rentals and check whether demand may reach the 100-bike planning cutoff.")
st.info("Classroom project using historical data. This estimate is not a live forecast or a guarantee of demand.")

@st.cache_resource
def load_models():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model file not found. Run `python train_model.py` first.")
    return load(MODEL_PATH)

try:
    bundle = load_models()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

with st.form("rental_inputs"):
    st.subheader("Hourly planning inputs")
    col1, col2 = st.columns(2)
    with col1:
        hour = st.slider("Hour of day", 0, 23, 8, help="0 = midnight, 23 = 11 p.m.")
        weekday = st.selectbox("Weekday", list(range(7)), index=2, format_func=lambda x: ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"][x])
        holiday = st.checkbox("Holiday")
        workingday = int(not holiday and weekday not in (0, 6))
        st.caption("Working day is set automatically from the selected weekday and holiday flag.")
        season = st.selectbox("Season", [1, 2, 3, 4], index=1, format_func=lambda x: {1:"Spring", 2:"Summer", 3:"Fall", 4:"Winter"}[x])
        weather = st.selectbox("Weather category", [1, 2, 3, 4], index=0, format_func=lambda x: {1:"Clear or partly cloudy", 2:"Mist or cloudy", 3:"Light rain or snow", 4:"Heavy rain or snow"}[x])
    with col2:
        month = st.selectbox("Month", list(range(1, 13)), index=5, format_func=lambda x: ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"][x-1])
        year = st.selectbox("Year", [2011, 2012], index=1)
        temp_c = st.number_input("Temperature (°C)", min_value=-8.0, max_value=39.0, value=20.0, step=1.0)
        humidity_pct = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=60.0, step=1.0)
        wind_source = st.number_input("Wind speed (source scale, 0–67)", min_value=0.0, max_value=67.0, value=10.0, step=1.0)
    submitted = st.form_submit_button("Predict rentals and check alert", type="primary")

if submitted:
    row = pd.DataFrame([{
        "season": season,
        "yr": year - 2011,
        "mnth": month,
        "hr": hour,
        "holiday": int(holiday),
        "weekday": weekday,
        "workingday": int(workingday),
        "weathersit": weather,
        # UCI source encodes these measurements on normalized scales.
        "temp": (temp_c + 8.0) / (39.0 + 8.0),
        "hum": humidity_pct / 100.0,
        "windspeed": wind_source / 67.0,
    }], columns=bundle["feature_columns"])
    estimate = max(0.0, float(bundle["regression_pipeline"].predict(row)[0]))
    label = int(bundle["classifier_pipeline"].predict(row)[0])
    st.divider()
    st.subheader("Planning result")
    st.metric("Estimated rentals in this hour", f"{estimate:.1f} bikes")
    if label == 1:
        st.warning("High-demand alert: the classifier predicts 100 or more rentals. Review whether extra bicycles should be arranged.")
    else:
        st.success("No high-demand alert: the classifier predicts demand below 100 rentals.")
    if (estimate >= bundle["cutoff"]) != bool(label):
        st.warning("The regression estimate and classifier alert differ. They are separate models trained for different objectives; verify the situation before acting.")
    st.caption(f"Regression: {bundle['regression_model_name']} | Alert classifier: {bundle['classifier_model_name']} | Cutoff: {bundle['cutoff']} rentals/hour")
    st.caption("Limitation: models use historical records from 2011–2012 and a limited feature set. Check current local conditions and available bikes before making a decision.")
