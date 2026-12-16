import os
import time

import joblib
import pandas as pd
import streamlit as st
from prometheus_client import start_http_server

from src.monitoring.metrics import DriftDetector, NullMonitor, PrometheusMonitor

# Where training saved its files. Override with the MODEL_DIR environment variable.
MODEL_DIR = os.getenv("MODEL_DIR", "artifacts/models")
# The Helm chart sets METRICS_PORT when monitoring is enabled. 0 means monitoring is off.
METRICS_PORT = int(os.getenv("METRICS_PORT", "0"))

st.set_page_config(page_title="Loan Status Prediction", page_icon="🏦", layout="centered")


@st.cache_resource
def load_artifacts():
    """Load once per process instead of on every click."""
    preprocessor = joblib.load(os.path.join(MODEL_DIR, "preprocessor.joblib"))
    model = joblib.load(os.path.join(MODEL_DIR, "loan_model.joblib"))
    return preprocessor, model


@st.cache_resource
def get_monitor():
    """Created once per process. Streamlit re-runs this script on every click, and the
    metrics server must only start once."""
    if not METRICS_PORT:
        return NullMonitor()
    stats_path = os.path.join(MODEL_DIR, "reference_stats.json")
    detector = DriftDetector.load(stats_path) if os.path.exists(stats_path) else None
    monitor = PrometheusMonitor(
        outcome_labels={1: "approved", 0: "rejected"},
        drift_detector=detector,
    )
    start_http_server(METRICS_PORT, registry=monitor.registry)   # serves /metrics on this port
    return monitor


preprocessor, model = load_artifacts()
monitor = get_monitor()

st.title("🏦 Loan Status Prediction App")
st.write("Enter applicant details below to predict whether a loan will be approved.")

# ==================================================
# USER INPUTS (values must look like the training data)
# ==================================================
gender = st.selectbox("Gender", ["Male", "Female"])
married = st.selectbox("Married", ["Yes", "No"])
education = st.selectbox("Education", ["Graduate", "Not Graduate"])
self_employed = st.selectbox("Self Employed", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])      # text, like the training data
applicant_income = st.number_input("Applicant Income", min_value=0, value=5000, step=500)
coapplicant_income = st.number_input("Coapplicant Income", min_value=0, value=0, step=500)
loan_amount = st.number_input("Loan Amount (in thousands)", min_value=1, value=130)
loan_term = st.number_input("Loan Amount Term (months)", min_value=1, value=360)
credit_history = st.selectbox("Credit History", [1, 0])
property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

# ==================================================
# PREDICT
# ==================================================
if st.button("Predict Loan Status"):
    applicant = pd.DataFrame({
        "Gender": [gender],
        "Married": [married],
        "Dependents": [dependents],
        "Education": [education],
        "Self_Employed": [self_employed],
        "ApplicantIncome": [applicant_income],
        "CoapplicantIncome": [coapplicant_income],
        "LoanAmount": [loan_amount],
        "Loan_Amount_Term": [loan_term],
        "Credit_History": [credit_history],
        "Property_Area": [property_area],
    })

    started = time.perf_counter()
    try:
        features = preprocessor.transform(applicant)       # the SAME preprocessing as training
        prediction = model.predict(features)[0]
    except Exception as error:
        monitor.record_error(type(error).__name__)
        raise
    monitor.record_prediction(
        prediction,
        time.perf_counter() - started,
        features=applicant.iloc[0].to_dict(),              # kept in memory only; just aggregates are exported
    )

    if prediction == 1:
        st.success("✅ Loan Approved")
    else:
        st.error("❌ Loan Rejected")