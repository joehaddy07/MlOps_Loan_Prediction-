
"""
Loan Status Prediction Streamlit Application

Monitoring:
    - Prometheus prediction counter
    - Prometheus error counter
    - Prediction latency histogram
    - Recent approval rate gauge
    - Feature drift monitoring (when a DriftDetector is configured)
"""

import os
import time

import joblib
import pandas as pd
import streamlit as st

from prometheus_client import start_http_server
from src.monitoring.metrics import PrometheusMonitor


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_DIR = os.getenv("MODEL_DIR", "artifacts/models")

st.set_page_config(
    page_title="Loan Status Prediction",
    page_icon="🏦",
    layout="centered"
)


# ============================================================
# PROMETHEUS MONITORING
# ============================================================

@st.cache_resource
def initialize_monitor():
    """
    Create one Prometheus monitor and metrics server per process.

    Streamlit reruns the application after user interactions.
    cache_resource prevents starting another HTTP server
    on every rerun.
    """

    # Create the existing monitoring class
    monitor = PrometheusMonitor(
        outcome_labels={
            1: "approved",
            0: "rejected"
        }
    )

    # Read the metrics port supplied by Kubernetes
    metrics_port = os.getenv("METRICS_PORT")

    if metrics_port:

        port = int(metrics_port)

        # Expose the SAME registry owned by PrometheusMonitor
        start_http_server(
            port=port,
            addr="0.0.0.0",
            registry=monitor.registry
        )

        print(f"Prometheus metrics server started on port {port}")

    return monitor


# Initialize monitoring once
monitor = initialize_monitor()


# ============================================================
# LOAD MODEL AND PREPROCESSOR
# ============================================================

@st.cache_resource
def load_artifacts():
    """Load model artifacts once per application process."""

    preprocessor = joblib.load(
        os.path.join(MODEL_DIR, "preprocessor.joblib")
    )

    model = joblib.load(
        os.path.join(MODEL_DIR, "loan_model.joblib")
    )

    return preprocessor, model


preprocessor, model = load_artifacts()


# ============================================================
# STREAMLIT APPLICATION
# ============================================================

st.title("🏦 Loan Status Prediction App")

st.write(
    "Enter applicant details below to predict "
    "whether a loan will be approved."
)


# ============================================================
# USER INPUTS
# ============================================================

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

married = st.selectbox(
    "Married",
    ["Yes", "No"]
)

education = st.selectbox(
    "Education",
    ["Graduate", "Not Graduate"]
)

self_employed = st.selectbox(
    "Self Employed",
    ["Yes", "No"]
)

dependents = st.selectbox(
    "Dependents",
    ["0", "1", "2", "3+"]
)

applicant_income = st.number_input(
    "Applicant Income",
    min_value=0,
    value=5000,
    step=500
)

coapplicant_income = st.number_input(
    "Coapplicant Income",
    min_value=0,
    value=0,
    step=500
)

loan_amount = st.number_input(
    "Loan Amount (in thousands)",
    min_value=1,
    value=130
)

loan_term = st.number_input(
    "Loan Amount Term (months)",
    min_value=1,
    value=360
)

credit_history = st.selectbox(
    "Credit History",
    [1, 0]
)

property_area = st.selectbox(
    "Property Area",
    ["Urban", "Semiurban", "Rural"]
)


# ============================================================
# PREDICTION
# ============================================================

if st.button("Predict Loan Status"):

    try:

        # ----------------------------------------------------
        # CREATE APPLICANT DATAFRAME
        # ----------------------------------------------------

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
            "Property_Area": [property_area]
        })

        # ----------------------------------------------------
        # MEASURE PREDICTION LATENCY
        # ----------------------------------------------------

        start_time = time.perf_counter()

        # Use the SAME preprocessing as model training
        features = preprocessor.transform(applicant)

        prediction = model.predict(features)[0]

        latency = time.perf_counter() - start_time

        # ----------------------------------------------------
        # RECORD PROMETHEUS METRICS
        # ----------------------------------------------------

        monitor.record_prediction(
            prediction=prediction,
            latency_seconds=latency,
            features=applicant.iloc[0].to_dict()
        )

        # ----------------------------------------------------
        # DISPLAY PREDICTION
        # ----------------------------------------------------

        if prediction == 1:

            st.success("✅ Loan Approved")

        else:

            st.error("❌ Loan Rejected")

        st.caption(
            f"Prediction completed in {latency:.4f} seconds."
        )

    except Exception as error:

        # Record the error in Prometheus
        monitor.record_error(
            error_type=type(error).__name__
        )

        st.error(
            f"Prediction failed: {error}"
        )
