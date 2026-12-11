import os

import joblib
import pandas as pd
import streamlit as st

# Where training saved its files. Override with the MODEL_DIR environment variable.
MODEL_DIR = os.getenv("MODEL_DIR", "artifacts/models")

st.set_page_config(page_title="Loan Status Prediction", page_icon="🏦", layout="centered")


@st.cache_resource
def load_artifacts():
    """Load once per process instead of on every click."""
    preprocessor = joblib.load(os.path.join(MODEL_DIR, "preprocessor.joblib"))
    model = joblib.load(os.path.join(MODEL_DIR, "loan_model.joblib"))
    return preprocessor, model


preprocessor, model = load_artifacts()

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

    features = preprocessor.transform(applicant)       # the SAME preprocessing as training
    prediction = model.predict(features)[0]

    if prediction == 1:
        st.success("✅ Loan Approved")
    else:
        st.error("❌ Loan Rejected")