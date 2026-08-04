import streamlit as st
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model


# ---------------------------
# Load model and preprocessing
# ---------------------------

model = load_model("customer_churn_ann.keras")

scaler = joblib.load("scaler.pkl")

gender_encoder = joblib.load("gender_encoder.pkl")


# ---------------------------
# Streamlit UI
# ---------------------------

st.title("📊 Customer Churn Prediction using ANN")

st.write(
    "Enter customer details to predict whether the customer is likely to churn."
)


# Inputs

credit_score = st.number_input(
    "Credit Score",
    min_value=300,
    max_value=900,
    value=650
)

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

age = st.number_input(
    "Age",
    min_value=18,
    max_value=100,
    value=35
)

tenure = st.number_input(
    "Tenure",
    min_value=0,
    max_value=10,
    value=3
)

balance = st.number_input(
    "Balance",
    min_value=0.0,
    value=50000.0
)

num_products = st.number_input(
    "Number of Products",
    min_value=1,
    max_value=4,
    value=1
)

salary = st.number_input(
    "Estimated Salary",
    min_value=0.0,
    value=60000.0
)


geography = st.selectbox(
    "Geography",
    ["France", "Germany", "Spain"]
)


# ---------------------------
# Prediction
# ---------------------------

if st.button("Predict Churn"):


    # Encode Gender
    gender_encoded = gender_encoder.transform([gender])[0]


    # One hot encode Geography
    geography_germany = 1 if geography == "Germany" else 0
    geography_spain = 1 if geography == "Spain" else 0


    # Create dataframe with same training columns

    input_data = pd.DataFrame(
        [[
            credit_score,
            gender_encoded,
            age,
            tenure,
            balance,
            num_products,
            salary,
            geography_germany,
            geography_spain
        ]],
        columns=[
            "CreditScore",
            "Gender",
            "Age",
            "Tenure",
            "Balance",
            "NumOfProducts",
            "EstimatedSalary",
            "Geography_Germany",
            "Geography_Spain"
        ]
    )


    # Scaling

    input_scaled = scaler.transform(input_data)


    # Prediction

    prediction = model.predict(input_scaled)


    probability = prediction[0][0]


    if probability > 0.5:

        st.error(
            f"⚠️ Customer is likely to churn\n\nProbability: {probability:.2%}"
        )

    else:

        st.success(
            f"✅ Customer is not likely to churn\n\nProbability: {probability:.2%}"
        )