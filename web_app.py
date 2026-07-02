import streamlit as st
import pandas as pd
import joblib
from inference import predict_credit_score

# Load model & preprocessor
model = joblib.load("best_model.pkl")
preprocessor = joblib.load("preprocessor.pkl")

st.set_page_config(
    page_title="Credit Score Prediction",
    page_icon="💳"
)

st.title("💳 Credit Score Classification")
st.write("Predict customer credit score category")

# ======================
# Input Features
# ======================

age = st.number_input(
    "Age",
    min_value=14,
    max_value=100,
    value=25
)

annual_income = st.number_input(
    "Annual Income",
    min_value=0.0,
    value=50000.0
)

monthly_salary = st.number_input(
    "Monthly Inhand Salary",
    min_value=0.0,
    value=4000.0
)

num_bank_accounts = st.number_input(
    "Number of Bank Accounts",
    min_value=0,
    value=3
)

num_credit_card = st.number_input(
    "Number of Credit Cards",
    min_value=0,
    value=2
)

interest_rate = st.number_input(
    "Interest Rate",
    min_value=0.0,
    value=10.0
)

num_of_loan = st.number_input(
    "Number of Loans",
    min_value=0,
    value=1
)

delay_from_due_date = st.number_input(
    "Delay From Due Date",
    min_value=0,
    value=5
)

occupation = st.selectbox(
    "Occupation",
    [
        "Scientist",
        "Teacher",
        "Engineer",
        "Entrepreneur",
        "Developer",
        "Lawyer",
        "Media_Manager",
        "Mechanic",
        "Doctor",
        "Journalist",
        "Manager",
        "Musician",
        "Writer",
        "Architect"
    ]
)

credit_mix = st.selectbox(
    "Credit Mix",
    [
        "Bad",
        "Standard",
        "Good"
    ]
)

payment_min = st.selectbox(
    "Payment of Minimum Amount",
    [
        "Yes",
        "No"
    ]
)

payment_behaviour = st.selectbox(
    "Payment Behaviour",
    [
        "High_spent_Small_value_payments",
        "High_spent_Medium_value_payments",
        "High_spent_Large_value_payments",
        "Low_spent_Small_value_payments",
        "Low_spent_Medium_value_payments",
        "Low_spent_Large_value_payments"
    ]
)

# ======================
# Prediction
# ======================

if st.button("Predict"):

    data = pd.DataFrame({
        "Age": [age],
        "Annual_Income": [annual_income],
        "Monthly_Inhand_Salary": [monthly_salary],
        "Num_Bank_Accounts": [num_bank_accounts],
        "Num_Credit_Card": [num_credit_card],
        "Interest_Rate": [interest_rate],
        "Num_of_Loan": [num_of_loan],
        "Delay_from_due_date": [delay_from_due_date],
        "Occupation": [occupation],
        "Credit_Mix": [credit_mix],
        "Payment_of_Min_Amount": [payment_min],
        "Payment_Behaviour": [payment_behaviour]
    })

    try:

        prediction = predict_credit_score(data)

        label_map = {
            0: "Poor",
            1: "Standard",
            2: "Good"
        }

        st.success(
            f"Predicted Credit Score: {label_map[prediction]}"
        )

    except Exception as e:
        st.error(f"Prediction Error: {e}")