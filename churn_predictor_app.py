# churn_predictor_app.py

import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ---------------------------- #
# Load saved models and scaler
# ---------------------------- #
@st.cache_resource
def load_model(name):
    with open(name, 'rb') as f:
        return joblib.load(f)
    
feature_names = load_model("feature_names.pkl")

scaler = load_model("scaler.pkl")
dt_model = load_model("dt_model.pkl")
gb_model = load_model("gb_model.pkl")
xgb_model = load_model("xgb_model.pkl")

# ---------------------------- #
# Sidebar model selector
# ---------------------------- #
model_choice = st.sidebar.selectbox(
    "Select Model", ["Decision Tree", "Gradient Boosting", "XGBoost"]
    )

model_map = {
    "Decision Tree": dt_model,
    "Gradient Boosting": gb_model,
    "XGBoost": xgb_model
}

st.title("📞 Customer Churn Prediction App")
st.write("Enter customer details below to predict churn.")

# ---------------------------- #
# Input form for user data
# ---------------------------- #

with st.form(key=f"churn_form_{model_choice.replace(' ', '_').lower()}"):
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.selectbox("Partner", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    phone_service = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
    device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment_method = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
        )
    monthly_charges = st.number_input("Monthly Charges", min_value=0.0, step=1.0)
    total_charges = st.number_input("Total Charges", min_value=0.0, step=1.0)
    submit = st.form_submit_button("Predict Churn")


# ---------------------------- #
# Preprocess input for prediction
# ---------------------------- #
if submit:
    # 🧩 Step 1: Create base DataFrame (raw features)
    raw_input = pd.DataFrame(
        [
            {
                "gender": gender,
                "SeniorCitizen": 1 if senior == "Yes" else 0,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone_service,
                "MultipleLines": multiple_lines,
                "InternetService": internet_service,
                "OnlineSecurity": online_security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device_protection,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless,
                "PaymentMethod": payment_method,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
            }
        ]
    )

    # 🧩 Step 2: Apply same preprocessing as training (get_dummies)
    input_df = pd.get_dummies(raw_input, drop_first=True)

    # 🧩 Step 3: Align columns exactly with training data
    input_df = input_df.reindex(columns=feature_names, fill_value=0)

    # 🧩 Step 4: Scale input
    scaled_input = scaler.transform(input_df)

    # 🧩 Step 5: Predict
    selected_model = model_map[model_choice]
    prediction = selected_model.predict(scaled_input)[0]

    # 🧩 Step 6: Display result
    st.subheader("🔍 Prediction Result")
    st.write(f"Using **{model_choice}**, the predicted churn is:")
    st.success("Customer is likely to **CHURN** ❌" if prediction == 1 else "Customer is likely to **STAY** ✅")
