import streamlit as st
import joblib
import pandas as pd

import os

if not os.path.exists("model.pkl"):
    st.error("model.pkl not found. Please run train_model.py first.")
    st.stop()

model = joblib.load("model.pkl")

st.title("Medical Insurance Cost Prediction")

age = st.number_input("Age", min_value=18, max_value=100, value=25)

sex = st.selectbox("Sex", ["male", "female"])
bmi = st.number_input("BMI", value=25.0)
children = st.number_input("Children", min_value=0, max_value=10, value=0)
smoker = st.selectbox("Smoker", ["yes", "no"])
region = st.selectbox(
    "Region",
    ["southwest", "southeast", "northwest", "northeast"]
)

# Manual encoding
sex = 1 if sex == "male" else 0
smoker = 1 if smoker == "yes" else 0

region_dict = {
    "southwest": 3,
    "southeast": 2,
    "northwest": 1,
    "northeast": 0
}
region = region_dict[region]

if st.button("Predict Insurance Cost"):
    data = pd.DataFrame(
        [[age, sex, bmi, children, smoker, region]],
        columns=["age", "sex", "bmi", "children", "smoker", "region"]
    )

    prediction = model.predict(data)

    st.success(f"Predicted Insurance Charges: ${prediction[0]:,.2f}")