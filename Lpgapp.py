
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load trained model
model = joblib.load("linear_model.pkl")

# Page configuration
st.set_page_config(
    page_title="LPG Gas Prediction",
    page_icon="🔥",
    layout="wide"
)

# Header
st.title("🔥 LPG Gas Remaining Days Prediction")
st.subheader("Machine Learning - Linear Regression")

st.write(
    "Predict how many days your LPG cylinder "
    "will last based on gas consumption."
)

st.divider()

# Sidebar
st.sidebar.header("Project Information")
st.sidebar.info(
    "LPG Gas Remaining Days Prediction "
    "using Machine Learning."
)

# Input section
st.header("Enter LPG Cylinder Details")

col1, col2 = st.columns(2)

with col1:
    cylinder_capacity_kg = st.number_input(
        "cylinder_capacity_kg",
        min_value=1.0,
        value=14.2
    )

    gas_remaining = st.number_input(
        "Remaining Gas (KG)",
        min_value=0.0,
        value=5.0
    )

    daily_consumption = st.number_input(
        "Daily Gas Consumption (KG)",
        min_value=0.01,
        value=0.4
    )

with col2:
    family_members = st.number_input(
        "Number of Family Members",
        min_value=1,
        value=4,
        step=1
    )

    daily_usage_hours = st.number_input(
        "Daily Cooking Hours",
        min_value=0.0,
        value=3.0
    )

    usage_frequency = st.number_input(
        "Daily Cooking Sessions",
        min_value=0,
        value=3,
        step=1
    )
burners_used = st.number_input(
    "Number of Burners Used",
    min_value=1,
    max_value=10,
    value=2
)
st.divider()

# Prediction
if st.button("🔥 Predict Remaining Days",
             type="primary"):

    if gas_remaining > cylinder_capacity_kg:
        st.error("Remaining gas cannot exceed cylinder capacity.")

    elif daily_consumption <= 0:
        st.error("Daily consumption must be greater than zero.")

    else:
        input_data = pd.DataFrame([{
            "cylinder_capacity_kg": cylinder_capacity_kg,
            "burners_used": burners_used,
            "Family_Members": family_members,
            "daily_cooking_hours": daily_cooking_hours,
            "meals_per_day": meals_per_day
        }])

        try:
            prediction = model.predict(input_data)[0]

            if prediction < 0:
                st.warning(
                    "Model predicted a negative value. "
                    "Please check your input data and model."
                )
            else:
                st.success("Prediction Completed!")

                st.metric(
                    "Predicted Remaining Days",
                    f"{prediction:.2f} Days"
                )

                st.progress(
                    min(max(prediction / 30, 0.0), 1.0)
                )

                st.info(
                    f"Your LPG cylinder is estimated "
                    f"to last approximately "
                    f"{prediction:.0f} more days."
                )

        except Exception as e:
            st.error(f"Prediction Error: {e}")

st.divider()


st.caption(
    "Developed with Python | Pandas | Scikit-learn | Streamlit"
)
