import streamlit as st
import pandas as pd
import joblib

# Page configuration (must be the first Streamlit command)
st.set_page_config(
    page_title="LPG Gas Prediction",
    page_icon="🔥",
    layout="wide"
)

# Load the trained model
try:
    model = joblib.load("linear_model.pkl")
except FileNotFoundError:
    st.error(
        "Model file not found. Upload your trained model as "
        "'model.pkl' to the same GitHub repository as Lpgapp.py."
    )
    st.stop()
except Exception as e:
    st.error(f"Could not load model.pkl: {e}")
    st.stop()

# Header
st.title("🔥 LPG Gas Remaining Days Prediction")
st.subheader("Machine Learning - Linear Regression")
st.write(
    "Estimate how many days your LPG cylinder may last "
    "based on the details entered below."
)

st.divider()

# Sidebar
st.sidebar.header("Project Information")
st.sidebar.info(
    "LPG Gas Remaining Days Prediction using Machine Learning."
)

# Input section
st.header("Enter LPG Cylinder Details")

col1, col2 = st.columns(2)

with col1:
    cylinder_capacity = st.number_input(
        "Cylinder Capacity (KG)",
        min_value=1.0,
        value=14.2,
        step=0.1
    )

    gas_remaining = st.number_input(
        "Remaining Gas (KG)",
        min_value=0.0,
        value=5.0,
        step=0.1
    )

    daily_consumption = st.number_input(
        "Daily Gas Consumption (KG)",
        min_value=0.01,
        value=0.4,
        step=0.01
    )

    burners_used = st.number_input(
        "Number of Burners Used",
        min_value=1,
        max_value=10,
        value=2,
        step=1
    )

with col2:
    family_members = st.number_input(
        "Number of Family Members",
        min_value=1,
        value=4,
        step=1
    )

    daily_cooking_hours = st.number_input(
        "Daily Cooking Hours",
        min_value=0.0,
        max_value=24.0,
        value=3.0,
        step=0.5
    )

    meals_per_day = st.number_input(
        "Cooking Sessions / Meals Per Day",
        min_value=0,
        max_value=20,
        value=3,
        step=1
    )

st.divider()

# Predict
if st.button("🔥 Predict Remaining Days", type="primary"):
    if gas_remaining > cylinder_capacity:
        st.error("Remaining gas cannot exceed cylinder capacity.")
    elif daily_consumption <= 0:
        st.error("Daily gas consumption must be greater than zero.")
    elif daily_cooking_hours <= 0:
        st.error("Daily cooking hours must be greater than zero.")
    elif meals_per_day <= 0:
        st.error("Cooking sessions / meals per day must be greater than zero.")
    else:
        # Provide values under common training-column names.
        # The app then selects the exact columns and order used during model training.
        available_values = {
            "cylinder_capacity_kg": cylinder_capacity,
            "cylinder_capacity": cylinder_capacity,
            "gas_remaining": gas_remaining,
            "gas_remaining_kg": gas_remaining,
            "daily_consumption": daily_consumption,
            "daily_consumption_kg": daily_consumption,
            "burners_used": burners_used,
            "Family_Members": family_members,
            "family_members": family_members,
            "daily_cooking_hours": daily_cooking_hours,
            "daily_usage_hours": daily_cooking_hours,
            "meals_per_day": meals_per_day,
            "usage_frequency": meals_per_day,
        }

        try:
            expected_features = getattr(model, "feature_names_in_", None)

            if expected_features is None:
                st.error(
                    "This model does not contain training feature names. "
                    "Please share the model-training code so the input columns "
                    "and their order can be matched safely."
                )
            else:
                missing_features = [
                    feature for feature in expected_features
                    if feature not in available_values
                ]

                if missing_features:
                    st.error(
                        "The app does not have input values for these model "
                        f"features: {missing_features}. Please check the "
                        "feature columns used while training the model."
                    )
                else:
                    input_data = pd.DataFrame(
                        [[available_values[feature] for feature in expected_features]],
                        columns=list(expected_features)
                    )

                    prediction = float(model.predict(input_data)[0])

                    if prediction < 0:
                        st.warning(
                            "The model predicted a negative number of days. "
                            "Please check the input values and training data."
                        )
                    else:
                        st.success("Prediction completed!")
                        st.metric(
                            "Predicted Remaining Days",
                            f"{prediction:.2f} Days"
                        )
                        st.progress(min(max(prediction / 30, 0.0), 1.0))
                        st.info(
                            f"Your LPG cylinder is estimated to last "
                            f"approximately {prediction:.0f} more days."
                        )

        except Exception as e:
            st.error(f"Prediction error: {e}")

st.divider()
st.caption(
    "Developed with Python | Pandas | Scikit-learn | Streamlit"
)
