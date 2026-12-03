import streamlit as st
import pandas as pd
import joblib
import shap

# Load trained model
model = joblib.load("models/credit_default_model.pkl")

# Page title
st.title("CreditSight - Loan Default Risk Predictor")
st.write("Enter the applicant's financial details below.")

# Input fields
loan_amnt = st.number_input(
    "Loan Amount",
    min_value=0.0,
    value=10000.0
)

annual_inc = st.number_input(
    "Annual Income",
    min_value=0.0,
    value=50000.0
)

dti_ratio = st.number_input(
    "Debt-to-Income Ratio",
    min_value=0.0,
    value=15.0
)

credit_utilization = st.number_input(
    "Credit Utilization",
    min_value=0.0,
    value=30.0
)

open_acc = st.number_input(
    "Open Accounts",
    min_value=0,
    value=5
)

total_acc = st.number_input(
    "Total Accounts",
    min_value=0,
    value=10
)

credit_history_length = st.number_input(
    "Credit History Length",
    min_value=0,
    value=10
)

# Prediction button
if st.button("Predict Default Risk"):

    # Create input data
    input_data = pd.DataFrame([[
        loan_amnt,
        annual_inc,
        dti_ratio,
        credit_utilization,
        open_acc,
        total_acc,
        credit_history_length
    ]], columns=[
        "loan_amnt",
        "annual_inc",
        "dti_ratio",
        "credit_utilization",
        "open_acc",
        "total_acc",
        "credit_history_length"
    ])

    # Prediction
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    # Display prediction
    if prediction == 1:
        st.error("Higher Default Risk")
    else:
        st.success("Lower Default Risk")

    st.write(
        "Default Probability:",
        round(probability * 100, 2),
        "%"
    )

    # SHAP explanation
    explainer = shap.TreeExplainer(model)
    shap_result = explainer(input_data)

    # Get SHAP values for Default class
    values = shap_result.values

    if values.ndim == 3:
        impact_values = values[0, :, 1]
    elif values.ndim == 2:
        impact_values = values[0, :]
    else:
        impact_values = values.flatten()

    # Create explanation table
    explanation_df = pd.DataFrame({
        "Feature": input_data.columns,
        "Impact": impact_values
    })

    explanation_df["Absolute Impact"] = (
        explanation_df["Impact"].abs()
    )

    explanation_df = explanation_df.sort_values(
        "Absolute Impact",
        ascending=False
    )

    st.subheader("Why did the model make this prediction?")

    st.dataframe(
        explanation_df[["Feature", "Impact"]],
        use_container_width=True
    )