import pandas as pd
import glob

files = glob.glob("data/*.csv")

print("CSV files found:", files)

data = pd.read_csv(files[0])

print("Dataset loaded successfully!")
print(data.head())
print("Dataset shape:", data.shape)
print("\nColumn names:")
print(data.columns.tolist())

print("\nLoan Status values:")
print(data["loan_status"].value_counts())
# Keep only completed loan outcomes
model_data = data[data["loan_status"].isin(["Fully Paid", "Charged Off"])].copy()

# Create target column
model_data["default"] = model_data["loan_status"].map({
    "Fully Paid": 0,
    "Charged Off": 1
})

print("\nModel dataset shape:", model_data.shape)
print("\nDefault distribution:")
print(model_data["default"].value_counts())
# Check important columns
important_columns = [
    "loan_amnt",
    "annual_inc",
    "dti",
    "revol_util",
    "open_acc",
    "total_acc"
]

print("\nImportant columns available:")
for col in important_columns:
    if col in model_data.columns:
        print(col, "-> Available")
    else:
        print(col, "-> Not Available")

# Check missing values
print("\nMissing values:")
print(model_data[important_columns].isnull().sum())
# Clean important numeric columns
for col in important_columns:
    if col in model_data.columns:
        model_data[col] = pd.to_numeric(model_data[col], errors="coerce")
        model_data[col] = model_data[col].fillna(model_data[col].median())

print("\nMissing values after cleaning:")
print(model_data[important_columns].isnull().sum())
# Feature Engineering

model_data["dti_ratio"] = model_data["dti"]

model_data["credit_utilization"] = model_data["revol_util"]

model_data["credit_history_length"] = model_data["total_acc"]

print("\nNew features created:")
print(model_data[[
    "dti_ratio",
    "credit_utilization",
    "credit_history_length"
]].head())
# Prepare data for Machine Learning

features = [
    "loan_amnt",
    "annual_inc",
    "dti_ratio",
    "credit_utilization",
    "open_acc",
    "total_acc",
    "credit_history_length"
]

X = model_data[features]
y = model_data["default"]

print("\nFeatures (X) shape:", X.shape)
print("Target (y) shape:", y.shape)

print("\nFeatures used for model:")
print(features)
# Split data into training and testing sets

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)
print("Training target shape:", y_train.shape)
print("Testing target shape:", y_test.shape)
# Train Random Forest Model

from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("\nRandom Forest model trained successfully!")
# Model Evaluation

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_prob)

print("\nModel Evaluation:")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
print("ROC-AUC:", roc_auc)
# SHAP Explanation

import shap

explainer = shap.TreeExplainer(model)

X_sample = X_test.iloc[:100]

shap_values = explainer.shap_values(X_sample)

print("\nSHAP explanation created successfully!")
print("SHAP sample shape:", X_sample.shape)
# SHAP Feature Importance

shap.summary_plot(
    shap_values,
    X_sample,
    show=False
)

import matplotlib.pyplot as plt

plt.tight_layout()
plt.savefig("shap_summary.png")
plt.close()

print("\nSHAP summary plot saved as shap_summary.png")
# Save trained model

import joblib

joblib.dump(model, "models/credit_default_model.pkl")

print("\nModel saved successfully!")
# Testing - Sample Predictions

print("\n--- Testing CreditSight Model ---")

# Test 1
test_input_1 = pd.DataFrame([[
    10000,
    50000,
    15,
    30,
    5,
    10,
    10
]], columns=features)

prediction_1 = model.predict(test_input_1)[0]
probability_1 = model.predict_proba(test_input_1)[0][1]

print("\nTest Case 1")
print("Prediction:", prediction_1)
print("Default Probability:", round(probability_1 * 100, 2), "%")

# Test 2
test_input_2 = pd.DataFrame([[
    25000,
    30000,
    35,
    80,
    3,
    8,
    5
]], columns=features)

prediction_2 = model.predict(test_input_2)[0]
probability_2 = model.predict_proba(test_input_2)[0][1]

print("\nTest Case 2")
print("Prediction:", prediction_2)
print("Default Probability:", round(probability_2 * 100, 2), "%")

print("\nTesting completed successfully!")

