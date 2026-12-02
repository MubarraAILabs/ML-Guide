from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# -----------------------------------
# 1. Project paths and random seed
# -----------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

ARTIFACT_DIR = ROOT_DIR / "artifacts"
DATA_DIR = ROOT_DIR / "data"

ARTIFACT_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

rng = np.random.default_rng(42)


# -----------------------------------
# 2. Generate synthetic customer data
# -----------------------------------

N_CUSTOMERS = 5000

age = rng.integers(18, 81, N_CUSTOMERS)

tenure = rng.integers(0, 121, N_CUSTOMERS)

monthly_charges = rng.integers(
    500, 10001, N_CUSTOMERS
)

support_calls = rng.integers(0, 16, N_CUSTOMERS)

contract = rng.choice(
    ["Monthly", "Quarterly", "Annual"],
    size=N_CUSTOMERS,
    p=[0.50, 0.20, 0.30]
)

# -----------------------------------
# 3. Business-style churn probability
# -----------------------------------

# Monthly contracts have higher churn risk.
contract_effect = np.select(
    [
        contract == "Monthly",
        contract == "Quarterly",
        contract == "Annual"
    ],
    [0.9, 0.3, -0.7]
)

# More support calls indicate possible dissatisfaction.
support_effect = 0.22 * support_calls

# Higher charges can increase churn risk.
charges_effect = (
    0.35 * (monthly_charges - 5000) / 2500
)

# Longer-tenure customers tend to be more loyal.
tenure_effect = -1.1 * (tenure / 120)

# A small age-related effect.
age_effect = 0.15 * (age - 40) / 20

# Combine the effects.
log_odds = (
    -2.0
    + contract_effect
    + support_effect
    + charges_effect
    + tenure_effect
    + age_effect
)

# Convert log-odds into probabilities.
churn_probability = 1 / (1 + np.exp(-log_odds))

# Add randomness: each customer either churns or stays.
churn = rng.binomial(
    n=1,
    p=churn_probability
)

# -----------------------------------
# 4. Create the DataFrame
# -----------------------------------

df = pd.DataFrame({
    "age": age,
    "tenure": tenure,
    "monthly_charges": monthly_charges,
    "support_calls": support_calls,
    "contract": contract,
    "churn": churn
})

# Save generated dataset for inspection.
df.to_csv(DATA_DIR / "customer_churn.csv", index=False)

print("\nDataset preview:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nChurn distribution:")
print(df["churn"].value_counts())

print("\nChurn percentage:")
print((df["churn"].mean() * 100).round(2), "%")


# -----------------------------------
# 5. Separate features and target
# -----------------------------------

X = df.drop(columns=["churn"])
y = df["churn"]

numeric_features = [
    "age",
    "tenure",
    "monthly_charges",
    "support_calls"
]

categorical_features = ["contract"]


# -----------------------------------
# 6. Preprocessing pipelines
# -----------------------------------

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])


# -----------------------------------
# 7. Complete ML pipeline
# -----------------------------------

model_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])


# -----------------------------------
# 8. Train-test split
# -----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# -----------------------------------
# 9. Train the model
# -----------------------------------

model_pipeline.fit(X_train, y_train)


# -----------------------------------
# 10. Evaluate the model
# -----------------------------------

y_pred = model_pipeline.predict(X_test)

y_prob = model_pipeline.predict_proba(X_test)[:, 1]

print("\nModel Evaluation")
print("-------------------------")

print("Accuracy:", round(
    accuracy_score(y_test, y_pred), 4
))

print("ROC-AUC:", round(
    roc_auc_score(y_test, y_prob), 4
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# -----------------------------------
# 11. Save complete pipeline
# -----------------------------------

model_path = ARTIFACT_DIR / "customer_churn_pipeline.joblib"

joblib.dump(model_pipeline, model_path)

print("\nModel saved successfully:")
print(model_path)