
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report

# 1. Generate synthetic customer data
np.random.seed(42)

n = 3000

df = pd.DataFrame({
    "age": np.random.randint(18, 80, n),
    "tenure": np.random.randint(0, 121, n),
    "monthly_charges": np.random.randint(500, 10001, n),
    "support_calls": np.random.randint(0, 16, n),
    "contract": np.random.choice(
        ["Monthly", "Yearly", "Two Year"], n
    )
})

# 2. Generate a synthetic churn target
logit = (
    -2.0
    + 0.025 * df["support_calls"]
    - 0.025 * df["tenure"]
    + 0.0002 * df["monthly_charges"]
    + 0.8 * (df["contract"] == "Monthly")
    - 0.5 * (df["contract"] == "Two Year")
)

probability = 1 / (1 + np.exp(-logit))

df["churn"] = np.random.binomial(1, probability)

X = df.drop(columns=["churn"])
y = df["churn"]

# 3. Separate numerical and categorical features
numerical_features = [
    "age",
    "tenure",
    "monthly_charges",
    "support_calls"
]

categorical_features = ["contract"]

# 4. Preprocessing
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])

# 5. Complete ML pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ))
])

# 6. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 7. Train
pipeline.fit(X_train, y_train)

# 8. Evaluate
predictions = pipeline.predict(X_test)
probabilities = pipeline.predict_proba(X_test)[:, 1]

print("ROC-AUC:", roc_auc_score(y_test, probabilities))
print(classification_report(y_test, predictions))

# 9. Save complete pipeline
os.makedirs("models", exist_ok=True)

joblib.dump(
    pipeline,
    "models/churn_model.joblib"
)

print("Model saved successfully!")
