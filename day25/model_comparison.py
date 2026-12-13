
# ============================================================
# DAY 25: XGBOOST vs LIGHTGBM vs CATBOOST
# Complete customer churn model comparison
# ============================================================

import time
import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    f1_score,
    roc_auc_score,
    average_precision_score
)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")

RANDOM_STATE = 42

# ------------------------------------------------------------
# 1. CREATE SYNTHETIC CUSTOMER DATA
# ------------------------------------------------------------

rng = np.random.default_rng(RANDOM_STATE)

n = 5000

df = pd.DataFrame({
    "age": rng.integers(18, 81, n),
    "income": rng.integers(15000, 150001, n),
    "monthly_charges": rng.uniform(500, 10000, n).round(2),
    "tenure": rng.integers(0, 121, n),
    "support_calls": rng.integers(0, 16, n),
    "usage": rng.uniform(1, 100, n).round(2),
    "transactions": rng.integers(1, 101, n),
    "complaints": rng.integers(0, 11, n),
    "discount": rng.uniform(0, 50, n).round(2),
    "engagement": rng.uniform(0, 100, n).round(2),
    "payment_delay": rng.integers(0, 31, n),

    "city": rng.choice(
        ["Mumbai", "Delhi", "Bangalore", "Pune", "Chennai"],
        n
    ),

    "contract": rng.choice(
        ["Monthly", "Yearly", "Two Year"],
        n,
        p=[0.55, 0.30, 0.15]
    ),

    "payment_method": rng.choice(
        ["UPI", "Credit Card", "Debit Card", "Net Banking"],
        n
    )
})

# ------------------------------------------------------------
# 2. CREATE A SYNTHETIC CHURN TARGET
# ------------------------------------------------------------

# Higher support calls, complaints and payment delays
# increase the probability of churn.
#
# Longer tenure and engagement reduce churn probability.

logit = (
    -1.8
    + 0.12 * df["support_calls"]
    + 0.18 * df["complaints"]
    + 0.07 * df["payment_delay"]
    - 0.025 * df["tenure"]
    - 0.018 * df["engagement"]
    + 0.00012 * df["monthly_charges"]
    + 0.8 * (df["contract"] == "Monthly")
    - 0.7 * (df["contract"] == "Two Year")
    + 0.25 * (df["payment_method"] == "Net Banking")
)

churn_probability = 1 / (1 + np.exp(-logit))

df["churn"] = rng.binomial(
    1,
    churn_probability
)

print("\nDataset shape:", df.shape)

print("\nChurn distribution:")
print(df["churn"].value_counts())

print("\nChurn percentage:")
print(df["churn"].value_counts(normalize=True) * 100)


# ------------------------------------------------------------
# 3. SEPARATE FEATURES AND TARGET
# ------------------------------------------------------------

X = df.drop(columns=["churn"])
y = df["churn"]

numerical_features = [
    "age",
    "income",
    "monthly_charges",
    "tenure",
    "support_calls",
    "usage",
    "transactions",
    "complaints",
    "discount",
    "engagement",
    "payment_delay"
]

categorical_features = [
    "city",
    "contract",
    "payment_method"
]


# ------------------------------------------------------------
# 4. TRAIN / VALIDATION / TEST SPLIT
# ------------------------------------------------------------

# First: 80% development data, 20% test data.

X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

# Second: split development data into 75% train and 25% validation.
# Overall proportions: 60% train, 20% validation, 20% test.

X_train, X_val, y_train, y_val = train_test_split(
    X_dev,
    y_dev,
    test_size=0.25,
    random_state=RANDOM_STATE,
    stratify=y_dev
)

print("\nSplit sizes:")
print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)


# ------------------------------------------------------------
# 5. HANDLE CLASS IMBALANCE
# ------------------------------------------------------------

negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())

scale_pos_weight = negative_count / positive_count

print("\nNegative class:", negative_count)
print("Positive class:", positive_count)
print("Scale pos weight:", round(scale_pos_weight, 3))


# ------------------------------------------------------------
# 6. PREPROCESSING FOR XGBOOST AND LIGHTGBM
# ------------------------------------------------------------

# Numerical columns:
# Median imputation + standard scaling.
#
# Categorical columns:
# Most frequent imputation + one-hot encoding.

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_features),
    ("categorical", categorical_pipeline, categorical_features)
])


# ------------------------------------------------------------
# 7. DEFINE TWO HYPERPARAMETER CONFIGURATIONS PER MODEL
# ------------------------------------------------------------

xgb_configs = [
    {
        "n_estimators": 200,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8
    },
    {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.03,
        "subsample": 0.9,
        "colsample_bytree": 0.9
    }
]

lgbm_configs = [
    {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "num_leaves": 15,
        "max_depth": 6,
        "min_child_samples": 30
    },
    {
        "n_estimators": 300,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": 8,
        "min_child_samples": 20
    }
]

catboost_configs = [
    {
        "iterations": 200,
        "depth": 5,
        "learning_rate": 0.05,
        "l2_leaf_reg": 3
    },
    {
        "iterations": 300,
        "depth": 7,
        "learning_rate": 0.03,
        "l2_leaf_reg": 5
    }
]


# ------------------------------------------------------------
# 8. MODEL BUILDERS
# ------------------------------------------------------------

def build_xgb(params):

    classifier = XGBClassifier(
        **params,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", classifier)
    ])


def build_lgbm(params):

    classifier = LGBMClassifier(
        **params,
        objective="binary",
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        verbosity=-1,
        n_jobs=-1
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", classifier)
    ])


def build_catboost(params):

    return CatBoostClassifier(
        **params,
        loss_function="Logloss",
        eval_metric="F1",
        auto_class_weights="Balanced",
        random_seed=RANDOM_STATE,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1
    )


# ------------------------------------------------------------
# 9. VALIDATION-BASED HYPERPARAMETER SELECTION
# ------------------------------------------------------------

def select_best_model(model_name, configs, builder):

    best_model = None
    best_params = None
    best_f1 = -1

    print(f"\n{'=' * 60}")
    print(f"TUNING {model_name}")
    print(f"{'=' * 60}")

    for index, params in enumerate(configs, start=1):

        print(f"\nConfiguration {index}: {params}")

        candidate = builder(params)

        if model_name == "CatBoost":
            candidate.fit(
                X_train,
                y_train,
                cat_features=categorical_features
                    )
        else:
            candidate.fit(X_train, y_train)

        val_probabilities = candidate.predict_proba(X_val)[:, 1]

        val_predictions = (
            val_probabilities >= 0.5
        ).astype(int)

        score = f1_score(
            y_val,
            val_predictions,
            zero_division=0
        )

        print("Validation F1:", round(score, 4))

        if score > best_f1:
            best_f1 = score
            best_model = candidate
            best_params = params

    print(f"\nBest {model_name} parameters:")
    print(best_params)

    print("Best validation F1:", round(best_f1, 4))

    return best_params


best_xgb_params = select_best_model(
    "XGBoost",
    xgb_configs,
    build_xgb
)

best_lgbm_params = select_best_model(
    "LightGBM",
    lgbm_configs,
    build_lgbm
)

best_catboost_params = select_best_model(
    "CatBoost",
    catboost_configs,
    build_catboost
)


# ------------------------------------------------------------
# 10. COMBINE TRAIN AND VALIDATION DATA
# ------------------------------------------------------------

# After selecting hyperparameters, refit each model
# on all development data before final test evaluation.

X_train_final = pd.concat(
    [X_train, X_val],
    axis=0
)

y_train_final = pd.concat(
    [y_train, y_val],
    axis=0
)


# ------------------------------------------------------------
# 11. FINAL EVALUATION FUNCTION
# ------------------------------------------------------------

def evaluate_model(model_name, model):

    print(f"\nTraining final {model_name} model...")

    start_time = time.perf_counter()

    if model_name == "CatBoost":

        model.fit(
        X_train_final,
        y_train_final,
        cat_features=categorical_features
        )

    else:

        model.fit(
        X_train_final,
        y_train_final
    )

    training_time = time.perf_counter() - start_time

    # Predict test probabilities
    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (probabilities >= 0.5).astype(int)

    # Classification metrics
    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        probabilities
    )

    pr_auc = average_precision_score(
        y_test,
        probabilities
    )

    # Prediction latency:
    # Warm up once, then time repeated batch predictions.

    model.predict_proba(X_test.iloc[:10])

    repeats = 30

    start_time = time.perf_counter()

    for _ in range(repeats):
        model.predict_proba(X_test)

    total_prediction_time = time.perf_counter() - start_time

    average_batch_time_ms = (
        total_prediction_time / repeats
    ) * 1000

    latency_per_row_ms = (
        average_batch_time_ms / len(X_test)
    )

    results = {
        "Model": model_name,
        "F1": f1,
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc,
        "Training Time (sec)": training_time,
        "Prediction Batch (ms)": average_batch_time_ms,
        "Latency per Row (ms)": latency_per_row_ms
    }

    return results, model


# ------------------------------------------------------------
# 12. TRAIN AND EVALUATE SELECTED MODELS
# ------------------------------------------------------------

selected_models = [
    (
        "XGBoost",
        build_xgb(best_xgb_params)
    ),
    (
        "LightGBM",
        build_lgbm(best_lgbm_params)
    ),
    (
        "CatBoost",
        build_catboost(best_catboost_params)
    )
]

results = []
trained_models = {}

for model_name, model in selected_models:

    metrics, trained_model = evaluate_model(
        model_name,
        model
    )

    results.append(metrics)
    trained_models[model_name] = trained_model


# ------------------------------------------------------------
# 13. COMPARE FINAL TEST RESULTS
# ------------------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1",
    ascending=False
)

print("\n")
print("=" * 90)
print("FINAL MODEL COMPARISON")
print("=" * 90)

print(
    results_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}"
    )
)

# ------------------------------------------------------------
# 14. SELECT MODEL BASED ON BUSINESS REQUIREMENTS
# ------------------------------------------------------------

best_model_name = results_df.iloc[0]["Model"]

print("\nBest model by test F1:", best_model_name)

print("\nRemember:")
print("The highest F1 does not automatically mean")
print("the model is the best production choice.")

print("Also consider:")
print("- ROC-AUC and PR-AUC")
print("- Training time")
print("- Prediction latency")
print("- Model complexity")
print("- Interpretability")
print("- Deployment and maintenance cost")
