
import mlflow
import mlflow.sklearn

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# 1. Load dataset
data = load_breast_cancer()

X = data.data
y = data.target

# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Configure MLflow
mlflow.set_experiment("Day29_Breast_Cancer_Experiments")

# 4. Define model parameters
params = {
    "n_estimators": 200,
    "max_depth": 5,
    "min_samples_split": 4,
    "random_state": 42
}

# 5. Start an MLflow run
with mlflow.start_run(run_name="RandomForest_Experiment_1"):

    # Log parameters
    mlflow.log_params(params)

    # Train model
    model = RandomForestClassifier(**params)

    model.fit(X_train, y_train)

    # Predictions
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    # Calculate metrics
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions),
        "recall": recall_score(y_test, predictions),
        "f1_score": f1_score(y_test, predictions),
        "roc_auc": roc_auc_score(y_test, probabilities)
    }

    # Log metrics
    mlflow.log_metrics(metrics)

    # Log trained model
    mlflow.sklearn.log_model(
    model,
    name="random_forest_model",
    skops_trusted_types=["sklearn.tree._tree.Tree"]
)
    
    

    print("Experiment completed!")
    print(metrics)
    
    
# Get the completed run ID
run_id = mlflow.last_active_run().info.run_id

# Load the model from MLflow
model_uri = f"runs:/{run_id}/random_forest_model"

loaded_model = mlflow.sklearn.load_model(model_uri)

# Test loaded model
predictions_loaded = loaded_model.predict(X_test)

print("Loaded model predictions:")
print(predictions_loaded[:10])

print("Original model predictions:")
print(model.predict(X_test)[:10])

# Verify identical predictions
import numpy as np

print(
    "Predictions match:",
    np.array_equal(predictions_loaded, predictions)
)