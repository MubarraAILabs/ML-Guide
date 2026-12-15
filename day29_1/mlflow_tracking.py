import time

import mlflow
import mlflow.sklearn
import numpy as np

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


# ============================================================
# 1. CONFIGURATION
# ============================================================

EXPERIMENT_NAME = "Day29_RF_Comparison"

# Illustrative constraints for this learning project.
# In a real application, derive these from business/SLA needs.
MIN_F1 = 0.97
MIN_ROC_AUC = 0.99
MAX_P95_LATENCY_MS = 60.0

# Local benchmark settings
WARMUP_ITERATIONS = 20
BENCHMARK_REPEATS = 20

EXPERIMENTS = [
    {
        "name": "RF_Experiment_1",
        "n_estimators": 100,
        "max_depth": 3,
    },
    {
        "name": "RF_Experiment_2",
        "n_estimators": 200,
        "max_depth": 5,
    },
    {
        "name": "RF_Experiment_3",
        "n_estimators": 300,
        "max_depth": 10,
    },
]


# ============================================================
# 2. HELPER: MEASURE SINGLE-ROW INFERENCE LATENCY
# ============================================================

def benchmark_single_row_latency(model, X_data):
    """
    Measure local model.predict() latency for individual rows.

    This does not measure API/network/preprocessing latency.
    Repeated measurements improve the sample size, but are not
    a substitute for a production load test.
    """

    # Warm-up calls are excluded from the recorded measurements.
    for _ in range(WARMUP_ITERATIONS):
        model.predict(X_data[:1])

    latencies_ms = []

    for _ in range(BENCHMARK_REPEATS):
        for sample in X_data:
            sample_batch = sample.reshape(1, -1)

            start = time.perf_counter()
            model.predict(sample_batch)
            end = time.perf_counter()

            latencies_ms.append((end - start) * 1000)

    latencies_ms = np.asarray(latencies_ms)

    return {
        "inference_avg_ms": float(np.mean(latencies_ms)),
        "inference_p50_ms": float(np.percentile(latencies_ms, 50)),
        "inference_p95_ms": float(np.percentile(latencies_ms, 95)),
        "inference_p99_ms": float(np.percentile(latencies_ms, 99)),
        "latency_measurement_count": int(len(latencies_ms)),
    }


# ============================================================
# 3. LOAD DATASET
# ============================================================

data = load_breast_cancer()
X = data.data
y = data.target

print("\nDataset loaded successfully!")
print("Dataset shape:", X.shape)


# ============================================================
# 4. TRAIN / VALIDATION / TEST SPLIT
# ============================================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=42,
    stratify=y,
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp,
)

print("\nDataset Distribution")
print("--------------------")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)


# ============================================================
# 5. CONFIGURE MLFLOW
# ============================================================

mlflow.set_experiment(EXPERIMENT_NAME)


# ============================================================
# 6. TRAIN AND TRACK EXPERIMENTS
# ============================================================

results = []

for config in EXPERIMENTS:
    print("\n" + "=" * 60)
    print("Running:", config["name"])
    print("=" * 60)

    with mlflow.start_run(run_name=config["name"]) as run:

        model = RandomForestClassifier(
            n_estimators=config["n_estimators"],
            max_depth=config["max_depth"],
            random_state=42,
            n_jobs=-1,
        )

        # -------------------------------
        # Training time
        # -------------------------------

        training_start = time.perf_counter()
        model.fit(X_train, y_train)
        training_time = time.perf_counter() - training_start

        # -------------------------------
        # Inference latency
        # -------------------------------

        latency_metrics = benchmark_single_row_latency(model, X_val)

        # -------------------------------
        # Validation predictions
        # -------------------------------

        y_val_pred = model.predict(X_val)
        y_val_prob = model.predict_proba(X_val)[:, 1]

        # -------------------------------
        # Validation metrics
        # -------------------------------

        metrics = {
            "validation_accuracy": float(
                accuracy_score(y_val, y_val_pred)
            ),
            "validation_precision": float(
                precision_score(y_val, y_val_pred, zero_division=0)
            ),
            "validation_recall": float(
                recall_score(y_val, y_val_pred, zero_division=0)
            ),
            "validation_f1_score": float(
                f1_score(y_val, y_val_pred, zero_division=0)
            ),
            "validation_roc_auc": float(
                roc_auc_score(y_val, y_val_prob)
            ),
            "training_time_seconds": float(training_time),
            **latency_metrics,
        }

        # -------------------------------
        # Log parameters, metrics, tags
        # -------------------------------

        mlflow.log_params(
            {
                "n_estimators": config["n_estimators"],
                "max_depth": config["max_depth"],
                "random_state": 42,
                "warmup_iterations": WARMUP_ITERATIONS,
                "benchmark_repeats": BENCHMARK_REPEATS,
                "validation_samples": len(X_val),
            }
        )

        mlflow.log_metrics(metrics)

        mlflow.set_tag("evaluation_stage", "validation")
        mlflow.set_tag(
            "latency_scope",
            "local_single_row_model_predict_only",
        )

        # -------------------------------
        # Log model artifact
        # -------------------------------

        mlflow.sklearn.log_model(
            model,
            name="random_forest_model",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        # -------------------------------
        # Store results for selection
        # -------------------------------

        results.append(
            {
                "name": config["name"],
                "run_id": run.info.run_id,
                "model": model,
                "f1_score": metrics["validation_f1_score"],
                "roc_auc": metrics["validation_roc_auc"],
                "training_time": training_time,
                "inference_avg_ms": latency_metrics["inference_avg_ms"],
                "p50": latency_metrics["inference_p50_ms"],
                "p95": latency_metrics["inference_p95_ms"],
                "p99": latency_metrics["inference_p99_ms"],
            }
        )

        print("\nComputational Performance")
        print("-------------------------")
        print(f"Training time: {training_time:.4f} seconds")
        print(
            f"Average latency: "
            f"{latency_metrics['inference_avg_ms']:.4f} ms"
        )
        print(f"P50 latency: {latency_metrics['inference_p50_ms']:.4f} ms")
        print(f"P95 latency: {latency_metrics['inference_p95_ms']:.4f} ms")
        print(f"P99 latency: {latency_metrics['inference_p99_ms']:.4f} ms")
        print(
            "Latency measurements:",
            latency_metrics["latency_measurement_count"],
        )

        print("\nValidation Metrics")
        print("------------------")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.6f}")

        print("\nExperiment completed:", config["name"])


# ============================================================
# 7. COMPARE EXPERIMENTS
# ============================================================

print("\n" + "=" * 90)
print("EXPERIMENT COMPARISON")
print("=" * 90)

print(
    f"{'Experiment':<20}"
    f"{'F1':<10}"
    f"{'ROC-AUC':<10}"
    f"{'Train(s)':<12}"
    f"{'Avg(ms)':<12}"
    f"{'P95(ms)':<12}"
    f"{'P99(ms)':<12}"
)

for result in results:
    print(
        f"{result['name']:<20}"
        f"{result['f1_score']:<10.4f}"
        f"{result['roc_auc']:<10.4f}"
        f"{result['training_time']:<12.4f}"
        f"{result['inference_avg_ms']:<12.4f}"
        f"{result['p95']:<12.4f}"
        f"{result['p99']:<12.4f}"
    )


# ============================================================
# 8. CONSTRAINT-BASED MODEL SELECTION
# ============================================================

print("\n" + "=" * 65)
print("MODEL SELECTION")
print("=" * 65)

print("Minimum validation F1:", MIN_F1)
print("Minimum validation ROC-AUC:", MIN_ROC_AUC)
print("Maximum validation P95 latency (ms):", MAX_P95_LATENCY_MS)

eligible_models = [
    result
    for result in results
    if (
        result["f1_score"] >= MIN_F1
        and result["roc_auc"] >= MIN_ROC_AUC
        and result["p95"] <= MAX_P95_LATENCY_MS
    )
]

if not eligible_models:
    raise RuntimeError(
        "No model satisfies all selection constraints. "
        "Review the requirements or experiment configurations."
    )

# Primary objective: lowest average latency.
# Tie-breakers: lowest P95, then lowest training time.
best_result = min(
    eligible_models,
    key=lambda result: (
        result["inference_avg_ms"],
        result["p95"],
        result["training_time"],
    ),
)

best_model = best_result["model"]

print("\nEligible models:", len(eligible_models))
print("Selected model:", best_result["name"])
print("Selected run ID:", best_result["run_id"])
print("Validation F1:", best_result["f1_score"])
print("Validation ROC-AUC:", best_result["roc_auc"])
print("Average latency (ms):", best_result["inference_avg_ms"])
print("P95 latency (ms):", best_result["p95"])
print("Training time (seconds):", best_result["training_time"])


# ============================================================
# 9. FINAL EVALUATION ON UNTOUCHED TEST DATA
# ============================================================

y_test_pred = best_model.predict(X_test)
y_test_prob = best_model.predict_proba(X_test)[:, 1]

final_metrics = {
    "test_accuracy": float(accuracy_score(y_test, y_test_pred)),
    "test_precision": float(
        precision_score(y_test, y_test_pred, zero_division=0)
    ),
    "test_recall": float(
        recall_score(y_test, y_test_pred, zero_division=0)
    ),
    "test_f1_score": float(
        f1_score(y_test, y_test_pred, zero_division=0)
    ),
    "test_roc_auc": float(roc_auc_score(y_test, y_test_prob)),
}

print("\nFinal Test Metrics")
print("------------------")
for metric, value in final_metrics.items():
    print(f"{metric}: {value:.6f}")


# ============================================================
# 10. LOG FINAL TEST METRICS AND SELECTION DETAILS
# ============================================================

# Test metrics are logged only after model selection.
# The selected model's original validation metrics remain in the run.

with mlflow.start_run(run_id=best_result["run_id"]):

    mlflow.log_metrics(final_metrics)

    mlflow.set_tag(
        "model_selection",
        "selected_by_performance_constraints",
    )
    mlflow.set_tag("final_test_evaluated", "true")
    mlflow.set_tag("minimum_validation_f1", str(MIN_F1))
    mlflow.set_tag("minimum_validation_roc_auc", str(MIN_ROC_AUC))
    mlflow.set_tag(
        "maximum_validation_p95_latency_ms",
        str(MAX_P95_LATENCY_MS),
    )
    mlflow.set_tag(
        "selection_objective",
        "minimize_average_inference_latency",
    )


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("DAY 29 EXPERIMENT TRACKING COMPLETED")
print("=" * 70)

print("Total experiments:", len(results))
print("Eligible experiments:", len(eligible_models))
print("Selected model:", best_result["name"])
print("Selected run ID:", best_result["run_id"])

print("\nSelected Model Performance")
print("--------------------------")
print(f"Validation F1: {best_result['f1_score']:.4f}")
print(f"Validation ROC-AUC: {best_result['roc_auc']:.4f}")
print(f"Training time: {best_result['training_time']:.4f} seconds")
print(f"Average latency: {best_result['inference_avg_ms']:.4f} ms")
print(f"P50 latency: {best_result['p50']:.4f} ms")
print(f"P95 latency: {best_result['p95']:.4f} ms")
print(f"P99 latency: {best_result['p99']:.4f} ms")

print("\nAll experiments logged successfully in MLflow!")
