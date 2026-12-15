# Day 29: MLflow Experiment Tracking and Production-Oriented Model Selection

## 1. Project Overview

This project demonstrates how to track, compare, evaluate, and select Machine Learning models using **MLflow**.

In real-world Machine Learning engineering, selecting a model based only on accuracy or F1 score is not sufficient.

A production-ready model must balance:

- Predictive performance
- Training time
- Inference latency
- P95 and P99 response times
- Computational efficiency
- Reproducibility and experiment tracking

The objective of this project is to implement an experiment-tracking workflow and demonstrate constraint-based model selection.

Instead of automatically selecting the model with the highest F1 score, we define minimum performance requirements and select the most efficient model among those that satisfy them.

## 2. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Scikit-learn | Machine Learning models and evaluation |
| MLflow | Experiment tracking and model artifact management |
| NumPy | Numerical calculations |
| Breast Cancer Wisconsin Dataset | Binary classification dataset |

## 3. Dataset Information

We used the Breast Cancer Wisconsin dataset available through Scikit-learn.

| Property | Value |
|---|---|
| Total samples | 569 |
| Features | 30 |
| Target classes | 2 |
| Problem type | Binary classification |

### Dataset Split

The dataset was divided into three subsets using stratified sampling.

| Dataset | Samples | Percentage |
|---|---:|---:|
| Training | 341 | 60% |
| Validation | 114 | 20% |
| Testing | 114 | 20% |
| **Total** | **569** | **100%** |

**Training set:** Used to train the models.

**Validation set:** Used to compare experiments and select the best model.

**Test set:** Kept separate during model selection and used for final evaluation.

This separation helps prevent information leakage from the test set into model selection.

## 4. MLflow Experiment Configuration

We created an MLflow experiment named:

`Day29_RF_Comparison`

Three Random Forest configurations were trained and compared.

| Experiment | n_estimators | max_depth |
|---|---:|---:|
| RF_Experiment_1 | 100 | 3 |
| RF_Experiment_2 | 200 | 5 |
| RF_Experiment_3 | 300 | 10 |

Common configuration:

- `random_state=42`
- `n_jobs=-1`

Each configuration was tracked as an independent MLflow run.

## 5. Metrics Tracked

### A. Predictive Performance

| Metric | Description |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | Proportion of positive predictions that are correct |
| Recall | Proportion of actual positive cases correctly identified |
| F1 Score | Harmonic mean of precision and recall |
| ROC-AUC | Measures the model's ability to distinguish between classes |

### B. Computational Performance

| Metric | Description |
|---|---|
| Training Time | Time required to train the model |
| Average Inference Latency | Average time taken for an individual prediction |
| P50 Latency | Median prediction latency |
| P95 Latency | 95th percentile prediction latency |
| P99 Latency | 99th percentile prediction latency |

### Understanding P50, P95 and P99

Suppose a model has a P95 latency of 40 ms.

This means approximately 95% of the measured predictions completed within 40 ms, while approximately 5% took longer.

P99 measures the slower tail of the latency distribution.

These metrics are particularly useful in real-time applications where consistent response times matter.

## 6. Latency Benchmarking Methodology

The benchmark was improved to provide more latency observations.

For each model:

1. Perform 20 warm-up predictions.
2. Predict each of the 114 validation samples individually.
3. Repeat the process 20 times.
4. Record the latency of every individual prediction.
5. Calculate average, P50, P95 and P99 latency.

Total measurements per model:

`114 × 20 = 2,280 measurements`

Warm-up predictions are excluded from the recorded measurements.

**Important benchmarking limitation:**

These results represent local single-sample model inference measurements. They are not production API response times.

Repeated measurements on the same validation samples improve the stability of the benchmark, but do not provide 2,280 independent observations. P95 and P99 should therefore be treated as preliminary local estimates.

For production evaluation, additional testing should include realistic concurrent traffic, preprocessing, network overhead, and complete API response times.

## 7. Actual Experiment Results

The following results are from the latest successful execution of `mlflow_tracking.py`.

### A. Validation Performance

| Experiment | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| RF_Experiment_1 | 0.9649 | 0.9595 | 0.9861 | 0.9726 | 0.9944 |
| RF_Experiment_2 | 0.9649 | 0.9595 | 0.9861 | 0.9726 | 0.9960 |
| RF_Experiment_3 | 0.9649 | 0.9595 | 0.9861 | 0.9726 | 0.9964 |

### Observations

- All three models achieved identical validation F1 scores.
- All three models passed the minimum F1 requirement.
- All three models passed the minimum ROC-AUC requirement.
- RF3 achieved the highest ROC-AUC.
- A higher ROC-AUC did not automatically make RF3 the best operational choice.

### B. Computational Performance

| Experiment | Training Time (s) | Average Latency (ms) | P50 (ms) | P95 (ms) | P99 (ms) |
|---|---:|---:|---:|---:|---:|
| RF_Experiment_1 | 0.4946 | 28.2152 | 26.1497 | 38.8757 | 42.4674 |
| RF_Experiment_2 | 0.3137 | 36.5904 | 36.3800 | 49.9958 | 62.3369 |
| RF_Experiment_3 | 0.4737 | 45.9961 | 46.9299 | 60.7457 | 81.2072 |

### Observations

1. RF1 achieved the lowest average inference latency.
2. RF1 also achieved the lowest P50, P95 and P99 latency.
3. RF2 had the lowest observed training time.
4. RF3 had the highest ROC-AUC but also the highest average inference latency.
5. RF3 exceeded the configured P95 latency threshold.

Training time can vary between executions because of machine load and other runtime conditions.

## 8. Constraint-Based Model Selection

One of the most important learning outcomes of this project is moving from simple F1-based selection to constraint-based model selection.

### Defined requirements

We established the following illustrative requirements:

```python
MIN_F1 = 0.97

MIN_ROC_AUC = 0.99

MAX_P95_LATENCY = 60
```

A model must satisfy all three conditions:

1. Validation F1 must be at least 0.97.
2. Validation ROC-AUC must be at least 0.99.
3. P95 inference latency must not exceed 60 ms.

### Model eligibility

| Model | F1 Requirement | ROC-AUC Requirement | P95 Requirement | Eligible |
|---|---|---|---|---|
| RF1 | Pass | Pass | Pass | Yes |
| RF2 | Pass | Pass | Pass | Yes |
| RF3 | Pass | Pass | Fail | No |

RF3 was rejected because its P95 latency was 60.7457 ms, exceeding the 60 ms threshold.

Therefore, only two models qualified.

### Selection strategy

Among eligible models, we selected the one with the lowest average inference latency.

```python
best_result = min(
    eligible_models,
    key=lambda result: (
        result["inference_avg_ms"],
        result["p95"],
        result["training_time"]
    )
)
```

The selection priority is:

1. Lowest average inference latency.
2. Lowest P95 latency if average latency ties.
3. Lowest training time if both previous values tie.

### Final selected model

**RF_Experiment_1**

| Metric | Result |
|---|---:|
| Validation F1 | 0.9726 |
| Validation ROC-AUC | 0.9944 |
| Training Time | 0.4946 seconds |
| Average Latency | 28.2152 ms |
| P50 Latency | 26.1497 ms |
| P95 Latency | 38.8757 ms |
| P99 Latency | 42.4674 ms |

RF1 was selected because it met all the requirements and had the lowest average inference latency among eligible models.

This is a better operational selection decision than choosing a model solely because it has the highest F1 or ROC-AUC.

The thresholds used here are illustrative. Real applications should define them according to business requirements and service-level objectives.

## 9. Final Test Evaluation

After model selection, we evaluated RF1 using the untouched test dataset.

### Final Test Metrics

| Metric | Test Result |
|---|---:|
| Test Accuracy | 0.9123 |
| Test Precision | 0.9420 |
| Test Recall | 0.9155 |
| Test F1 Score | 0.9286 |
| Test ROC-AUC | 0.9840 |

### Interpretation

The selected model achieved:

- 91.23% test accuracy.
- 94.20% test precision.
- 91.55% test recall.
- 92.86% test F1 score.
- 98.40% test ROC-AUC.

The validation F1 score was 0.9726, whereas the test F1 score was 0.9286.

This difference illustrates why an independent test dataset is important.

Validation results help select a model, while test results provide a final evaluation on unseen data.

## 10. Understanding MLflow

MLflow provides tools for managing Machine Learning experiments.

### Experiment

An experiment is a collection of related runs.

Example:

`Day29_RF_Comparison`

### Run

A run represents one execution of a Machine Learning experiment.

Examples:

- RF_Experiment_1
- RF_Experiment_2
- RF_Experiment_3

### Parameters

Parameters record the configuration used during training.

Examples:

- n_estimators
- max_depth
- random_state

### Metrics

Metrics record the measured performance of the model.

Examples:

- validation_accuracy
- validation_f1_score
- validation_roc_auc
- training_time_seconds
- inference_avg_ms
- inference_p95_ms
- inference_p99_ms

### Artifacts

Artifacts are files generated during an experiment.

Examples:

- Trained models
- Evaluation plots
- Reports
- Feature importance visualizations

In this project, trained Random Forest models were logged as MLflow model artifacts.

### MLflow Tags

Tags provide additional metadata about a run.

We used tags to record:

- Model selection strategy
- Minimum F1 threshold
- Minimum ROC-AUC threshold
- Maximum P95 latency
- Whether final test evaluation was completed

This helps make the selection decision easier to understand and reproduce.

## 11. How to Run the Project

### Step 1: Activate the virtual environment

```powershell
.venv\Scripts\activate
```

### Step 2: Install dependencies

```bash
pip install mlflow scikit-learn numpy
```

### Step 3: Run the experiment

```bash
python mlflow_tracking.py
```

### Step 4: Launch MLflow UI

```bash
mlflow ui
```

### Step 5: Open the dashboard

Visit:

http://127.0.0.1:5000

From the dashboard, you can:

- Compare all three experiment runs.
- Inspect hyperparameters.
- Compare validation metrics.
- Review latency measurements.
- Access logged model artifacts.
- Inspect the selected model's final test metrics and tags.

## 12. Project Structure

```text
day29_1/
│
├── mlflow_tracking.py
│
├── mlruns/
│   └── MLflow experiment data and artifacts
│
└── README.md
```

The exact tracking database and artifact directory structure depend on the MLflow tracking configuration.

## 13. Key Learnings

By completing this project, I learned:

- How to configure and use MLflow experiments.
- How to track multiple Machine Learning runs.
- How to log hyperparameters, metrics and model artifacts.
- How to compare multiple Random Forest configurations.
- Why validation and test datasets must remain separate.
- How to measure training time and inference latency.
- How to interpret P50, P95 and P99.
- Why model selection should consider operational requirements.
- How to implement constraint-based model selection.
- How to record selection decisions using MLflow tags.
- How to evaluate a selected model on unseen test data.

## 14. Industry Connection

In production Machine Learning systems, the highest-scoring model is not always the best model to deploy.

Consider an online banking application:

- Predictive quality determines how effectively the model identifies suspicious activity.
- Inference latency affects how quickly transactions can be processed.
- P95 and P99 latency help assess response-time consistency.
- Training time affects retraining cost and operational schedules.
- Infrastructure requirements influence deployment cost.

A model that performs slightly better but is significantly slower may not be suitable for a latency-sensitive application.

The right model depends on the business objective, operational constraints and service-level requirements.

This project demonstrates the foundation of that decision-making process.

## 15. Future Improvements

Possible extensions:

1. Compare Random Forest with XGBoost, LightGBM and CatBoost.
2. Implement automated hyperparameter optimization.
3. Add confusion matrices and ROC curves as MLflow artifacts.
4. Use MLflow Model Registry for model version management.
5. Deploy the selected model through FastAPI.
6. Benchmark complete API response times.
7. Perform concurrent load testing.
8. Monitor prediction quality and data drift.
9. Track memory consumption and infrastructure costs.

---

## Project Completion Summary

| Item | Result |
|---|---|
| Project | Day 29 – MLflow Experiment Tracking |
| Dataset | Breast Cancer Wisconsin |
| Models compared | 3 Random Forest configurations |
| Eligible models | 2 |
| Selected model | RF_Experiment_1 |
| Selection method | Constraint-based selection |
| Validation F1 | 0.9726 |
| Final Test F1 | 0.9286 |
| Average inference latency | 28.2152 ms |
| P95 latency | 38.8757 ms |
| P99 latency | 42.4674 ms |

**Status: Day 29 Completed**

**Next Topic: Day 30 – Model Monitoring and Data Drift Detection**

The next stage is understanding how to monitor deployed ML models, detect changes in incoming data, identify performance degradation, and determine when retraining is necessary.