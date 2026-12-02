# Day 13: End-to-End Machine Learning Pipeline & Deployment

## Customer Churn Prediction System | Scikit-learn + FastAPI + React

Welcome to Day 13 of the Machine Learning learning series!

In this project, we take a Machine Learning model beyond experimentation in a Jupyter Notebook and turn it into an application that users can interact with.

We will build a Customer Churn Prediction System using:

- Python
- Pandas and NumPy
- Scikit-learn
- Machine Learning Pipelines
- ColumnTransformer
- Logistic Regression
- Joblib
- FastAPI
- React
- Vite

The goal is to understand how Machine Learning models are trained, evaluated, saved, loaded, and served through an API with a frontend interface.

---

# 1. What Are We Building?

Customer churn refers to customers discontinuing a company's product or service.

For example, a telecom company may want to identify customers who are likely to cancel their subscriptions.

Our application accepts customer information and predicts the likelihood of churn.

### Customer features

| Feature | Description | Example |
|---|---|---:|
| Age | Customer age in years | 35 |
| Tenure | Number of months with the company | 24 |
| Monthly charges | Monthly customer bill | ₹2,500 |
| Support calls | Number of support calls | 3 |
| Contract | Customer contract type | Monthly |
| Churn | Target variable | 0 or 1 |

Target variable:

- `0` = Customer is likely to stay.
- `1` = Customer is likely to churn.

The model returns a churn probability, a predicted class, and a risk category.

**Note:** We use synthetic data for this educational project. The generated churn relationships are assumptions designed to demonstrate an ML workflow, not validated customer behavior.

---

# 2. Project Architecture

The application contains three major components.

### 1. Machine Learning layer

Responsible for:

- Generating customer data.
- Preprocessing numerical and categorical features.
- Training the classification model.
- Evaluating model performance.
- Saving the complete trained pipeline.

### 2. Backend layer — FastAPI

Responsible for:

- Loading the saved ML pipeline.
- Receiving customer data through an API.
- Validating incoming data.
- Generating churn predictions.
- Returning results in JSON format.

### 3. Frontend layer — React

Responsible for:

- Displaying the customer input form.
- Sending customer information to FastAPI.
- Displaying churn probability.
- Showing the predicted risk level.

### Architecture diagram

```text
                 USER
                   |
                   v
             REACT FRONTEND
                   |
                   | HTTP POST /predict
                   | JSON Customer Data
                   v
              FASTAPI BACKEND
                   |
                   v
            MODEL LOADER (Joblib)
                   |
                   v
          SAVED ML PIPELINE
                   |
          ---------------------
          |                   |
          v                   v
     PREPROCESSING       LOGISTIC REGRESSION
          |                   |
          ---------------------
                   |
                   v
            CHURN PREDICTION
                   |
                   v
             JSON RESPONSE
                   |
                   v
             REACT DASHBOARD
```

---

# 3. Day 13 Learning Objectives

By completing this project, you will understand the following concepts.

## 3.1 What is a Machine Learning Pipeline?

A Machine Learning Pipeline connects multiple preprocessing and modeling steps into one reusable workflow.

For example:

```text
Raw Customer Data
        |
        v
Missing Value Imputation
        |
        v
Feature Scaling
        |
        v
Categorical Encoding
        |
        v
Logistic Regression
        |
        v
Prediction
```

Instead of manually applying each preprocessing step, a Pipeline executes them in the correct order.

Example:

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression())
])

pipeline.fit(X_train, y_train)

predictions = pipeline.predict(X_test)
```

### Why use a Pipeline?

1. Keeps preprocessing and modeling together.
2. Reduces repetitive code.
3. Prevents inconsistent preprocessing.
4. Helps prevent data leakage during cross-validation.
5. Makes model deployment easier.

## 3.2 What is ColumnTransformer?

Different types of features require different preprocessing techniques.

For example:

- Numerical features need imputation and scaling.
- Categorical features need imputation and encoding.

ColumnTransformer allows us to apply different transformations to different columns.

Example:

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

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
```

### Why is this important?

Consider a dataset containing:

- Age: 35
- Monthly charges: 2500
- Contract: Monthly

We cannot directly feed the string value `Monthly` into a standard Logistic Regression model.

OneHotEncoder converts categorical values into numerical representations.

ColumnTransformer automatically applies the correct preprocessing to each feature group.

## 3.3 What is Cross-Validation?

Cross-validation helps evaluate how consistently a model performs on different subsets of training data.

In 5-fold cross-validation:

1. Divide the dataset into five folds.
2. Train on four folds.
3. Validate on the remaining fold.
4. Repeat until every fold has been used for validation.
5. Calculate the average performance.

Example:

| Fold | Accuracy |
|---|---:|
| Fold 1 | 90% |
| Fold 2 | 92% |
| Fold 3 | 88% |
| Fold 4 | 94% |
| Fold 5 | 91% |

Average accuracy:

```text
(90 + 92 + 88 + 94 + 91) / 5

= 91%
```

Example implementation:

```python
from sklearn.model_selection import cross_val_score, StratifiedKFold

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scores = cross_val_score(
    pipeline,
    X_train,
    y_train,
    cv=cv,
    scoring="roc_auc"
)

print("Fold scores:", scores)
print("Mean ROC-AUC:", scores.mean())
```

StratifiedKFold maintains approximately the same class distribution in every fold.

## 3.4 What is Hyperparameter Tuning?

Hyperparameters are configuration values selected before model training.

For Logistic Regression, one important hyperparameter is `C`.

`C` controls the strength of regularization.

GridSearchCV tests multiple hyperparameter combinations using cross-validation.

Example:

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    "model__C": [0.01, 0.1, 1, 10]
}

grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring="roc_auc",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("Best parameters:", grid_search.best_params_)
print("Best score:", grid_search.best_score_)
```

The double underscore in `model__C` tells Scikit-learn to access the `C` parameter of the pipeline step named `model`.

**Important:** The training script in this project uses a straightforward train-test split and Logistic Regression baseline. The cross-validation and GridSearchCV examples above are additional Day 13 learning exercises; they are not automatically executed by that training script.

## 3.5 What is Data Leakage?

Data leakage happens when information from outside the training process improperly influences model training.

Example:

Suppose you scale the entire dataset before splitting it into training and test sets.

The scaler has now learned information from the test data.

This can make evaluation results overly optimistic.

Correct workflow:

```text
Raw Dataset
     |
     v
Train-Test Split
     |
     |------------------|
     v                  v
 Training Data       Test Data
     |                  |
     v                  |
 Fit Pipeline           |
     |                  |
     v                  |
 Train Model            |
     |                  |
     v                  |
 Evaluate on Test Data <|
```

Using Pipeline and cross-validation correctly ensures that preprocessing is fitted within each training fold.

---

# 4. Generate Realistic Synthetic Customer Data

We use NumPy to create 5,000 synthetic customer records.

The features have meaningful ranges:

| Feature | Range |
|---|---|
| Age | 18–80 |
| Tenure | 0–120 months |
| Monthly charges | ₹500–₹10,000 |
| Support calls | 0–15 |
| Contract | Monthly, Quarterly, Annual |

We generate churn probabilities using a business-style formula.

Expected relationships:

- Monthly contracts increase churn probability.
- Annual contracts decrease churn probability.
- More support calls increase churn probability.
- Higher monthly charges slightly increase churn probability.
- Longer customer tenure decreases churn probability.

We convert the combined effects into probabilities using the sigmoid function:

\[
P(\text{churn}) = \frac{1}{1+e^{-z}}
\]

We then randomly generate the churn label using this probability.

This introduces randomness, so two customers with similar features may have different churn labels.

The resulting dataset is saved as:

```text
data/customer_churn.csv
```

---

# 5. Train the Machine Learning Model

We use Logistic Regression as our classification baseline.

The training workflow:

```text
Generate Dataset
       |
       v
Separate Features and Target
       |
       v
Train-Test Split
       |
       v
Build Preprocessing Pipeline
       |
       v
Train Logistic Regression
       |
       v
Evaluate Model
       |
       v
Save Pipeline Using Joblib
```

The model is trained using:

```python
model_pipeline.fit(X_train, y_train)
```

We evaluate it using:

### Accuracy

Measures the proportion of correct predictions.

\[
Accuracy = \frac{TP+TN}{TP+TN+FP+FN}
\]

### Precision

Of the customers predicted to churn, how many actually churned?

\[
Precision = \frac{TP}{TP+FP}
\]

### Recall

Of all actual churners, how many did the model identify?

\[
Recall = \frac{TP}{TP+FN}
\]

### ROC-AUC

Measures how well the model distinguishes churners from non-churners across classification thresholds.

We also use a confusion matrix and classification report to understand the model's errors.

---

# 6. Save the Complete ML Pipeline

We save the trained preprocessing and prediction pipeline using Joblib.

```python
import joblib

joblib.dump(
    model_pipeline,
    "artifacts/customer_churn_pipeline.joblib"
)
```

Why save the complete pipeline instead of only Logistic Regression?

Because the model requires the same preprocessing steps during inference that it learned during training.

The saved artifact includes:

- Numerical imputation.
- Feature scaling.
- Categorical encoding.
- Trained Logistic Regression model.

This means we can pass raw customer information to the saved pipeline without manually preprocessing it again.

Load the model:

```python
model = joblib.load(
    "artifacts/customer_churn_pipeline.joblib"
)
```

Generate a prediction:

```python
probability = model.predict_proba(customer_data)[0][1]

prediction = model.predict(customer_data)[0]
```

Only load trusted Joblib artifacts. Joblib uses Python object serialization and loading an untrusted file can execute malicious code.

---

# 7. Serve the Model Using FastAPI

A trained model is not automatically accessible to external applications.

We need an API to expose the model's prediction functionality.

FastAPI provides a way to build REST APIs using Python.

Our API has:

### GET /

Checks whether the API is running.

### POST /predict

Accepts customer information and returns a churn prediction.

Example request:

```json
{
  "age": 35,
  "tenure": 24,
  "monthly_charges": 2500,
  "support_calls": 3,
  "contract": "Monthly"
}
```

Example response structure:

```json
{
  "churn_probability": 0.65,
  "churn_prediction": 1,
  "risk_level": "Medium",
  "message": "Customer is likely to churn"
}
```

The numbers above illustrate the response format only; they are not guaranteed predictions from the trained model.

### Why FastAPI?

- Provides REST API endpoints.
- Validates incoming data using Pydantic.
- Supports automatic API documentation.
- Can integrate with React and other applications.
- Supports asynchronous endpoint development.

---

# 8. Build the Frontend Using React

React provides a user-friendly interface for interacting with the model.

The dashboard allows users to:

1. Enter customer information.
2. Select a contract type.
3. Submit the customer data.
4. Receive a prediction from FastAPI.
5. View churn probability.
6. View the risk classification.

We use the JavaScript `fetch()` API to communicate with FastAPI.

Example:

```javascript
const response = await fetch(
  "http://127.0.0.1:8000/predict",
  {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(customer),
  }
);

const result = await response.json();
```

FastAPI returns a JSON response, and React updates the dashboard.

This demonstrates how a Machine Learning model can be integrated into a full-stack application.

---

# 9. Project Folder Structure

```text
Day_13_ML_Deployment/
│
├── artifacts/
│   └── customer_churn_pipeline.joblib
│
├── data/
│   └── customer_churn.csv
│
├── training/
│   └── train.py
│
├── backend/
│   ├── .venv/
│   └── app/
│       ├── __init__.py
│       ├── main.py
│       ├── schemas.py
│       └── model_loader.py
│
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── main.jsx
│       ├── App.jsx
│       ├── App.css
│       └── services/
│           └── api.js
│
└── README.md
```

---

# 10. How to Run the Project

## Prerequisites

Install:

- Python 3.10 or a compatible version.
- Node.js and npm.
- VS Code or another code editor.

## Step 1: Activate Python virtual environment

Open a terminal at the project root.

```bash
cd backend
```

Activate the existing virtual environment:

```bash
.venv\Scripts\activate
```

## Step 2: Install Python dependencies

```bash
pip install numpy pandas scikit-learn joblib fastapi "uvicorn[standard]"
```

## Step 3: Train the ML model

From the project root:

```bash
cd ..
```

Run:

```bash
python training/train.py
```

This generates the dataset and saves the trained pipeline.

## Step 4: Start FastAPI

```bash
cd backend
uvicorn app.main:app --reload
```

API address:

http://127.0.0.1:8000

Swagger documentation:

http://127.0.0.1:8000/docs

## Step 5: Start React

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the Vite development URL, normally:

http://localhost:5173

You can now enter customer information and generate predictions.

---

# 11. Important Machine Learning Engineering Concepts

| Concept | Why it matters |
|---|---|
| Pipeline | Combines preprocessing and modeling |
| ColumnTransformer | Handles different feature types |
| StandardScaler | Scales numerical features |
| SimpleImputer | Handles missing values |
| OneHotEncoder | Converts categories into numerical features |
| StratifiedKFold | Preserves class proportions in folds |
| GridSearchCV | Tunes hyperparameters |
| Train-test split | Estimates generalization performance |
| Joblib | Saves and loads the trained pipeline |
| FastAPI | Serves model predictions |
| React | Provides an interactive user interface |

---

# 13. Production-Level Improvements

This project demonstrates the fundamentals of model deployment. A real commercial application would require additional engineering.

Possible improvements:

- Replace synthetic data with representative customer data.
- Add authentication and authorization.
- Add structured logging and error tracking.
- Add unit and integration tests.
- Track model versions.
- Monitor prediction latency and model drift.
- Evaluate probability calibration.
- Select thresholds using business costs.
- Add Docker for reproducible deployment.
- Deploy the backend and frontend to cloud infrastructure.
- Add a database for customer records and prediction history.
- Implement a controlled model retraining workflow.

### Metrics to measure

| Metric | What it measures |
|---|---|
| Accuracy | Overall classification correctness |
| Precision | Reliability of positive predictions |
| Recall | Ability to identify actual churners |
| ROC-AUC | Ranking ability across thresholds |
| Inference latency | Time taken to generate a prediction |
| p95 latency | Latency below which 95% of requests complete |
| p99 latency | Latency below which 99% of requests complete |
| Error rate | Percentage of failed prediction requests |



---

# 14. What You Should Be Able to Explain After Day 13

By the end of this lesson, you should be able to explain:

- How a raw dataset becomes model-ready data.
- Why different columns require different preprocessing.
- How Pipeline and ColumnTransformer work together.
- How cross-validation evaluates model performance.
- How GridSearchCV selects hyperparameters.
- What data leakage is and how to prevent it.
- How to train and evaluate a classification model.
- How to save and reload a complete model pipeline.
- How FastAPI exposes predictions through a REST endpoint.
- How React communicates with a Machine Learning backend.

---

# 15. Final Takeaway

A Machine Learning project does not end when model training finishes.

A complete ML engineering workflow looks like this:

```text
Data Collection
      |
      v
Data Preprocessing
      |
      v
Feature Engineering
      |
      v
Model Training
      |
      v
Model Evaluation
      |
      v
Model Serialization
      |
      v
API Development
      |
      v
Frontend Integration
      |
      v
Deployment and Monitoring
```

**The main lesson of Day 13:**

We are not just learning how to train a Machine Learning model. We are learning how to turn a trained model into a reusable application that other people and software systems can access.

This is an important step toward becoming an AI/ML Engineer.

---

**Learning Series:** Machine Learning — 84-Day Learning Roadmap

**Day 13 Topic:** End-to-End ML Pipelines, Cross-Validation, Model Saving and Deployment

**Project:** Customer Churn Prediction System

**Technology Stack:** Python | Scikit-learn | Pandas | NumPy | Joblib | FastAPI | React