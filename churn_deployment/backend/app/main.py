
import joblib
import pandas as pd

from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="Customer Churn Prediction API",
    version="1.0.0"
)

# Load model once when application starts
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "churn_model.joblib"

model = joblib.load(MODEL_PATH)


# Input validation schema
class CustomerInput(BaseModel):
    age: int = Field(ge=18, le=80)
    tenure: int = Field(ge=0, le=120)
    monthly_charges: float = Field(ge=500, le=10000)
    support_calls: int = Field(ge=0, le=15)
    contract: str

    # Reject unexpected input fields
    model_config = {"extra": "forbid"}


@app.get("/")
def home():
    return {
        "message": "Customer Churn API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }

@app.get("/model-info")
def model_info():
    return {
        "model_name": type(model).__name__,
        "model_version": "1.0.0",
        "framework": "scikit-learn"
    }


@app.post("/predict")
def predict_churn(customer: CustomerInput):

    try:
        # Convert request into DataFrame
        input_data = pd.DataFrame([customer.model_dump()])

        # Generate prediction
        prediction = int(model.predict(input_data)[0])

        # Generate probability
        probability = float(
            model.predict_proba(input_data)[0][1]
        )

        # Risk category
        if probability >= 0.70:
            risk = "High"
        elif probability >= 0.40:
            risk = "Medium"
        else:
            risk = "Low"

        return {
            "churn_prediction": prediction,
            "churn_probability": round(probability, 4),
            "risk_category": risk
        }

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed"
        )
