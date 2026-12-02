from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd

from app.schemas import Customer
from app.model_loader import model

app = FastAPI(
    title="Customer Churn Prediction API",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {
        "message": "Customer Churn API is running",
        "model_version": "2.0.0"
    }


@app.post("/predict")
def predict_churn(customer: Customer):

    try:
        customer_data = pd.DataFrame(
            [customer.model_dump()]
        )

        probabilities = model.predict_proba(
            customer_data
        )[0]

        positive_index = list(model.classes_).index(1)

        probability = float(
            probabilities[positive_index]
        )

        prediction = int(probability >= 0.5)

        risk_level = (
            "High" if probability >= 0.7
            else "Medium" if probability >= 0.4
            else "Low"
        )

        return {
            "churn_probability": round(probability, 4),
            "churn_prediction": prediction,
            "risk_level": risk_level,
            "message": (
                "Customer is likely to churn"
                if prediction == 1
                else "Customer is unlikely to churn"
            )
        }

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )