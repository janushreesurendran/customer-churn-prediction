from fastapi import FastAPI
app = FastAPI(
    title="Customer Churn Prediction API",
    description="API for predicting customer churn",
    version="1.0.0"
)
@app.get("/")
def home():
    return {"message": "Customer Churn Prediction API is running"}

import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "models" / "customer_churn_model.joblib"

artifact = joblib.load(MODEL_PATH)

model = artifact["model"]
threshold = artifact["threshold"]

@app.get("/model-info")
def model_info():
    return {
        "model": "Logistic Regression",
        "threshold": threshold,
        "status": "Model loaded successfully"
    }
from app.schema import CustomerData
import pandas as pd

@app.post("/predict")
def predict_churn(customer: CustomerData):

    # Convert customer data into a DataFrame
    input_data = pd.DataFrame([customer.model_dump()])

    # Predict churn probability
    churn_probability = model.predict_proba(input_data)[0][1]

    # Apply classification threshold
    prediction = "Yes" if churn_probability >= threshold else "No"

    return {
        "prediction": prediction,
        "churn_probability": round(float(churn_probability), 4)
    }