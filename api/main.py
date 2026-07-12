from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

ARTIFACT_PATH = Path(__file__).resolve().parent.parent / "model_artifacts" / "fraud_model_pipeline.joblib"

artifact = joblib.load(ARTIFACT_PATH)
model = artifact["model"]
scaler = artifact["scaler"]
scaler_columns = artifact["scaler_columns"]
final_cols = artifact["final_cols"]
threshold = artifact["threshold"]

app = FastAPI(
    title="Blocker Fraud Detection API",
    description="Scores a mobile-money transaction for fraud risk using a tuned XGBoost model.",
    version="1.0.0",
)


class Transaction(BaseModel):
    step: int = Field(..., description="Time step; 1 step = 1 hour", examples=[132])
    type: str = Field(..., description="CASH_IN, CASH_OUT, DEBIT, PAYMENT, or TRANSFER", examples=["CASH_OUT"])
    amount: float = Field(..., examples=[215489.19])
    oldbalanceOrg: float = Field(..., examples=[21518.0])
    newbalanceOrig: float = Field(..., examples=[0.0])
    oldbalanceDest: float = Field(..., examples=[6345756.55])
    newbalanceDest: float = Field(..., examples=[6794954.89])


class PredictionResponse(BaseModel):
    is_fraud: bool
    fraud_probability: float
    threshold_used: float


def build_features(txn: Transaction) -> pd.DataFrame:
    raw = pd.DataFrame([{
        "step": txn.step,
        "amount": txn.amount,
        "oldbalanceOrg": txn.oldbalanceOrg,
        "newbalanceOrig": txn.newbalanceOrig,
        "oldbalanceDest": txn.oldbalanceDest,
        "newbalanceDest": txn.newbalanceDest,
        "diff_new_old_balance": txn.newbalanceOrig - txn.oldbalanceOrg,
        "diff_new_old_destiny": txn.newbalanceDest - txn.oldbalanceDest,
    }])[scaler_columns]

    scaled = pd.DataFrame(scaler.transform(raw), columns=scaler_columns)
    return scaled[final_cols]


@app.get("/")
def health_check():
    return {"status": "ok", "model": type(model).__name__, "threshold": threshold}


@app.post("/predict", response_model=PredictionResponse)
def predict(txn: Transaction):
    features = build_features(txn)
    probability = float(model.predict_proba(features)[0, 1])
    return PredictionResponse(
        is_fraud=probability >= threshold,
        fraud_probability=probability,
        threshold_used=threshold,
    )
