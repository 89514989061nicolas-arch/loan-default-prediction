import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from config import MODELS_PATH


app = FastAPI(
    title="Credit Risk Scoring API",
    description="API for predicting loan default risk",
    version="1.0.0",
)

model_path = MODELS_PATH / "xgboost_model.joblib"
threshold_path = MODELS_PATH / "best_threshold.json"

model = joblib.load(model_path)

with open(
    threshold_path,
    encoding="utf-8",
) as file:
    threshold_data = json.load(file)

best_threshold = threshold_data["best_threshold"]


class LoanApplication(BaseModel):
    person_age: int
    person_income: float
    person_home_ownership: str
    person_emp_length: float
    loan_intent: str
    loan_grade: str
    loan_amnt: float
    loan_int_rate: float
    loan_percent_income: float
    cb_person_default_on_file: str
    cb_person_cred_hist_length: int


@app.get("/")
def root():
    return {
        "message": "Credit Risk Scoring API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": "XGBoost",
        "threshold": best_threshold,
    }


@app.post("/predict")
def predict(
    application: LoanApplication,
):
    data = application.model_dump()

    df = pd.DataFrame([data])

    df["income_to_loan_ratio"] = (
        df["person_income"] / df["loan_amnt"]
    )

    df["loan_to_income"] = (
        df["loan_amnt"] / df["person_income"]
    )

    df["age_x_emp_length"] = (
        df["person_age"] * df["person_emp_length"]
    )

    df["interest_burden"] = (
        df["loan_int_rate"]
        * df["loan_percent_income"]
    )

    df["credit_history_ratio"] = (
        df["cb_person_cred_hist_length"]
        / df["person_age"]
    )

    df["is_high_interest"] = 0
    df["is_high_loan_share"] = 0

    expected_columns = [
        "person_age",
        "person_income",
        "person_home_ownership",
        "person_emp_length",
        "loan_intent",
        "loan_grade",
        "loan_amnt",
        "loan_int_rate",
        "loan_percent_income",
        "cb_person_default_on_file",
        "cb_person_cred_hist_length",
        "income_to_loan_ratio",
        "loan_to_income",
        "age_x_emp_length",
        "interest_burden",
        "credit_history_ratio",
        "is_high_interest",
        "is_high_loan_share",
    ]

    df = df[expected_columns]

    probability = model.predict_proba(df)[0, 1]

    prediction = int(
        probability >= best_threshold
    )

    return {
        "default_probability": round(
            float(probability),
            4,
        ),
        "threshold": best_threshold,
        "prediction": prediction,
        "risk_label": (
            "high_risk"
            if prediction == 1
            else "low_risk"
        ),
    }
