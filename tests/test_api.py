import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient

from app.api import app


client = TestClient(app)


def test_root():
    response = client.get("/")

    assert response.status_code == 200
    assert "message" in response.json()


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_low_risk():
    payload = {
        "person_age": 30,
        "person_income": 100000,
        "person_home_ownership": "OWN",
        "person_emp_length": 10.0,
        "loan_intent": "EDUCATION",
        "loan_grade": "A",
        "loan_amnt": 5000,
        "loan_int_rate": 5.0,
        "loan_percent_income": 0.05,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 10,
    }

    response = client.post(
        "/predict",
        json=payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert "default_probability" in data
    assert "prediction" in data
    assert "risk_label" in data

    assert data["prediction"] in [0, 1]
    assert data["risk_label"] in [
        "low_risk",
        "high_risk",
    ]


def test_predict_high_risk():
    payload = {
        "person_age": 25,
        "person_income": 25000,
        "person_home_ownership": "RENT",
        "person_emp_length": 1.0,
        "loan_intent": "DEBTCONSOLIDATION",
        "loan_grade": "G",
        "loan_amnt": 30000,
        "loan_int_rate": 20.0,
        "loan_percent_income": 0.8,
        "cb_person_default_on_file": "Y",
        "cb_person_cred_hist_length": 2,
    }

    response = client.post(
        "/predict",
        json=payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["default_probability"] >= 0
    assert data["default_probability"] <= 1
    assert data["prediction"] in [0, 1]