import pytest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.main import app
from backend.database import Base, get_db
from backend import database_models


# Create a temporary test database
TEST_DATABASE_URL = "sqlite://"

test_engine = create_engine(
    TEST_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool
)

TestingSessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=test_engine
)


# Override the database dependency
def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


app.dependency_overrides[get_db] = override_get_db


@pytest.fixture
def client():
    Base.metadata.create_all(bind=test_engine)

    with TestClient(app) as test_client:
        yield test_client

    Base.metadata.drop_all(bind=test_engine)


# Valid customer data
valid_customer = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.5,
    "TotalCharges": 141.0
}


# Test 1: Successful customer prediction
def test_successful_prediction(client):
    response = client.post(
        "/api/prediction/predict",
        json=valid_customer
    )

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is True
    assert "prediction_id" in data
    assert "prediction" in data
    assert "risk_level" in data["prediction"]
    assert "churn_probability" in data["prediction"]


# Test 2: Missing required field
def test_missing_required_field(client):
    customer = valid_customer.copy()
    customer.pop("gender")

    response = client.post(
        "/api/prediction/predict",
        json=customer
    )

    assert response.status_code == 422


# Test 3: Invalid categorical value
def test_invalid_gender(client):
    customer = valid_customer.copy()
    customer["gender"] = "Other"

    response = client.post(
        "/api/prediction/predict",
        json=customer
    )

    assert response.status_code == 422


# Test 4: Prediction history
def test_prediction_history(client):
    # First create a prediction
    client.post(
        "/api/prediction/predict",
        json=valid_customer
    )

    response = client.get("/api/prediction/history")

    assert response.status_code == 200

    data = response.json()

    assert "predictions" in data
    assert len(data["predictions"]) >= 1


# Test 5: Dashboard statistics
def test_dashboard_statistics(client):
    response = client.get("/api/dashboard/stats")

    assert response.status_code == 200

    data = response.json()

    assert data["total_customers"] == 7043
    assert data["churned_customers"] == 1869
    assert data["retained_customers"] == 5174
    assert data["churn_rate"] == 26.54
    assert data["total_applicants"] == 5000
    assert data["defaulted_applicants"] + data["repaid_applicants"] == 5000


def test_negative_tenure_rejected(client):
    customer = valid_customer.copy()
    customer["tenure"] = -1

    response = client.post("/api/prediction/predict", json=customer)

    assert response.status_code == 422


def test_negative_monthly_charges_rejected(client):
    customer = valid_customer.copy()
    customer["MonthlyCharges"] = -10

    response = client.post("/api/prediction/predict", json=customer)

    assert response.status_code == 422


def test_invalid_contract_rejected(client):
    customer = valid_customer.copy()
    customer["Contract"] = "Three year"

    response = client.post("/api/prediction/predict", json=customer)

    assert response.status_code == 422


def test_empty_required_field_rejected(client):
    customer = valid_customer.copy()
    customer["PaymentMethod"] = ""

    response = client.post("/api/prediction/predict", json=customer)

    assert response.status_code == 422


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_valid_csv_batch_prediction(client):
    csv_text = ",".join(valid_customer.keys()) + "\n"
    csv_text += ",".join(str(value) for value in valid_customer.values()) + "\n"

    response = client.post(
        "/api/prediction/batch",
        files={"file": ("customers.csv", csv_text, "text/csv")}
    )

    assert response.status_code == 200
    data = response.json()
    assert data["successful_predictions"] == 1
    assert data["results"][0]["risk_level"] in ["High Risk", "Low Risk"]


def test_csv_missing_required_column(client):
    csv_text = "gender,tenure\nFemale,2\n"

    response = client.post(
        "/api/prediction/batch",
        files={"file": ("customers.csv", csv_text, "text/csv")}
    )

    assert response.status_code == 422
    assert "Missing required CSV columns" in response.json()["detail"]


valid_credit_applicant = {
    "age": 35,
    "income": 55000,
    "loan_amount": 18000,
    "loan_term": 36,
    "credit_score": 680,
    "employment_years": 6,
    "existing_loans": 1,
    "debt_to_income": 0.30,
    "home_ownership": "Mortgage",
    "loan_purpose": "Personal",
    "payment_history": "Good"
}


def test_credit_risk_prediction(client):
    response = client.post("/api/prediction/credit/predict", json=valid_credit_applicant)
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert "default_probability" in data["prediction"]
    assert data["prediction"]["risk_level"] in ["High Risk", "Medium Risk", "Low Risk"]


def test_credit_risk_negative_income(client):
    applicant = valid_credit_applicant.copy()
    applicant["income"] = -1
    response = client.post("/api/prediction/credit/predict", json=applicant)
    assert response.status_code == 422


def test_credit_score_out_of_range(client):
    applicant = valid_credit_applicant.copy()
    applicant["credit_score"] = 900
    response = client.post("/api/prediction/credit/predict", json=applicant)
    assert response.status_code == 422


def test_credit_prediction_history(client):
    client.post("/api/prediction/credit/predict", json=valid_credit_applicant)
    response = client.get("/api/prediction/credit/history")
    assert response.status_code == 200
    assert len(response.json()["predictions"]) >= 1
