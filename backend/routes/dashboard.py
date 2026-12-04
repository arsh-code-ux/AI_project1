from fastapi import APIRouter
import pandas as pd
from pathlib import Path

router = APIRouter(
    prefix="/api/dashboard",
    tags=["Dashboard"]
)

# Load processed dataset
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "telco_customer_churn_cleaned.csv"

df = pd.read_csv(DATA_PATH)
CREDIT_DATA_PATH = BASE_DIR / "data" / "credit_risk_synthetic.csv"
credit_df = pd.read_csv(CREDIT_DATA_PATH)


@router.get("/stats")
def get_dashboard_stats():

    total_customers = len(df)
    churned_customers = int(df["Churn"].sum())
    retained_customers = total_customers - churned_customers

    churn_rate = (
        churned_customers / total_customers
    ) * 100

    # Credit risk statistics
    total_applicants = len(credit_df)
    defaulted_applicants = int(credit_df["loan_default"].sum())
    repaid_applicants = total_applicants - defaulted_applicants

    default_rate = (
        defaulted_applicants / total_applicants
    ) * 100

    return {
        "total_customers": total_customers,
        "churned_customers": churned_customers,
        "retained_customers": retained_customers,
        "churn_rate": round(churn_rate, 2),
        "total_applicants": total_applicants,
        "defaulted_applicants": defaulted_applicants,
        "repaid_applicants": repaid_applicants,
        "default_rate": round(default_rate, 2)
    }


@router.get("/churn-distribution")
def get_churn_distribution():

    distribution = df["Churn"].value_counts().to_dict()

    return {
        "retained": int(distribution.get(0, 0)),
        "churned": int(distribution.get(1, 0))
    }
