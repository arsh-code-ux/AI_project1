from pydantic import BaseModel, Field
from typing import Literal


class CustomerInput(BaseModel):

    # Personal information
    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]

    # Service information
    tenure: int = Field(ge=0)
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal[
        "Yes", "No", "No phone service"
    ]
    InternetService: Literal[
        "DSL", "Fiber optic", "No"
    ]
    OnlineSecurity: Literal[
        "Yes", "No", "No internet service"
    ]
    OnlineBackup: Literal[
        "Yes", "No", "No internet service"
    ]
    DeviceProtection: Literal[
        "Yes", "No", "No internet service"
    ]
    TechSupport: Literal[
        "Yes", "No", "No internet service"
    ]
    StreamingTV: Literal[
        "Yes", "No", "No internet service"
    ]
    StreamingMovies: Literal[
        "Yes", "No", "No internet service"
    ]

    # Account information
    Contract: Literal[
        "Month-to-month", "One year", "Two year"
    ]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]

    # Billing information
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


class CreditRiskInput(BaseModel):
    age: int = Field(ge=18, le=100)
    income: float = Field(gt=0)
    loan_amount: float = Field(gt=0)
    loan_term: Literal[12, 24, 36, 48, 60]
    credit_score: int = Field(ge=300, le=850)
    employment_years: int = Field(ge=0, le=50)
    existing_loans: int = Field(ge=0, le=20)
    debt_to_income: float = Field(ge=0, le=2)
    home_ownership: Literal["Rent", "Mortgage", "Own"]
    loan_purpose: Literal["Education", "Medical", "Personal", "Car", "Home"]
    payment_history: Literal["Excellent", "Good", "Fair", "Poor"]
