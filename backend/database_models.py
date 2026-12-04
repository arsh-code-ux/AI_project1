from sqlalchemy import Column, Integer, Float, String, DateTime, JSON
from datetime import datetime, timezone

from backend.database import Base


class PredictionHistory(Base):

    __tablename__ = "prediction_history"

    id = Column(Integer, primary_key=True, index=True)

    gender = Column(String)
    tenure = Column(Integer)
    contract = Column(String)

    monthly_charges = Column(Float)
    total_charges = Column(Float)

    churn_prediction = Column(Integer)
    risk_level = Column(String)
    churn_probability = Column(Float)

    customer_data = Column(JSON)

    created_at = Column(
        DateTime,
        default=lambda: datetime.now(timezone.utc)
    )


class CreditPredictionHistory(Base):

    __tablename__ = "credit_prediction_history"

    id = Column(Integer, primary_key=True, index=True)
    age = Column(Integer)
    income = Column(Float)
    loan_amount = Column(Float)
    credit_score = Column(Integer)
    debt_to_income = Column(Float)
    loan_default_prediction = Column(Integer)
    risk_level = Column(String)
    default_probability = Column(Float)
    applicant_data = Column(JSON)

    created_at = Column(
        DateTime,
        default=lambda: datetime.now(timezone.utc)
    )
