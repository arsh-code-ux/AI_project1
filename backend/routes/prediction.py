import logging
import pandas as pd

from fastapi import APIRouter, HTTPException, Depends, UploadFile, File
from sqlalchemy.orm import Session

from backend.schemas import CustomerInput, CreditRiskInput
from backend.services.predictor import predict_churn
from backend.services.credit_predictor import predict_credit_risk
from backend.database import get_db
from backend.database_models import PredictionHistory, CreditPredictionHistory


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/prediction",
    tags=["Prediction"]
)


@router.post("/predict")
def predict_customer(
    customer: CustomerInput,
    db: Session = Depends(get_db)
):

    try:
        # Step 1: Convert input into dictionary
        customer_data = customer.model_dump()

        # Step 2: Get ML prediction
        result = predict_churn(customer_data)

        # Step 3: Create database record
        history = PredictionHistory(
            gender=customer_data["gender"],
            tenure=customer_data["tenure"],
            contract=customer_data["Contract"],
            monthly_charges=customer_data["MonthlyCharges"],
            total_charges=customer_data["TotalCharges"],
            churn_prediction=result["churn_prediction"],
            risk_level=result["risk_level"],
            churn_probability=result["churn_probability"],
            customer_data=customer_data
        )

        # Step 4: Save prediction
        db.add(history)
        db.commit()
        db.refresh(history)

        # Step 5: Return response
        return {
            "success": True,
            "prediction_id": history.id,
            "customer_data": customer_data,
            "prediction": result,
            "created_at": history.created_at
        }

    except Exception:
        db.rollback()

        # Log detailed error on backend
        logger.exception("Customer prediction failed")

        # Return safe error message to API user
        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal server error. Please try again later."
        )


@router.get("/history")
def get_prediction_history(db: Session = Depends(get_db)):

    history = (
        db.query(PredictionHistory)
        .order_by(PredictionHistory.created_at.desc())
        .all()
    )

    return {
        "success": True,
        "total_predictions": len(history),
        "predictions": [
            {
                "id": item.id,
                "gender": item.gender,
                "tenure": item.tenure,
                "contract": item.contract,
                "churn_prediction": item.churn_prediction,
                "risk_level": item.risk_level,
                "churn_probability": item.churn_probability,
                "created_at": item.created_at
            }
            for item in history
        ]
    }


@router.post("/predict-batch")
async def predict_batch(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    if not file.filename.endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Please upload a CSV file."
        )

    try:
        # Read and validate CSV file
        contents = await file.read()
        df = pd.read_csv(pd.compat.StringIO(contents.decode("utf-8")))

        # Check for required columns
        required_columns = {"gender", "tenure", "Contract", "MonthlyCharges", "TotalCharges"}
        missing_columns = required_columns - set(df.columns)

        if missing_columns:
            raise HTTPException(
                status_code=400,
                detail=f"Missing columns in the CSV file: {', '.join(missing_columns)}"
            )

        # Make predictions
        predictions = []
        for _, row in df.iterrows():
            customer_data = row.to_dict()
            result = predict_churn(customer_data)

            # Save to history
            history = PredictionHistory(
                gender=customer_data["gender"],
                tenure=customer_data["tenure"],
                contract=customer_data["Contract"],
                monthly_charges=customer_data["MonthlyCharges"],
                total_charges=customer_data["TotalCharges"],
                churn_prediction=result["churn_prediction"],
                risk_level=result["risk_level"],
                churn_probability=result["churn_probability"],
                customer_data=customer_data
            )
            db.add(history)
            predictions.append({
                "prediction_id": history.id,
                "customer_data": customer_data,
                "prediction": result
            })

        db.commit()

        return {
            "success": True,
            "predictions": predictions
        }

    except Exception:
        db.rollback()
        logger.exception("Batch prediction failed")
        raise HTTPException(
            status_code=500,
            detail="Batch prediction failed due to an internal server error. Please try again later."
        )


@router.post("/batch")
def predict_batch(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")

    try:
        data = pd.read_csv(file.file)
    except Exception:
        raise HTTPException(status_code=400, detail="The uploaded file could not be read as CSV.")

    required_fields = set(CustomerInput.model_fields.keys())
    missing_fields = sorted(required_fields - set(data.columns))

    if missing_fields:
        raise HTTPException(
            status_code=422,
            detail=f"Missing required CSV columns: {', '.join(missing_fields)}"
        )

    results = []
    errors = []

    for index, row in data.iterrows():
        try:
            customer = CustomerInput.model_validate(row.where(pd.notna(row), None).to_dict())
            result = predict_churn(customer.model_dump())
            results.append({
                "row": index + 2,
                "risk_level": result["risk_level"],
                "churn_probability": result["churn_probability"],
                "churn_prediction": result["churn_prediction"]
            })
        except Exception as exc:
            errors.append({"row": index + 2, "error": str(exc)})

    return {
        "success": True,
        "total_rows": len(data),
        "successful_predictions": len(results),
        "failed_rows": len(errors),
        "results": results,
        "errors": errors
    }


@router.post("/credit/predict")
def predict_credit(applicant: CreditRiskInput, db: Session = Depends(get_db)):
    try:
        applicant_data = applicant.model_dump()
        result = predict_credit_risk(applicant_data)

        history = CreditPredictionHistory(
            age=applicant_data["age"],
            income=applicant_data["income"],
            loan_amount=applicant_data["loan_amount"],
            credit_score=applicant_data["credit_score"],
            debt_to_income=applicant_data["debt_to_income"],
            loan_default_prediction=result["loan_default_prediction"],
            risk_level=result["risk_level"],
            default_probability=result["default_probability"],
            applicant_data=applicant_data
        )
        db.add(history)
        db.commit()
        db.refresh(history)

        return {
            "success": True,
            "prediction_id": history.id,
            "applicant_data": applicant_data,
            "prediction": result,
            "created_at": history.created_at
        }
    except Exception:
        db.rollback()
        logger.exception("Credit-risk prediction failed")
        raise HTTPException(status_code=500, detail="Credit-risk prediction failed. Please try again later.")


@router.get("/credit/history")
def get_credit_history(db: Session = Depends(get_db)):
    history = db.query(CreditPredictionHistory).order_by(CreditPredictionHistory.created_at.desc()).all()
    return {
        "success": True,
        "total_predictions": len(history),
        "predictions": [
            {
                "id": item.id,
                "age": item.age,
                "income": item.income,
                "loan_amount": item.loan_amount,
                "credit_score": item.credit_score,
                "debt_to_income": item.debt_to_income,
                "loan_default_prediction": item.loan_default_prediction,
                "risk_level": item.risk_level,
                "default_probability": item.default_probability,
                "created_at": item.created_at
            }
            for item in history
        ]
    }
