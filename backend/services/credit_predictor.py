import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "credit_model_v3.pkl"
model = joblib.load(MODEL_PATH)


def predict_credit_risk(applicant_data):
    input_df = pd.DataFrame([applicant_data])
    prediction = int(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)[0]
    default_probability = float(probabilities[1])

    if default_probability >= 0.70:
        risk_level = "High Risk"
    elif default_probability >= 0.40:
        risk_level = "Medium Risk"
    else:
        risk_level = "Low Risk"

    preprocessor = model.named_steps["preprocessing"]
    transformed = preprocessor.transform(input_df)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    classifier = model.named_steps["classifier"]
    names = preprocessor.get_feature_names_out()
    if hasattr(classifier, "coef_"):
        coefficients = classifier.coef_[0]
        contributions = transformed[0] * coefficients
    else:
        importances = classifier.feature_importances_
        contributions = transformed[0] * importances

    ranked = sorted(
        ({"feature": str(name).split("__")[-1].replace("_", " "), "contribution": round(float(value), 3)}
         for name, value in zip(names, contributions)),
        key=lambda item: item["contribution"], reverse=True
    )

    increasing = [item for item in ranked if item["contribution"] > 0][:3]
    reducing = sorted([item for item in ranked if item["contribution"] < 0], key=lambda item: item["contribution"])[:3]

    return {
        "loan_default_prediction": prediction,
        "risk_level": risk_level,
        "default_probability": round(default_probability * 100, 2),
        "risk_drivers": {"increasing": increasing, "reducing": reducing}
    }
