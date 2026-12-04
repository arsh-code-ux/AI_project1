from html import unescape
import joblib
import pandas as pd
from pathlib import Path

# Get project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "churn_model_v1.pkl"

# Load trained model
model = joblib.load(MODEL_PATH)


def get_risk_drivers(input_df):
    """
    Calculate feature contributions using the trained
    Logistic Regression model.
    """
    preprocessor = model.named_steps["preprocessing"]
    classifier = model.named_steps["classifier"]

    transformed_data = preprocessor.transform(input_df)

    if hasattr(transformed_data, "toarray"):
        transformed_data = transformed_data.toarray()

    feature_names = preprocessor.get_feature_names_out()
    coefficients = classifier.coef_[0]

    contributions = transformed_data[0] * coefficients

    increasing = []
    reducing = []

    for name, contribution in zip(feature_names, contributions):

        contribution = float(contribution)

        # Ignore features with almost zero contribution
        if abs(contribution) < 0.0001:
            continue

        clean_name = name.split("__", 1)[-1]

        if "_" in clean_name:
            first_part, remaining = clean_name.split("_", 1)
            clean_name = f"{first_part}: {remaining}"

        clean_name = clean_name.replace("_", " ")
        clean_name = unescape(clean_name)

        feature_info = {
            "feature": clean_name,
            "contribution": round(contribution, 3)
        }

        if contribution > 0:
            increasing.append(feature_info)
        else:
            reducing.append(feature_info)

    increasing.sort(
        key=lambda item: item["contribution"],
        reverse=True
    )

    reducing.sort(
        key=lambda item: item["contribution"]
    )

    return {
        "increasing": increasing[:3],
        "reducing": reducing[:3]
    }


def predict_churn(customer_data):

    # Convert customer data into DataFrame
    input_df = pd.DataFrame([customer_data])

    # Predict churn
    prediction = model.predict(input_df)[0]

    # Get churn probability
    probabilities = model.predict_proba(input_df)[0]
    churn_probability = float(probabilities[1])

    # Generate risk level
    result = "High Risk" if prediction == 1 else "Low Risk"

    # Calculate actual model feature contributions
    risk_drivers = get_risk_drivers(input_df)

    return {
        "churn_prediction": int(prediction),
        "risk_level": result,
        "churn_probability": round(churn_probability * 100, 2),
        "risk_drivers": risk_drivers
    }
