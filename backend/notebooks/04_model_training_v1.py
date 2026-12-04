import json
from pathlib import Path

import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "telco_customer_churn.csv"
MODEL_PATH = BASE_DIR / "models" / "churn_model_v1.pkl"
REPORT_PATH = BASE_DIR / "reports" / "v1_metrics.json"

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)


# 1. Load original raw dataset
df = pd.read_csv(RAW_DATA_PATH)

print("Raw dataset shape:", df.shape)


# 2. Remove unique customer identifier
df = df.drop(columns=["customerID"])


# 3. Convert TotalCharges into numeric values
# Blank spaces will become NaN and will be handled by the imputer.
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)


# 4. Separate input features and target
X = df.drop(columns=["Churn"])
y = df["Churn"].map({"No": 0, "Yes": 1})

if y.isnull().any():
    raise ValueError("Unexpected values found in Churn column.")

# Identify numerical and categorical columns
numeric_features = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

categorical_features = [
    column for column in X.columns
    if column not in numeric_features
]


# 5. Preprocessing required for raw data
# No StandardScaler is used in V1.

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# 6. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# 7. Baseline Logistic Regression model
model = Pipeline(
    steps=[
        ("preprocessing", preprocessor),
        ("classifier", LogisticRegression(max_iter=10000))
    ]
)


# 8. Train model
model.fit(X_train, y_train)


# 9. Predictions
y_pred = model.predict(X_test)
y_probability = model.predict_proba(X_test)[:, 1]


# 10. Evaluation
metrics = {
    "version": "V1",
    "algorithm": "Logistic Regression",
    "dataset": "Original raw Telco Customer Churn dataset",
    "preprocessing": [
        "Removed customerID",
        "Converted TotalCharges to numeric",
        "Median imputation for numerical missing values",
        "Most frequent imputation for categorical missing values",
        "One-Hot Encoding for categorical features",
        "No feature scaling",
        "No feature engineering"
    ],
    "train_size": int(len(X_train)),
    "test_size": int(len(X_test)),
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "precision": float(precision_score(y_test, y_pred, zero_division=0)),
    "recall": float(recall_score(y_test, y_pred, zero_division=0)),
    "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
    "roc_auc": float(roc_auc_score(y_test, y_probability)),
    "confusion_matrix": confusion_matrix(
        y_test, y_pred, labels=[0, 1]
    ).tolist(),
    "classification_report": classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["No Churn", "Churn"],
        output_dict=True,
        zero_division=0
    )
}


# 11. Save model and metrics
joblib.dump(model, MODEL_PATH)

with open(REPORT_PATH, "w") as file:
    json.dump(metrics, file, indent=4)


# 12. Display results
print("\nV1 MODEL TRAINING COMPLETED")
print("--------------------------------")
print("Algorithm: Logistic Regression")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Accuracy:", round(metrics["accuracy"] * 100, 2), "%")
print("Precision:", round(metrics["precision"] * 100, 2), "%")
print("Recall:", round(metrics["recall"] * 100, 2), "%")
print("F1 Score:", round(metrics["f1_score"] * 100, 2), "%")
print("ROC-AUC:", round(metrics["roc_auc"] * 100, 2), "%")
print("Confusion Matrix:")
print(metrics["confusion_matrix"])

print("\nModel saved:", MODEL_PATH)
print("Metrics saved:", REPORT_PATH)
