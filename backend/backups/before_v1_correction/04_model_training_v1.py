
# ==========================================
# FINGUARD AI - MODEL VERSION 1
# Baseline Logistic Regression
# ==========================================

# Step 1: Import libraries

import pandas as pd
import joblib
import json

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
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


# Step 2: Define project paths

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "telco_customer_churn_cleaned.csv"

MODEL_PATH = BASE_DIR / "models" / "churn_model_v1.pkl"

REPORT_PATH = BASE_DIR / "reports" / "v1_metrics.json"


# Step 3: Load cleaned dataset

df = pd.read_csv(DATA_PATH)

print("DATASET LOADED")
print("Shape:", df.shape)


# Step 4: Separate input features and target

X = df.drop(columns=["Churn"])

y = df["Churn"]


print("\nINPUT FEATURES")
print(X.shape)

print("\nTARGET DISTRIBUTION")
print(y.value_counts())


# Step 5: Identify numerical and categorical columns

numerical_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

print("\nNUMERICAL COLUMNS")
print(numerical_columns)

print("\nCATEGORICAL COLUMNS")
print(categorical_columns)


# Step 6: Split data into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTRAINING DATA:", X_train.shape)
print("TESTING DATA:", X_test.shape)


# Step 7: Create preprocessing transformer

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_columns
        )
    ],
    remainder="passthrough"
)


# Step 8: Create Logistic Regression model

model = Pipeline(
    steps=[
        ("preprocessing", preprocessor),
        (
            "classifier",
            LogisticRegression(max_iter=1000)
        )
    ]
)


# Step 9: Train the model

print("\nTRAINING V1 MODEL...")

model.fit(X_train, y_train)

print("MODEL TRAINING COMPLETED!")


# Step 10: Make predictions

y_pred = model.predict(X_test)

y_probability = model.predict_proba(X_test)[:, 1]


# Step 11: Calculate evaluation metrics

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

roc_auc = roc_auc_score(
    y_test, y_probability
)


# Step 12: Display evaluation results

print("\n========== V1 MODEL EVALUATION ==========")

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("ROC-AUC:", round(roc_auc, 4))

print("\nCONFUSION MATRIX")

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

print(cm)

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# Step 13: Save trained model

joblib.dump(model, MODEL_PATH)

print("\nMODEL SAVED AT:")
print(MODEL_PATH)


# Step 14: Save evaluation metrics

metrics = {
    "version": "V1",
    "algorithm": "Logistic Regression",
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "roc_auc": float(roc_auc),
    "confusion_matrix": cm.tolist()
}

with open(REPORT_PATH, "w") as file:
    json.dump(metrics, file, indent=4)

print("\nEVALUATION REPORT SAVED AT:")
print(REPORT_PATH)

print("\nV1 COMPLETED SUCCESSFULLY!")
