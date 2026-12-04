import pandas as pd
import joblib
import json

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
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

# Step 1: Define project paths

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "telco_customer_churn_cleaned.csv"

MODEL_PATH = BASE_DIR / "models" / "churn_model_v2.pkl"

REPORT_PATH = BASE_DIR / "reports" / "v2_metrics.json"

# Step 2: Load cleaned dataset

df = pd.read_csv(DATA_PATH)

print("DATASET LOADED")
print("Shape:", df.shape)


# Step 3: seprate input feature and target

X = df.drop(columns=["Churn"])
y = df["Churn"]

print("\nINPUT FEATURES")
print(X.shape)

print("\nTARGET DISTRIBUTION")
print(y.value_counts())

# Step 4: Identify numerical and categorical columns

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

# Step 5: Split the dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTRAINING DATA:", X_train.shape)
print("TESTING DATA:", X_test.shape)

# Step 6: Create preprocessing transformer

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_columns
        ),
        (
            "numerical",
            StandardScaler(),
            numerical_columns
        )
    ]
)

# Step 7: Create V2 model

model = Pipeline(
    steps=[
        ("preprocessing", preprocessor),
        (
            "classifier",
            LogisticRegression(max_iter=2000)
        )
    ]
)

# Step 8: Train the model

print("\nTRAINING V2 MODEL...")

model.fit(X_train, y_train)

print("MODEL TRAINING COMPLETED!")

# Step 9: Make predictions

y_pred = model.predict(X_test)

y_probability = model.predict_proba(X_test)[:, 1]

# Step 10: Calculate evaluation metrics

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_probability)

# Step 11: Display results

print("\n========== V2 MODEL EVALUATION ==========")

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("ROC-AUC:", round(roc_auc, 4))

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

print("\nCONFUSION MATRIX")
print(cm)

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

# Step 12: Save V2 model

joblib.dump(model, MODEL_PATH)

print("\nMODEL SAVED AT:")
print(MODEL_PATH)

# Step 13: Save evaluation report

metrics = {
    "version": "V2",
    "algorithm": "Logistic Regression with StandardScaler",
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

print("\nV2 COMPLETED SUCCESSFULLY!")