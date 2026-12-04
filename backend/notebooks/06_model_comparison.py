import json
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "reports"

REPORT_PATHS = [
    REPORT_DIR / "v1_metrics.json",
    REPORT_DIR / "v2_metrics.json",
    REPORT_DIR / "v3_metrics.json"
]

# Details verified from the training scripts and their outputs
MODEL_DETAILS = {
    "V1": {
        "dataset": "Original raw Telco Customer Churn dataset",
        "preprocessing": (
            "Remove customerID; convert TotalCharges to numeric; "
            "median imputation for numeric values; most-frequent "
            "imputation for categorical values; One-Hot Encoding; "
            "no scaling; no feature engineering"
        ),
        "train_size": 5634,
        "test_size": 1409,
        "split": "80:20 stratified, random_state=42"
    },
    "V2": {
        "dataset": "Cleaned Telco Customer Churn dataset",
        "preprocessing": (
            "One-Hot Encoding for categorical features; "
            "StandardScaler for numerical features"
        ),
        "train_size": 5634,
        "test_size": 1409,
        "split": "80:20 stratified, random_state=42"
    },
    "V3": {
        "dataset": "Cleaned Telco Customer Churn dataset",
        "preprocessing": (
            "One-Hot Encoding for categorical features; "
            "numerical features passed through without scaling; "
            "GridSearchCV hyperparameter tuning"
        ),
        "train_size": 5634,
        "test_size": 1409,
        "split": "80:20 stratified, random_state=42"
    }
}

reports = []

for path in REPORT_PATHS:
    with open(path, "r") as file:
        report = json.load(file)

    version = report["version"]
    report.update(MODEL_DETAILS[version])
    reports.append(report)

comparison = pd.DataFrame(reports)

columns = [
    "version",
    "algorithm",
    "dataset",
    "preprocessing",
    "split",
    "train_size",
    "test_size",
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc",
    "confusion_matrix",
    "best_parameters"
]

comparison = comparison[columns]

OUTPUT_PATH = REPORT_DIR / "model_comparison.csv"
comparison.to_csv(OUTPUT_PATH, index=False)

print("\n========== COMPLETE MODEL COMPARISON ==========")

print(
    comparison[
        [
            "version",
            "algorithm",
            "train_size",
            "test_size",
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "roc_auc"
        ]
    ].to_string(index=False)
)

print("\nMODEL PREPROCESSING DETAILS")

for report in reports:
    print(f"\n{report['version']} - {report['algorithm']}")
    print("Dataset:", report["dataset"])
    print("Preprocessing:", report["preprocessing"])
    print("Split:", report["split"])

print("\nConfusion Matrices")

for report in reports:
    print(report["version"], ":", report["confusion_matrix"])

print("\nComparison report saved at:")
print(OUTPUT_PATH)
