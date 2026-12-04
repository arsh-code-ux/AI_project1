import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / "data"
MODEL_DIR = BASE / "models"
REPORT_DIR = BASE / "reports"
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

np.random.seed(42)
count = 5000

age = np.random.randint(21, 70, count)
income = np.clip(np.random.normal(52000, 22000, count), 12000, 180000).round(0)
loan_amount = np.clip(np.random.normal(15000, 9000, count), 1000, 60000).round(0)
loan_term = np.random.choice([12, 24, 36, 48, 60], count)
credit_score = np.clip(np.random.normal(670, 70, count), 300, 850).round().astype(int)
employment_years = np.clip(np.random.poisson(7, count), 0, 40)
existing_loans = np.random.choice([0, 1, 2, 3, 4], count, p=[0.38, 0.34, 0.17, 0.08, 0.03])
home_ownership = np.random.choice(["Rent", "Mortgage", "Own"], count, p=[0.42, 0.48, 0.10])
loan_purpose = np.random.choice(["Education", "Medical", "Personal", "Car", "Home"], count)
payment_history = np.random.choice(["Excellent", "Good", "Fair", "Poor"], count, p=[0.35, 0.35, 0.20, 0.10])
debt_to_income = np.clip((loan_amount / np.maximum(income, 1) + existing_loans * 0.08 + np.random.normal(0.12, 0.07, count)), 0.02, 0.95)

default_score = (
    1.8 * (debt_to_income - 0.25)
    - 0.012 * (credit_score - 650)
    + 0.035 * (loan_amount / 1000)
    - 0.025 * employment_years
    + np.where(payment_history == "Poor", 1.2, np.where(payment_history == "Fair", 0.55, 0))
    + np.random.normal(0, 0.8, count)
)
default_probability = 1 / (1 + np.exp(-default_score))
default = (default_probability > 0.52).astype(int)

frame = pd.DataFrame({
    "age": age,
    "income": income,
    "loan_amount": loan_amount,
    "loan_term": loan_term,
    "credit_score": credit_score,
    "employment_years": employment_years,
    "existing_loans": existing_loans,
    "debt_to_income": debt_to_income.round(3),
    "home_ownership": home_ownership,
    "loan_purpose": loan_purpose,
    "payment_history": payment_history,
    "loan_default": default
})

csv_path = DATA_DIR / "credit_risk_synthetic.csv"
frame.to_csv(csv_path, index=False)

X = frame.drop(columns=["loan_default"])
y = frame["loan_default"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)

numeric = ["age", "income", "loan_amount", "loan_term", "credit_score", "employment_years", "existing_loans", "debt_to_income"]
categorical = ["home_ownership", "loan_purpose", "payment_history"]

numeric_v1 = Pipeline([("imputer", SimpleImputer(strategy="median"))])
categorical_v1 = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore"))])
pre_v1 = ColumnTransformer([("numeric", numeric_v1, numeric), ("categorical", categorical_v1, categorical)])
v1 = Pipeline([("preprocessing", pre_v1), ("classifier", LogisticRegression(max_iter=1000, random_state=42))])

numeric_v2 = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
pre_v2 = ColumnTransformer([("numeric", numeric_v2, numeric), ("categorical", categorical_v1, categorical)])
v2 = Pipeline([("preprocessing", pre_v2), ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))])

pre_v3 = ColumnTransformer([
    ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric),
    ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore"))]), categorical)
])
v3 = Pipeline([("preprocessing", pre_v3), ("classifier", GradientBoostingClassifier(random_state=42))])

search = GridSearchCV(v3, {"classifier__n_estimators": [100, 150], "classifier__learning_rate": [0.05, 0.1], "classifier__max_depth": [2, 3]}, cv=3, scoring="f1", n_jobs=-1)

reports = {}
for version, model in [("V1", v1), ("V2", v2), ("V3", search)]:
    model.fit(X_train, y_train)
    final_model = model.best_estimator_ if hasattr(model, "best_estimator_") else model
    predictions = final_model.predict(X_test)
    probabilities = final_model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, predictions)
    report = {
        "version": version,
        "dataset": "Synthetic bank loan applicant dataset",
        "algorithm": "Logistic Regression" if version != "V3" else "Tuned Gradient Boosting",
        "train_size": len(X_train),
        "test_size": len(X_test),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "confusion_matrix": cm.tolist(),
        "best_parameters": getattr(model, "best_params_", {})
    }
    reports[version] = report
    joblib.dump(final_model, MODEL_DIR / f"credit_model_{version.lower()}.pkl")
    with open(REPORT_DIR / f"credit_{version.lower()}_metrics.json", "w") as file:
        json.dump(report, file, indent=2)

pd.DataFrame(reports.values()).to_csv(REPORT_DIR / "credit_model_comparison.csv", index=False)
print(json.dumps(reports, indent=2))
