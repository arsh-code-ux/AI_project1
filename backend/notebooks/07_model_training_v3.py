
import pandas as pd
import json
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier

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

MODEL_PATH = BASE_DIR / "models" / "churn_model_v3.pkl"

REPORT_PATH = BASE_DIR / "reports" / "v3_metrics.json"


# Step 2: Load dataset
df = pd.read_csv(DATA_PATH)

X = df.drop("Churn", axis=1)
y = df["Churn"]


# Step 3: Identify categorical and numerical columns
categorical_columns = X.select_dtypes(include=["object"]).columns
numerical_columns = X.select_dtypes(exclude=["object"]).columns


# Step 4: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# Step 5: Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
        ("numerical", "passthrough", numerical_columns)
    ]
)


# Step 6: Create Gradient Boosting pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", GradientBoostingClassifier(random_state=42))
])


# Step 7: Define hyperparameters for tuning
param_grid = {
    "model__n_estimators": [100, 150],
    "model__learning_rate": [0.05, 0.1],
    "model__max_depth": [2, 3]
}


# Step 8: Find the best parameters
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=3,
    scoring="f1",
    n_jobs=-1
)

print("\nTraining V3 model with hyperparameter tuning...")

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_


# Step 9: Make predictions
y_pred = best_model.predict(X_test)
y_probability = best_model.predict_proba(X_test)[:, 1]


# Step 10: Evaluate model
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_probability)

cm = confusion_matrix(y_test, y_pred)


# Step 11: Display results
print("\n========== V3 MODEL RESULTS ==========")

print("Algorithm: Gradient Boosting Classifier")
print("Best Parameters:", grid_search.best_params_)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# Step 12: Save trained model
joblib.dump(best_model, MODEL_PATH)


# Step 13: Save evaluation report
metrics = {
    "version": "V3",
    "algorithm": "Gradient Boosting Classifier",
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "roc_auc": roc_auc,
    "confusion_matrix": cm.tolist(),
    "best_parameters": grid_search.best_params_
}

with open(REPORT_PATH, "w") as file:
    json.dump(metrics, file, indent=4)


print("\nV3 MODEL SAVED AT:")
print(MODEL_PATH)

print("\nV3 METRICS SAVED AT:")
print(REPORT_PATH)
