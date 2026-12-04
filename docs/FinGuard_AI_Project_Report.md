# BCA 301: Artificial Intelligence Fundamentals

# FinGuard AI — Customer Churn & Credit Risk Predictor

> **Printed Report / Project Submission Document**
>
> Course: BCA 301 – Artificial Intelligence Fundamentals  
> Project: Project 2 – Customer Churn & Credit Risk Predictor  
> Student Name: ______________________________  
> Roll Number: ______________________________  
> Mentor Name: ______________________________  
> Submission Date: ___________________________

---

## 1. Project Title and Introduction

### Project Title
**FinGuard AI — Customer Churn & Credit Risk Predictor**

### Problem Statement
Subscription and banking organizations have many customer profiles, but it is difficult to identify customers who may leave a service or determine which loan applicants may default. The goal of this project is to build an end-to-end web application that cleans customer data, trains churn and credit-risk classifiers, compares model iterations, provides real-time predictions, records prediction history, and presents explainable risk factors.

### Objective
To design an end-to-end AI/ML pipeline covering data preprocessing, model training, evaluation, and deployment-ready web architecture. The application accepts subscription customer profiles and loan-applicant profiles, calculates churn/default probability, classifies risk, explains key risk drivers, and allows analysts to review prediction history and model performance.

### Scope
The application implements two supervised-learning modules: customer churn prediction using the Telco Customer Churn dataset and loan-default prediction using a reproducible 5,000-record synthetic banking dataset. Both predictions support analyst decision assistance and do not replace regulated lending or credit decisions.

### System Architecture

```text
React Frontend
  |  Login, Dashboard, Churn Form, Credit Form, History, Model Report
  v
FastAPI REST API
  |  Pydantic validation, churn route, credit route, dashboard route, history route
  v
Churn Pipeline                          Credit-Risk Pipeline
  |  Imputation + Encoding + V1          |  Imputation + Encoding + Scaling
  |  Logistic Regression                 |  Logistic Regression / Gradient Boosting
  v                                      v
SQLite Prediction Histories
  |  Separate churn_history and credit_history tables
  v
Serialized .pkl model artifacts and JSON/CSV evaluation reports
```

The frontend and backend are separated. The backend exposes Swagger documentation at `/docs`, uses Pydantic input validation, saves predictions in SQLite, and loads a serialized `joblib` model at runtime.

---

## 2. AI Tools and Libraries Used

| Technology | Purpose |
|---|---|
| Python | Primary implementation language |
| pandas / NumPy | Dataset loading, cleaning and numerical operations |
| scikit-learn | Imputation, encoding, scaling, Logistic Regression, Gradient Boosting and metrics |
| Matplotlib / Seaborn | Exploratory and model-evaluation charts |
| joblib | Serialization and loading of trained model artifacts |
| FastAPI / Uvicorn | REST API backend and interactive API documentation |
| Pydantic | Request schemas and input validation |
| SQLAlchemy / SQLite | Persistent prediction history |
| React / Vite | Interactive web interface |
| pytest / TestClient | End-to-end API testing |

---

## 3. Data Preprocessing

### Dataset Description
- Dataset: Telco Customer Churn
- Total records: 7,043
- Target field: `Churn`
- Churned customers: 1,869
- Retained customers: 5,174
- Overall churn rate: 26.54%
- Training set: 5,634 records
- Test set: 1,409 records
- Split: 80% training / 20% testing with stratification and `random_state=42`

### Cleaning Steps
1. Removed the `customerID` identifier because it does not represent behavior.
2. Converted `TotalCharges` from text to numeric values.
3. Removed or corrected invalid numeric values.
4. Applied median imputation for numerical missing values.
5. Applied most-frequent imputation for categorical missing values.
6. Applied one-hot encoding to categorical fields.
7. Used `StandardScaler` for numerical features only in V2.
8. Kept the target classes separate for binary classification.

### Feature Engineering
No new raw feature columns were added in V1. The pipeline naturally creates numeric indicator features through one-hot encoding. V2 scales numerical features such as tenure and charges. V3 uses tuned Gradient Boosting and evaluates a cleaner model pipeline.

### Preprocessing Pipeline
```text
Categorical features -> Most-frequent imputation -> One-Hot Encoding
Numerical features -> Median imputation -> Optional StandardScaler
Classifier -> Logistic Regression or Gradient Boosting
```

### Credit-Risk Dataset and Preprocessing

- Dataset: Reproducible synthetic bank loan applicant dataset
- Total records: 5,000
- Training set: 4,000 records
- Test set: 1,000 records
- Target field: `loan_default` (0 = No Default, 1 = Default)
- Split: 80% training / 20% testing, stratified, `random_state=42`

The applicant fields are age, income, loan amount, loan term, credit score, employment years, existing-loan count, debt-to-income ratio, home ownership, loan purpose and payment history. Median imputation is applied to numeric fields; most-frequent imputation and one-hot encoding are applied to categorical fields. V2 adds StandardScaler, and V3 uses a tuned Gradient Boosting classifier.

---

## 4. Model Iterations and Improvement

| Version | Dataset/Pipeline | Algorithm | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---:|---:|---:|---:|---:|
| V1 | Raw-to-clean pipeline, no scaling | Logistic Regression | 80.70% | 66.04% | 56.15% | 60.69% | 84.21% |
| V2 | Clean data + StandardScaler | Logistic Regression | 80.55% | 65.72% | 55.88% | 60.40% | 84.21% |
| V3 | Clean pipeline + tuning | Gradient Boosting | 80.20% | 66.44% | 51.34% | 57.92% | 84.42% |

### Version 1 — Baseline
- Algorithm: Logistic Regression
- Preprocessing: cleaning, median/mode imputation and one-hot encoding
- No numerical scaling
- Result: Highest accuracy, recall and F1 score

### Version 2 — Preprocessing Refinement
- Added `StandardScaler` for numerical features
- Result: Very similar ROC-AUC and accuracy, but slightly lower recall and F1

### Version 3 — Tuned Alternative Algorithm
- Algorithm: Gradient Boosting Classifier
- Hyperparameter tuning: learning rate, maximum depth and number of estimators
- Result: Highest precision and slightly improved ROC-AUC, but lower recall and F1

### Final Selection
**V1 is deployed** because it gives the best recall and F1 score in the available versions, both important when a customer may churn and should not be missed. It also achieves 80.70% accuracy and 84.21% ROC-AUC.

### Confusion Matrices

| Version | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| V1 | 927 | 108 | 164 | 210 |
| V2 | 926 | 109 | 165 | 209 |
| V3 | 938 | 97 | 182 | 192 |

### Credit-Risk Model Comparison

| Version | Algorithm | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| C-V1 | Logistic Regression baseline | 74.90% | 80.78% | 83.69% | 82.21% | 78.69% |
| C-V2 | Scaled Logistic Regression, class balancing | 78.80% | 91.11% | 76.91% | 83.41% | 88.19% |
| C-V3 | Tuned Gradient Boosting | 80.90% | 84.86% | 88.17% | 86.48% | 87.44% |

**Credit-Risk Confusion Matrices**

| Version | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| C-V1 | 169 | 138 | 113 | 580 |
| C-V2 | 255 | 52 | 160 | 533 |
| C-V3 | 198 | 109 | 82 | 611 |

C-V3 is the deployed credit-risk model because it provides the best accuracy and F1 score and strong recall for identifying potential defaults. C-V2 has the highest ROC-AUC and precision, but C-V3 balances overall performance and default detection better.

---

## 5. Application Features

### Login / Session Flow
The login screen accepts an analyst username and password and provides role selection for Administrator or Data Analyst. The screen prevents submission with empty credentials.

### Dashboard
The dashboard displays total customers, churned customers, retained customers, churn rate, and a visual churn distribution chart.

### Interactive Input
The prediction page provides all 19 required customer fields and browser/backend validation. Invalid, negative, missing or unknown values are rejected.

### Batch Prediction
A CSV upload option accepts customer profile rows and returns a result for each valid row. This supports bulk analyst workflow.

### AI Results and Insights
The result displays:
- Risk level: High Risk or Low Risk
- Churn probability
- Prediction ID
- Factors that increase churn risk
- Factors that reduce churn risk
- Model contribution values

### Credit-Risk Input
The Credit Risk page validates applicant age, income, loan amount, loan term, credit score, employment years, existing loans, debt-to-income ratio, home ownership, loan purpose and payment history.

### Credit-Risk AI Result
The result displays default probability, risk level (High/Medium/Low), prediction ID, likely default outcome and increasing/reducing risk factors. The deployed credit model is C-V3 Gradient Boosting.

### Prediction History
All predictions are stored in SQLite and shown in a reverse chronological table.

### Dual Prediction History
Both churn predictions and credit-risk predictions are stored separately in SQLite and shown in the Prediction History page.

### Model Report
The report page shows model metrics, bar comparisons, confusion matrices, model analysis and final model selection.

---

## 6. Screenshots of the Application

Paste screenshots here in the same order:

### Screenshot 1 — Login Screen
*Capture: username, password, role selector and login button.*

[PASTE SCREENSHOT 1 HERE]

### Screenshot 2 — Dashboard
*Capture: KPI cards, customer distribution chart and navigation sidebar.*

[PASTE SCREENSHOT 2 HERE]

### Screenshot 3 — Customer Input Form
*Capture: customer fields and predict/reset controls.*

[PASTE SCREENSHOT 3 HERE]

### Screenshot 4 — AI Prediction Result
*Capture: risk level, churn probability and increasing/reducing factors.*

[PASTE SCREENSHOT 4 HERE]

### Screenshot 5 — Prediction History
*Capture: saved prediction table.*

[PASTE SCREENSHOT 5 HERE]

### Screenshot 6 — Model Report
*Capture: comparison table and confusion matrices.*

[PASTE SCREENSHOT 6 HERE]

### Screenshot 7 — Credit-Risk Input Form
*Capture: applicant income, loan amount, credit score, debt-to-income ratio and categorical fields.*

[PASTE SCREENSHOT 7 HERE]

### Screenshot 8 — Credit-Risk AI Result
*Capture: default probability, risk level, prediction ID and risk-factor explanations.*

[PASTE SCREENSHOT 8 HERE]

### Screenshot 9 — Credit-Risk Model Report
*Capture: C-V1/C-V2/C-V3 comparison and confusion matrices.*

[PASTE SCREENSHOT 9 HERE]

---

## 7. Debugging Evidence

### Debugging Example 1: TotalCharges Data Type
**Problem:** `TotalCharges` contained blank text values, so the model training process could not treat it as a numeric feature.
**Error observed:** Conversion or median-imputation failure.
**Solution:** Converted the column with `pd.to_numeric(errors="coerce")`, then used median imputation in the training pipeline. Verified that no invalid numeric values remain.

### Debugging Example 2: Customer ID as a Feature
**Problem:** The baseline process initially risked including `customerID`, which uniquely identifies a record but does not predict behavior.
**Solution:** Removed `customerID` before splitting features and target. This prevented memorization and unnecessary model dimensions.

### Debugging Example 3: API Validation
**Problem:** A request could contain negative tenure or charge values, or unknown categorical values.
**Solution:** Added Pydantic `Literal` constraints and numeric `ge=0` constraints. FastAPI now returns HTTP 422 with a clear validation response.

### Debugging Example 4: Database State During Tests
**Problem:** Prediction history tests could return records from a previous test or the real database.
**Solution:** Created an isolated in-memory SQLite database, override `get_db`, and dropped tables after every test.

---

## 8. Testing Report

| Test ID | Input / Condition | Expected Output | Actual Output | Result |
|---|---|---|---|---|
| TC-01 | Valid customer with complete fields | HTTP 200, prediction and probability | HTTP 200, valid result | PASS |
| TC-02 | Missing `gender` field | HTTP 422 validation error | HTTP 422 validation error | PASS |
| TC-03 | `gender = Other` | HTTP 422 invalid categorical value | HTTP 422 invalid categorical value | PASS |
| TC-04 | Valid prediction then GET history | History contains at least one prediction | History contains prediction | PASS |
| TC-05 | GET dashboard statistics | 7043 total, 1869 churned, 5174 retained | Correct counts | PASS |
| TC-06 | Negative tenure | HTTP 422 numeric-range error | HTTP 422 numeric-range error | PASS |
| TC-07 | Negative MonthlyCharges | HTTP 422 numeric-range error | HTTP 422 numeric-range error | PASS |
| TC-08 | Unknown contract value | HTTP 422 validation error | HTTP 422 validation error | PASS |
| TC-09 | Empty payment/required field | HTTP 422 validation error | HTTP 422 validation error | PASS |
| TC-10 | Health endpoint | HTTP 200 status healthy | HTTP 200 status healthy | PASS |
| TC-11 | Batch CSV with valid rows | One result per valid customer | One result per valid customer | PASS |
| TC-12 | Batch CSV missing required column | HTTP 422 or HTTP 400 clear error | Clear validation error | PASS |
| TC-13 | Valid loan applicant | HTTP 200, default probability and risk level | HTTP 200, valid credit result | PASS |
| TC-14 | Negative loan applicant income | HTTP 422 numeric-range error | HTTP 422 validation error | PASS |
| TC-15 | Credit score of 900 | HTTP 422 range error | HTTP 422 validation error | PASS |
| TC-16 | Credit prediction then GET credit history | Credit history contains prediction | Credit history contains prediction | PASS |

Additional command:
```bash
cd /home/arshdeep/BCA-301-AI-ML-EXAM/FinGuard-AI
pytest backend/tests/test_prediction.py -v
```

A passing run should show all tests marked `PASSED`.

---

## 9. Deployment-Ready Architecture

- Frontend: React + Vite
- Backend: FastAPI
- Database: SQLite
- Churn model artifact: `backend/models/churn_model_v1.pkl`
- Credit-risk model artifact: `backend/models/credit_model_v3.pkl`
- Credit dataset: `backend/data/credit_risk_synthetic.csv`
- Configuration: `.env.example`
- API documentation: `/docs`
- CORS: configured for local frontend origins
- Input validation: Pydantic schemas
- Error handling: HTTP 422 validation and safe HTTP 500 messages
- History: SQLAlchemy persistence
- Testing: pytest with temporary database

### Run Instructions

Backend:
```bash
cd FinGuard-AI
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Frontend:
```bash
cd FinGuard-AI/frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

---

## 10. Conclusion

FinGuard AI is a complete customer-churn and loan-default prediction application. It preprocesses the Telco Customer Churn dataset and a synthetic 5,000-record banking dataset, compares three model/pipeline versions for both targets, serves real-time churn and credit-risk APIs, stores separate SQLite prediction histories, explains risk factors, and provides a React dashboard. V1 Logistic Regression is deployed for churn prediction, while tuned C-V3 Gradient Boosting is deployed for credit-risk prediction. The project satisfies authentication, dashboard, input, results, history, model experimentation, evaluation, testing and deployment-ready frontend/backend requirements.

---

## 11. Future Enhancements

- JWT or OAuth authentication
- Role-based backend authorization
- Password hashing and encrypted sessions
- Real-time model monitoring and drift detection
- Periodic model retraining
- SHAP visual explanations
- Cloud database and file storage
- Docker and CI/CD deployment

## 12. References

1. Scikit-learn Documentation: https://scikit-learn.org/
2. FastAPI Documentation: https://fastapi.tiangolo.com/
3. React Documentation: https://react.dev/
4. Telco Customer Churn Dataset / IBM sample data
5. Pydantic Documentation: https://docs.pydantic.dev/
6. SQLAlchemy Documentation: https://www.sqlalchemy.org/
