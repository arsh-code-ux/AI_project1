# BCA 301: Artificial Intelligence Fundamentals

# FinGuard AI — Customer Churn & Credit Risk Predictor

**Course:** BCA 301 – Artificial Intelligence Fundamentals  
**Project:** Project 2 – Customer Churn & Credit Risk Predictor  
**Student Name:** ______________________________  
**Roll Number:** ______________________________  
**Mentor Name:** ______________________________  
**Submission Date:** ___________________________

---

## 1. Objective

FinGuard AI is an end-to-end AI/ML web application that predicts:

- Customer churn for a subscription customer
- Loan default risk for a bank loan applicant

The application includes data preprocessing, model training, model comparison, real-time prediction, risk explanations, prediction history and deployment-ready React + FastAPI architecture.

## 2. Problem Statement

Organizations have many customer records but need a reliable system to identify customers likely to leave and loan applicants likely to default. This project performs supervised-learning classification, evaluates at least three model versions, provides probability and confidence results, and displays important risk factors.

The final application provides a dashboard, login system, customer/loan input forms, prediction pages, history records and model reports.

---

## 3. Data Preprocessing

### 3.1 Customer Churn Dataset

- Dataset: Telco Customer Churn
- Total records: 7,043
- Churned customers: 1,869
- Retained customers: 5,174
- Overall churn rate: 26.54%
- Training records: 5,634
- Test records: 1,409
- Train/Test split: 80:20, stratified, `random_state=42`

Preprocessing techniques used:

- Removed `customerID`
- Converted `TotalCharges` to numeric values
- Applied median imputation to numerical missing values
- Applied most-frequent imputation to categorical values
- Converted categories using One-Hot Encoding
- Applied `StandardScaler` in the refined V2 pipeline
- No leakage-prone identifier was used as a model feature

### 3.2 Credit-Risk Dataset

- Dataset: Reproducible synthetic bank loan applicant dataset
- Total applicants: 5,000
- Training records: 4,000
- Test records: 1,000
- Target: `loan_default`
- Train/Test split: 80:20, stratified, `random_state=42`

Applicant fields include age, income, loan amount, loan term, credit score, employment years, existing loans, debt-to-income ratio, home ownership, loan purpose and payment history.

Preprocessing techniques used:

- Median imputation for numerical fields
- Most-frequent imputation for categorical fields
- One-Hot Encoding for categorical fields
- StandardScaler in the C-V2 pipeline
- Gradient Boosting tuning in C-V3

The synthetic credit dataset is disclosed and is intended only for academic demonstration.

---

## 4. Algorithms Used

### 4.1 Churn Prediction

- V1: Logistic Regression baseline
- V2: Logistic Regression with StandardScaler
- V3: GridSearchCV-tuned Gradient Boosting

### 4.2 Credit-Risk Prediction

- C-V1: Logistic Regression baseline
- C-V2: Standard-scaled and class-balanced Logistic Regression
- C-V3: GridSearchCV-tuned Gradient Boosting

### 4.3 Explainability

Risk drivers are calculated from trained model coefficients or feature importance. Increasing and reducing factors are shown in the result page. These factors represent model associations and not proof of causation.

---

## 5. Model Comparison

### 5.1 Customer Churn Models

| Version | Algorithm | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| V1 | Logistic Regression | 80.70% | 66.04% | 56.15% | 60.69% | 84.21% |
| V2 | Logistic Regression + StandardScaler | 80.55% | 65.72% | 55.88% | 60.40% | 84.21% |
| V3 | Tuned Gradient Boosting | 80.20% | 66.44% | 51.34% | 57.92% | 84.44% |

**Churn Confusion Matrices**

| Version | True Negative | False Positive | False Negative | True Positive |
|---|---:|---:|---:|---:|
| V1 | 927 | 108 | 164 | 210 |
| V2 | 926 | 109 | 165 | 209 |
| V3 | 938 | 97 | 182 | 192 |

**Final Churn Model:** V1 Logistic Regression is deployed because it achieved the best recall and F1 score among the churn versions.

### 5.2 Credit-Risk Models

| Version | Algorithm | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| C-V1 | Logistic Regression baseline | 74.90% | 80.78% | 83.69% | 82.21% | 78.69% |
| C-V2 | Scaled balanced Logistic Regression | 78.80% | 91.11% | 76.91% | 83.41% | 88.19% |
| C-V3 | Tuned Gradient Boosting | 80.90% | 84.86% | 88.17% | 86.48% | 87.44% |

**Credit-Risk Confusion Matrices**

| Version | True Negative | False Positive | False Negative | True Positive |
|---|---:|---:|---:|---:|
| C-V1 | 169 | 138 | 113 | 580 |
| C-V2 | 255 | 52 | 160 | 533 |
| C-V3 | 198 | 109 | 82 | 611 |

**Final Credit-Risk Model:** C-V3 tuned Gradient Boosting is deployed because it has the best accuracy and F1 score and strong recall for detecting possible loan defaults.

---

## 6. System Architecture

```text
React Frontend
  |
  | Login, Dashboard, Churn Form, Credit Form,
  | Batch Upload, Prediction History, Model Report
  v
FastAPI REST API
  |
  | Pydantic validation and route handling
  v
Churn Pipeline                  Credit-Risk Pipeline
  |                               |
  | Imputation + Encoding         | Imputation + Encoding + Scaling
  | Logistic Regression / GB      | Logistic Regression / GB
  v                               v
Serialized .pkl/.joblib Models
  |
  v
SQLite Database
  |
  | Separate churn and credit prediction history
  v
JSON/CSV Evaluation Reports
```

---

## 7. AI Tools and Libraries

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| pandas / NumPy | Data loading, cleaning and numerical processing |
| scikit-learn | Preprocessing, training, tuning and evaluation |
| joblib | Model serialization |
| Matplotlib / Seaborn | Dataset and evaluation charts |
| FastAPI / Uvicorn | Backend REST API |
| Pydantic | Input schema and validation |
| SQLAlchemy / SQLite | Persistent prediction history |
| React / Vite | Interactive frontend |
| pytest / TestClient | Automated API testing |

---

## 8. Application Features

### Login / Session Flow

- Username and password fields
- Administrator or Data Analyst role selection
- Empty-login validation
- Demo credentials: `analyst / analyst123`
- Logout support

### Dashboard

- Total customers
- Churned and retained customers
- Churn rate
- Loan applicants
- Loan-default records
- Credit default rate
- Visual customer/churn overview

### Customer Churn Input

The form includes 19 customer fields such as gender, tenure, contract, internet services, monthly charges and total charges.

### Credit-Risk Input

The form includes age, income, loan amount, term, credit score, employment years, existing loans, debt-to-income ratio, home ownership, loan purpose and payment history.

### AI Results

The result page displays:

- Predicted outcome
- Risk level
- Probability score
- Prediction ID
- Increasing risk factors
- Reducing risk factors

### Prediction History

Two history sections are maintained:

- Customer churn predictions
- Credit-risk/loan-default predictions

### Model Report

The report page displays churn metrics, credit metrics, bar charts, comparison tables and confusion-matrix visualizations.

---

## 9. Debugging Evidence

### Problem 1: `TotalCharges` contained blank text values

**Error:** A blank or text value could not be used in median imputation or model fitting.  
**Solution:** Converted the column using `pd.to_numeric(errors="coerce")` and applied median imputation in the training pipeline.

### Problem 2: `customerID` was unnecessary in training

**Error:** Customer ID could add no real predictive relationship and may create noise.  
**Solution:** Removed `customerID` before feature/target separation.

### Problem 3: Invalid API input values

**Error:** Negative charges, invalid categories or missing fields could reach the model.  
**Solution:** Added Pydantic numeric limits and `Literal` category validation. Invalid requests return HTTP 422.

### Problem 4: Tests used the real database

**Error:** Test predictions could remain in production history or affect later test results.  
**Solution:** Added an isolated in-memory SQLite test database and dependency override. Tables are dropped after each test.

### Problem 5: Backend credit-model explanation used V2 coefficients

**Error:** C-V3 is a Gradient Boosting model and does not have logistic-regression coefficients.  
**Solution:** Updated the explanation service to use feature importances when coefficient attributes are unavailable.

### Problem 6: Credit categories differed between frontend and backend

**Error:** Some frontend loan-purpose options were not allowed by the backend schema.  
**Solution:** Aligned frontend and Pydantic options with the same five supported purposes and four payment-history values.

---

## 10. Testing Report

Automated command:

```bash
cd FinGuard-AI
source .venv/bin/activate
python3 -m pytest backend/tests/test_prediction.py -v
```

| Test ID | Input / Condition | Expected Output | Actual Output | Result |
|---|---|---|---|---|
| TC-01 | Valid complete churn customer | HTTP 200; prediction, risk and probability | HTTP 200; valid result | PASS |
| TC-02 | Missing `gender` field | HTTP 422 validation error | HTTP 422 validation error | PASS |
| TC-03 | `gender = Other` | HTTP 422 invalid category | HTTP 422 invalid category | PASS |
| TC-04 | Create prediction and GET history | History contains prediction | History contains prediction | PASS |
| TC-05 | GET dashboard statistics | 7043 total, 1869 churned, 5174 retained | Correct values returned | PASS |
| TC-06 | Negative tenure | HTTP 422 range error | HTTP 422 range error | PASS |
| TC-07 | Negative monthly charges | HTTP 422 range error | HTTP 422 range error | PASS |
| TC-08 | Invalid contract value | HTTP 422 category error | HTTP 422 category error | PASS |
| TC-09 | Empty required payment field | HTTP 422 validation error | HTTP 422 validation error | PASS |
| TC-10 | GET `/health` | HTTP 200; status healthy | HTTP 200; healthy | PASS |
| TC-11 | Valid 19-field CSV row | Successful batch result | Successful result | PASS |
| TC-12 | CSV missing required columns | HTTP 422; missing-column message | HTTP 422; clear message | PASS |
| TC-13 | Valid loan applicant | HTTP 200; default probability and risk | HTTP 200; valid result | PASS |
| TC-14 | Negative applicant income | HTTP 422 range error | HTTP 422 range error | PASS |
| TC-15 | Credit score 900 | HTTP 422 range error | HTTP 422 range error | PASS |
| TC-16 | Create credit prediction and GET history | Credit history contains prediction | Credit history contains prediction | PASS |

**Final automated test result: 16 tests passed.**

---

## 11. Deployment-Ready Architecture

- Frontend: React + Vite
- Backend: FastAPI
- Database: SQLite
- Churn artifact: `backend/models/churn_model_v1.pkl`
- Credit artifact: `backend/models/credit_model_v3.pkl`
- Credit dataset: `backend/data/credit_risk_synthetic.csv`
- API documentation: `/docs`
- Environment template: `.env.example`
- Input validation: Pydantic
- Error handling: HTTP 422 and safe HTTP 500 responses
- Testing: pytest/TestClient with isolated database

### Run the Backend

```bash
cd FinGuard-AI
source .venv/bin/activate
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

### Run the Frontend

```bash
cd FinGuard-AI/frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

---

## 12. Screenshots of the Application

### Screenshot 1 — Login Screen
**Capture:** username, password, role selector and login button.

[PASTE LOGIN SCREENSHOT HERE]

### Screenshot 2 — Dashboard
**Capture:** KPI cards, churn statistics, credit statistics and navigation sidebar.

[PASTE DASHBOARD SCREENSHOT HERE]

### Screenshot 3 — Customer Churn Input
**Capture:** all customer fields and Reset/Predict controls.

[PASTE CHURN INPUT SCREENSHOT HERE]

### Screenshot 4 — Customer Churn Output
**Capture:** risk level, churn probability and prediction ID.

[PASTE CHURN OUTPUT SCREENSHOT HERE]

### Screenshot 5 — Churn Risk Factors
**Capture:** factors increasing risk and factors reducing risk.

[PASTE RISK-FACTORS SCREENSHOT HERE]

### Screenshot 6 — Prediction History
**Capture:** churn history table and credit-history table.

[PASTE HISTORY SCREENSHOT HERE]

### Screenshot 7 — Credit-Risk Input
**Capture:** applicant fields and Predict Loan Default Risk button.

[PASTE CREDIT INPUT SCREENSHOT HERE]

### Screenshot 8 — Credit-Risk Output
**Capture:** default probability, risk level and prediction ID.

[PASTE CREDIT OUTPUT SCREENSHOT HERE]

### Screenshot 9 — Credit-Risk Explanation
**Capture:** factors increasing/reducing loan-default risk.

[PASTE CREDIT EXPLANATION SCREENSHOT HERE]

### Screenshot 10 — Churn Model Report
**Capture:** churn model comparison, graph and confusion matrices.

[PASTE CHURN REPORT SCREENSHOT HERE]

### Screenshot 11 — Credit Model Report
**Capture:** C-V1/C-V2/C-V3 metrics and confusion matrices.

[PASTE CREDIT REPORT SCREENSHOT HERE]

### Screenshot 12 — Terminal Testing
**Capture:** pytest result showing 16 tests passed.

[PASTE TERMINAL TEST SCREENSHOT HERE]

### Screenshot 13 — Folder Structure
**Capture:** backend, frontend, data, models, reports and tests folders.

[PASTE FOLDER-STRUCTURE SCREENSHOT HERE]

### Screenshot 14 — API Documentation
**Capture:** FastAPI Swagger endpoints under `/docs`.

[PASTE API-DOCUMENTATION SCREENSHOT HERE]

---

## 13. Terminal Testing

Run:

```bash
source .venv/bin/activate
python3 -m pytest backend/tests/test_prediction.py -v
npm --prefix frontend run build
```

Paste terminal output showing:

- 16 tests collected
- 16 tests passed
- Frontend build completed successfully

---

## 14. Folder Structure

```text
FinGuard-AI/
├── backend/
│   ├── main.py
│   ├── database.py
│   ├── database_models.py
│   ├── schemas.py
│   ├── routes/
│   ├── services/
│   ├── notebooks/
│   ├── data/
│   │   ├── raw/
│   │   ├── processed/
│   │   └── credit_risk_synthetic.csv
│   ├── models/
│   │   ├── churn_model_v1.pkl
│   │   └── credit_model_v3.pkl
│   ├── reports/
│   └── tests/
├── frontend/
│   └── src/
├── docs/
│   ├── FinGuard_AI_Practical_File.md
│   └── FinGuard_AI_Project_Report.md
├── README.md
└── .env.example
```

---

## 15. Conclusion

FinGuard AI is an end-to-end customer churn and loan-default prediction application. It provides separate supervised-learning pipelines, model comparison, real-time prediction, explainable risk factors, dual prediction history, a responsive React interface and a FastAPI backend. V1 Logistic Regression is selected for customer churn, while C-V3 tuned Gradient Boosting is selected for credit-risk prediction.

The application satisfies the required login, dashboard, input, AI results, history, evaluation, testing and deployment-ready architecture requirements.

---

## 16. References

1. Scikit-learn Documentation: https://scikit-learn.org/
2. FastAPI Documentation: https://fastapi.tiangolo.com/
3. React Documentation: https://react.dev/
4. Pydantic Documentation: https://docs.pydantic.dev/
5. SQLAlchemy Documentation: https://www.sqlalchemy.org/
6. IBM Telco Customer Churn Dataset
