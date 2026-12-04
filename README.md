# FinGuard AI — Customer Churn & Credit Risk Predictor

FinGuard AI is a complete React + FastAPI machine-learning web application for predicting both customer churn and loan default risk. It includes login, dashboard analytics, individual and CSV batch prediction, prediction history, explainable risk factors, model evaluation, and SQLite persistence.

## 1. Quick Start

### Backend
```bash
cd FinGuard-AI
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

### Frontend
```bash
cd FinGuard-AI/frontend
npm install
npm run dev
```

Open: `http://localhost:5173`  
API documentation: `http://127.0.0.1:8000/docs`

Demo login: use username `analyst` and password `analyst123`.

## 2. Features

- Secure login interface and role selection
- Customer churn dashboard with KPI cards and distribution chart
- Individual customer prediction form with validation
- CSV batch prediction support
- High/Low risk result and probability score
- Risk factor explanations from logistic-regression coefficients
- Prediction history stored in SQLite
- Three model-version comparison and confusion matrices
- FastAPI Swagger API documentation
- Automated API tests
- Credit-risk applicant form with 11 validated fields
- Tuned Gradient Boosting C-V3 loan-default prediction
- Credit default probability and High/Medium/Low risk
- Credit risk-factor explanations
- Separate churn and credit prediction history tables

## 3. Project Structure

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
│   ├── models/
│   ├── reports/
│   └── tests/
├── frontend/
│   └── src/
├── docs/
│   └── FinGuard_AI_Project_Report.md
└── .env.example
```

## 4. Dataset

Source: Telco Customer Churn dataset. It contains 7,043 customers and the target `Churn` (Yes/No). The cleaned dataset contains 7,043 records and is split into 5,634 training records and 1,409 test records.

A second reproducible synthetic credit-risk dataset contains 5,000 loan applicants and is split into 4,000 training and 1,000 test records. Its target is `loan_default`.

## 5. Model Versions

| Version | Pipeline | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| V1 | Logistic Regression, raw pipeline | 80.70% | 66.04% | 56.15% | 60.69% | 84.21% |
| V2 | Logistic Regression + StandardScaler | 80.55% | 65.72% | 55.88% | 60.40% | 84.21% |
| V3 | Tuned Gradient Boosting | 80.20% | 66.44% | 51.34% | 57.92% | 84.44% |

V1 is deployed because it provides the best recall and F1 score while preserving excellent ROC-AUC.

### Credit-Risk Model Versions

| Version | Pipeline | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| C-V1 | Logistic Regression baseline | 74.90% | 80.78% | 83.69% | 82.21% | 78.69% |
| C-V2 | Scaled, balanced Logistic Regression | 78.80% | 91.11% | 76.91% | 83.41% | 88.19% |
| C-V3 | Tuned Gradient Boosting | 80.90% | 84.86% | 88.17% | 86.48% | 87.44% |

C-V3 is deployed for credit-risk prediction.

## 6. Testing

```bash
cd FinGuard-AI
python3 -m pytest backend/tests/test_prediction.py -v
npm --prefix frontend run build
```

## 7. Screenshots

Capture and print the following after running the application:

1. Login screen
2. Dashboard and churn chart
3. Individual customer input form
4. Batch CSV upload form
5. Prediction output and risk factors
6. Prediction history table
7. Model report and confusion matrices
8. Credit-risk input form
9. Credit-risk result and risk factors
10. Credit-risk model comparison and confusion matrices
