import { useState, useEffect } from 'react'
import './App.css'

const API = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'

const initialCustomer = {
  gender: 'Female',
  SeniorCitizen: '0',
  Partner: 'Yes',
  Dependents: 'No',
  tenure: '',
  PhoneService: 'Yes',
  MultipleLines: 'No',
  InternetService: 'DSL',
  OnlineSecurity: 'No',
  OnlineBackup: 'No',
  DeviceProtection: 'No',
  TechSupport: 'No',
  StreamingTV: 'No',
  StreamingMovies: 'No',
  Contract: 'Month-to-month',
  PaperlessBilling: 'Yes',
  PaymentMethod: 'Electronic check',
  MonthlyCharges: '',
  TotalCharges: ''
}

const initialCreditApplicant = {
  age: 35,
  income: 55000,
  loan_amount: 18000,
  loan_term: 36,
  credit_score: 680,
  employment_years: 6,
  existing_loans: 1,
  debt_to_income: 0.30,
  home_ownership: 'Mortgage',
  loan_purpose: 'Personal',
  payment_history: 'Good'
}

const fields = [
  { name: 'gender', label: 'Gender', options: ['Female', 'Male'] },
  { name: 'SeniorCitizen', label: 'Senior Citizen', options: ['0', '1'] },
  { name: 'Partner', label: 'Partner', options: ['Yes', 'No'] },
  { name: 'Dependents', label: 'Dependents', options: ['Yes', 'No'] },
  { name: 'tenure', label: 'Tenure (months)', type: 'number', min: 0 },
  { name: 'PhoneService', label: 'Phone Service', options: ['Yes', 'No'] },
  {
    name: 'MultipleLines',
    label: 'Multiple Lines',
    options: ['No', 'Yes', 'No phone service']
  },
  {
    name: 'InternetService',
    label: 'Internet Service',
    options: ['DSL', 'Fiber optic', 'No']
  },
  ...[
    'OnlineSecurity',
    'OnlineBackup',
    'DeviceProtection',
    'TechSupport',
    'StreamingTV',
    'StreamingMovies'
  ].map(name => ({
    name,
    label: name.replace(/([A-Z])/g, ' $1').trim(),
    options: ['Yes', 'No', 'No internet service']
  })),
  {
    name: 'Contract',
    label: 'Contract',
    options: ['Month-to-month', 'One year', 'Two year']
  },
  {
    name: 'PaperlessBilling',
    label: 'Paperless Billing',
    options: ['Yes', 'No']
  },
  {
    name: 'PaymentMethod',
    label: 'Payment Method',
    options: [
      'Electronic check',
      'Mailed check',
      'Bank transfer (automatic)',
      'Credit card (automatic)'
    ]
  },
  {
    name: 'MonthlyCharges',
    label: 'Monthly Charges ($)',
    type: 'number',
    min: 0,
    step: 'any'
  },
  {
    name: 'TotalCharges',
    label: 'Total Charges ($)',
    type: 'number',
    min: 0,
    step: 'any'
  }
]

const creditFields = [
  { name: 'age', label: 'Age', type: 'number', min: 0 },
  { name: 'income', label: 'Income', type: 'number', min: 0, step: 'any' },
  { name: 'loan_amount', label: 'Loan Amount', type: 'number', min: 0, step: 'any' },
  { name: 'loan_term', label: 'Loan Term (months)', type: 'number', min: 0 },
  { name: 'credit_score', label: 'Credit Score', type: 'number', min: 300, max: 850 },
  { name: 'employment_years', label: 'Employment Years', type: 'number', min: 0 },
  { name: 'existing_loans', label: 'Existing Loans', type: 'number', min: 0 },
  { name: 'debt_to_income', label: 'Debt-to-Income Ratio', type: 'number', min: 0, step: 'any' },
  { name: 'home_ownership', label: 'Home Ownership', options: ['Mortgage', 'Rent', 'Own'] },
  { name: 'loan_purpose', label: 'Loan Purpose', options: ['Personal', 'Business', 'Education', 'Debt Consolidation'] },
  { name: 'payment_history', label: 'Payment History', options: ['Good', 'Fair', 'Poor'] }
]

const modelMetrics = [
  {
    version: 'V1',
    algorithm: 'Logistic Regression',
    accuracy: 80.70,
    precision: 66.04,
    recall: 56.15,
    f1: 60.69,
    roc: 84.21,
    matrix: [927, 108, 164, 210]
  },
  {
    version: 'V2',
    algorithm: 'Logistic Regression + StandardScaler',
    accuracy: 80.55,
    precision: 65.72,
    recall: 55.88,
    f1: 60.40,
    roc: 84.21,
    matrix: [926, 109, 165, 209]
  },
  {
    version: 'V3',
    algorithm: 'Gradient Boosting',
    accuracy: 80.20,
    precision: 66.44,
    recall: 51.34,
    f1: 57.92,
    roc: 84.42,
    matrix: [938, 97, 182, 192]
  }
]

const creditModelMetrics = [
  {
    version: 'C-V1',
    algorithm: 'Logistic Regression',
    accuracy: 74.90,
    precision: 80.78,
    recall: 83.69,
    f1: 82.21,
    roc: 78.69,
    matrix: [169, 138, 113, 580]
  },
  {
    version: 'C-V2',
    algorithm: 'Scaled Logistic Regression',
    accuracy: 78.80,
    precision: 91.11,
    recall: 76.91,
    f1: 83.41,
    roc: 88.19,
    matrix: [255, 52, 160, 533]
  },
  {
    version: 'C-V3',
    algorithm: 'Tuned Gradient Boosting',
    accuracy: 80.90,
    precision: 84.86,
    recall: 88.17,
    f1: 86.48,
    roc: 87.44,
    matrix: [198, 109, 82, 611]
  }
]


function ChurnDonutChart({ stats }) {
  const total = stats.total_customers
  const retained = stats.retained_customers
  const churned = stats.churned_customers
  const retainedPercent = (retained / total) * 100
  const churnedPercent = (churned / total) * 100
  const circumference = 2 * Math.PI * 70
  const churnLength = (churned / total) * circumference

  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: '35px', flexWrap: 'wrap', marginTop: '20px' }}>
      <svg viewBox="0 0 180 180" width="190" height="190">
        <circle cx="90" cy="90" r="70" fill="none" stroke="#16a34a" strokeWidth="25" />
        <circle
          cx="90" cy="90" r="70"
          fill="none"
          stroke="#dc2626"
          strokeWidth="25"
          strokeDasharray={`${churnLength} ${circumference}`}
          transform="rotate(-90 90 90)"
        />
        <text x="90" y="85" textAnchor="middle" fontSize="21" fontWeight="bold" fill="currentColor">
          {churnedPercent.toFixed(1)}%
        </text>
        <text x="90" y="105" textAnchor="middle" fontSize="10" fill="currentColor">
          Churn Rate
        </text>
      </svg>

      <div style={{ display: 'grid', gap: '16px' }}>
        <div>
          <span style={{ color: '#16a34a', fontWeight: 'bold' }}>● Retained Customers</span>
          <h3>{retained.toLocaleString()}</h3>
          <p>{retainedPercent.toFixed(2)}% of total customers</p>
        </div>
        <div>
          <span style={{ color: '#dc2626', fontWeight: 'bold' }}>● Churned Customers</span>
          <h3>{churned.toLocaleString()}</h3>
          <p>{churnedPercent.toFixed(2)}% of total customers</p>
        </div>
      </div>
    </div>
  )
}

function ModelMetricsChart({ models }) {
  const metrics = [
    { key: 'accuracy', label: 'Accuracy' },
    { key: 'precision', label: 'Precision' },
    { key: 'recall', label: 'Recall' },
    { key: 'f1', label: 'F1 Score' },
    { key: 'roc', label: 'ROC-AUC' }
  ]

  const colors = ['#2563eb', '#16a34a', '#f59e0b']

  return (
    <div style={{ marginTop: '24px' }}>
      <div style={{ display: 'flex', gap: '18px', flexWrap: 'wrap', marginBottom: '22px' }}>
        {models.map((model, index) => (
          <span key={model.version} style={{ fontSize: '13px' }}>
            <span style={{ color: colors[index] }}>●</span> {model.version}
          </span>
        ))}
      </div>

      {metrics.map(metric => (
        <div key={metric.key} style={{ marginBottom: '22px' }}>
          <strong style={{ display: 'block', marginBottom: '9px' }}>
            {metric.label}
          </strong>

          {models.map((model, index) => (
            <div
              key={model.version}
              style={{
                display: 'grid',
                gridTemplateColumns: '35px 1fr 65px',
                gap: '10px',
                alignItems: 'center',
                marginBottom: '7px'
              }}
            >
              <span style={{ fontSize: '12px' }}>{model.version}</span>
              <div style={{ height: '13px', background: '#e5e7eb', borderRadius: '8px', overflow: 'hidden' }}>
                <div
                  style={{
                    width: `${model[metric.key]}%`,
                    height: '100%',
                    background: colors[index],
                    borderRadius: '8px'
                  }}
                />
              </div>
              <span style={{ fontSize: '12px', textAlign: 'right' }}>
                {model[metric.key].toFixed(2)}%
              </span>
            </div>
          ))}
        </div>
      ))}
    </div>
  )
}

function ConfusionMatrixCharts({ models }) {
  return (
    <div style={{
      display: 'grid',
      gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
      gap: '20px',
      marginTop: '20px'
    }}>
      {models.map(model => {
        const values = model.matrix
        const maxValue = Math.max(...values)

        return (
          <div key={model.version} style={{
            border: '1px solid #e5e7eb',
            borderRadius: '12px',
            padding: '16px'
          }}>
            <h3>{model.version} — {model.algorithm}</h3>
            <p style={{ fontSize: '12px', color: '#6b7280' }}>
              Actual values vs predicted values
            </p>

            <div style={{
              display: 'grid',
              gridTemplateColumns: '1fr 1fr',
              gap: '6px',
              marginTop: '15px'
            }}>
              {values.map((value, index) => {
                const labels = [
                  'True Negative',
                  'False Positive',
                  'False Negative',
                  'True Positive'
                ]

                const correct = index === 0 || index === 3

                return (
                  <div key={labels[index]} style={{
                    background: correct ? '#dcfce7' : '#fee2e2',
                    color: correct ? '#166534' : '#991b1b',
                    borderRadius: '8px',
                    padding: '14px 6px',
                    textAlign: 'center'
                  }}>
                    <h2 style={{ margin: '0 0 5px' }}>{value}</h2>
                    <span style={{ fontSize: '11px' }}>{labels[index]}</span>
                    <div style={{
                      height: '5px',
                      background: 'rgba(0,0,0,0.12)',
                      borderRadius: '5px',
                      marginTop: '9px',
                      overflow: 'hidden'
                    }}>
                      <div style={{
                        width: `${(value / maxValue) * 100}%`,
                        height: '100%',
                        background: correct ? '#16a34a' : '#dc2626'
                      }} />
                    </div>
                  </div>
                )
              })}
            </div>
          </div>
        )
      })}
    </div>
  )
}


function App() {
  const [activePage, setActivePage] = useState('Dashboard')
  const [stats, setStats] = useState(null)
  const [customer, setCustomer] = useState(initialCustomer)
  const [prediction, setPrediction] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [history, setHistory] = useState([])
  const [historyLoading, setHistoryLoading] = useState(false)
  const [historyError, setHistoryError] = useState('')
  const [isLoggedIn, setIsLoggedIn] = useState(false)
  const [userName, setUserName] = useState('')
  const [password, setPassword] = useState('')
  const [userRole, setUserRole] = useState('Admin')
  const [loginError, setLoginError] = useState('')
  const [batchFile, setBatchFile] = useState(null)
  const [batchResult, setBatchResult] = useState(null)
  const [batchLoading, setBatchLoading] = useState(false)
  const [creditResult, setCreditResult] = useState(null)
  const [creditLoading, setCreditLoading] = useState(false)
  const [creditHistory, setCreditHistory] = useState([])
  const [creditApplicant, setCreditApplicant] = useState(initialCreditApplicant)

  useEffect(() => {
    fetch(`${API}/api/dashboard/stats`)
      .then(response => {
        if (!response.ok) throw new Error('Could not load dashboard statistics')
        return response.json()
      })
      .then(data => setStats(data))
      .catch(err => console.error('Dashboard API error:', err))
  }, [])

  useEffect(() => {
    if (activePage !== 'Prediction History' || !isLoggedIn) return

    Promise.resolve()
      .then(() => {
        setHistoryLoading(true)
        setHistoryError('')
        return fetch(`${API}/api/prediction/history`)
      })
      .then(response => {
        if (!response.ok) throw new Error('Unable to load prediction history')
        return response.json()
      })
      .then(data => setHistory(data.predictions || []))
      .catch(err => setHistoryError(err.message))
      .finally(() => setHistoryLoading(false))
  }, [activePage, isLoggedIn])

  useEffect(() => {
    if (!isLoggedIn || activePage !== 'Prediction History') return

    fetch(`${API}/api/prediction/credit/history`)
      .then(response => response.ok ? response.json() : Promise.reject(new Error('Unable to load credit history')))
      .then(data => setCreditHistory(data.predictions || []))
      .catch(err => setHistoryError(err.message))
  }, [activePage, isLoggedIn])

  function handleChange(event) {
    const { name, value } = event.target

    setCustomer(previous => ({
      ...previous,
      [name]: value
    }))
  }

  function handleCreditChange(event) {
    const { name, value } = event.target

    setCreditApplicant(previous => ({
      ...previous,
      [name]: ['age', 'income', 'loan_amount', 'loan_term', 'credit_score', 'employment_years', 'existing_loans', 'debt_to_income'].includes(name)
        ? Number(value)
        : value
    }))
  }

  async function handlePrediction(event) {
    event.preventDefault()
    setLoading(true)
    setError('')
    setPrediction(null)

    const customerData = {
      ...customer,
      SeniorCitizen: Number(customer.SeniorCitizen),
      tenure: Number(customer.tenure),
      MonthlyCharges: Number(customer.MonthlyCharges),
      TotalCharges: Number(customer.TotalCharges)
    }

    try {
      const response = await fetch(`${API}/api/prediction/predict`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify(customerData)
      })

      const data = await response.json()

      if (!response.ok) {
        const message = Array.isArray(data.detail)
          ? data.detail.map(item => item.msg).join(', ')
          : data.detail || 'Please check the customer details.'
        throw new Error(message)
      }

      setPrediction(data)
    } catch (err) {
      setError(err.message || 'Unable to connect to the server.')
    } finally {
      setLoading(false)
    }
  }

  async function handleBatchPrediction(event) {
    event.preventDefault()

    if (!batchFile) {
      setError('Please select a CSV file.')
      return
    }

    setBatchLoading(true)
    setError('')
    setBatchResult(null)

    const formData = new FormData()
    formData.append('file', batchFile)

    try {
      const response = await fetch(`${API}/api/prediction/batch`, {
        method: 'POST',
        body: formData
      })
      const data = await response.json()

      if (!response.ok) {
        throw new Error(typeof data.detail === 'string' ? data.detail : 'CSV validation failed.')
      }

      setBatchResult(data)
    } catch (err) {
      setError(err.message || 'Unable to upload the CSV file.')
    } finally {
      setBatchLoading(false)
    }
  }

  async function handleCreditPrediction(event) {
    event.preventDefault()
    setCreditLoading(true)
    setError('')
    setCreditResult(null)

    try {
      const response = await fetch(`${API}/api/prediction/credit/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(creditApplicant)
      })
      const data = await response.json()
      if (!response.ok) {
        throw new Error(Array.isArray(data.detail) ? data.detail.map(item => item.msg).join(', ') : data.detail)
      }
      setCreditResult(data)
    } catch (err) {
      setError(err.message || 'Unable to assess credit risk.')
    } finally {
      setCreditLoading(false)
    }
  }

  function openPredictionPage() {
    setPrediction(null)
    setError('')
    setActivePage('Customer Prediction')
  }

  function handleLogin(event) {
    event.preventDefault()

    if (!userName.trim() || !password.trim()) {
      setLoginError('Please enter username and password.')
      return
    }

    if (userName.trim() !== 'analyst' || password !== 'analyst123') {
      setLoginError('Invalid demo credentials. Use analyst / analyst123.')
      return
    }

    setLoginError('')
    setIsLoggedIn(true)
    setActivePage('Dashboard')
  }

  function handleLogout() {
    setIsLoggedIn(false)
    setPassword('')
    setPrediction(null)
    setActivePage('Dashboard')
  }

  useEffect(() => {
    if (activePage === 'Customer Prediction' && isLoggedIn) {
      fetch(`${API}/api/prediction/history`)
        .then(response => response.json())
        .then(data => setHistory(data.predictions || []))
        .catch(err => console.error('Error fetching prediction history:', err))
    }
  }, [activePage, isLoggedIn])

  if (!isLoggedIn) {
    return (
      <div className="login-container">
        <form className="login-card" onSubmit={handleLogin}>
          <div className="login-logo">F</div>

          <h1>FinGuard AI</h1>
          <p>Intelligent Risk Analytics Platform</p>

          <h2>Welcome Back</h2>
          <p>Login to access your dashboard.</p>

          <label>Username</label>
          <input
            type="text"
            value={userName}
            onChange={e => setUserName(e.target.value)}
            placeholder="Enter your username"
            required
          />

          <label>Password</label>
          <input
            type="password"
            value={password}
            onChange={e => setPassword(e.target.value)}
            placeholder="Enter your password"
            required
          />

          <label>Select Role</label>
          <select
            value={userRole}
            onChange={e => setUserRole(e.target.value)}
          >
            <option value="Admin">Administrator</option>
            <option value="Analyst">Data Analyst</option>
          </select>

          {loginError && (
            <div className="error-message">{loginError}</div>
          )}

          <button type="submit" className="primary-button login-button">
            Login to Dashboard
          </button>

          <p className="login-help">Demo: <strong>analyst</strong> / <strong>analyst123</strong></p>
        </form>
      </div>
    )
  }

  return (
    <div className="app-container">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">F</div>
          <div>
            <h2>FinGuard AI</h2>
            <span>Intelligent Risk Analytics</span>
          </div>
        </div>

        <p className="menu-heading">MAIN MENU</p>

        <nav>
          {[
            { name: 'Dashboard', icon: '▦' },
            { name: 'Customer Prediction', icon: '◎' },
            { name: 'Credit Risk', icon: '$' },
            { name: 'Prediction History', icon: '◷' },
            { name: 'Model Report', icon: '▤' }
          ].map(item => (
            <button
              key={item.name}
              className={`menu-item ${activePage === item.name ? 'active' : ''}`}
              onClick={() => setActivePage(item.name)}
            >
              <span>{item.icon}</span>
              {item.name}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="user-avatar">
            {userName.substring(0, 2).toUpperCase()}
          </div>

          <div>
            <strong>{userName}</strong>
            <span>{userRole}</span>
          </div>

          <button className="logout-button" onClick={handleLogout}>
            Logout
          </button>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div>
            <h1>{activePage}</h1>
            <p>Welcome to FinGuard AI Analytics Platform</p>
          </div>

          <div className="topbar-right">
            <span className="status-dot"></span>
            System Online
          </div>
        </header>

        {activePage === 'Dashboard' && (
          <section className="dashboard">
            <div className="welcome-section">
              <div>
                <h2>Dashboard Overview</h2>
                <p>Monitor customer churn and prediction performance.</p>
              </div>
              <span className="date-label">AI Powered Analytics</span>
            </div>

            <div className="stats-grid">
              <div className="stat-card">
                <span>Total Customers</span>
                <h2>{stats ? stats.total_customers.toLocaleString() : 'Loading...'}</h2>
                <p>Customers in dataset</p>
              </div>

              <div className="stat-card">
                <span>Churned Customers</span>
                <h2>{stats ? stats.churned_customers.toLocaleString() : 'Loading...'}</h2>
                <p>Customers who left</p>
              </div>

              <div className="stat-card">
                <span>Retained Customers</span>
                <h2>{stats ? stats.retained_customers.toLocaleString() : 'Loading...'}</h2>
                <p>Active customers</p>
              </div>

              <div className="stat-card">
                <span>Churn Rate</span>
                <h2>{stats ? `${stats.churn_rate}%` : 'Loading...'}</h2>
                <p>Overall churn percentage</p>
              </div>

              <div className="stat-card">
                <span>Loan Applicants</span>
                <h2>{stats ? stats.total_applicants.toLocaleString() : 'Loading...'}</h2>
                <p>Synthetic credit-risk dataset</p>
              </div>

              <div className="stat-card">
                <span>Predicted Defaults</span>
                <h2>{stats ? stats.defaulted_applicants.toLocaleString() : 'Loading...'}</h2>
                <p>Dataset loan-default records</p>
              </div>

              <div className="stat-card">
                <span>Default Rate</span>
                <h2>{stats ? `${stats.default_rate}%` : 'Loading...'}</h2>
                <p>Loan default percentage</p>
              </div>
            </div>

            <div className="content-card">
              <h2>Customer Churn Distribution</h2>
              <p>Distribution of retained and churned customers in the dataset.</p>

              {stats ? (
                <ChurnDonutChart stats={stats} />
              ) : (
                <p>Loading customer distribution...</p>
              )}
            </div>

            <div className="content-card">
              <h2>Welcome to FinGuard AI</h2>
              <p>
                FinGuard AI is a machine learning based customer churn
                prediction system. It analyzes customer information and
                predicts whether a customer is likely to leave the service.
              </p>
              <button className="primary-button" onClick={openPredictionPage}>
                Start New Prediction
              </button>
            </div>
          </section>
        )}

        {activePage === 'Customer Prediction' && (
          <section className="dashboard">
            <div className="welcome-section">
              <div>
                <h2>Customer Information</h2>
                <p>Enter all 19 customer details to predict churn risk.</p>
              </div>
              <span className="date-label">ML Model: V1 Logistic Regression</span>
            </div>

            <form className="content-card prediction-form" onSubmit={handleBatchPrediction}>
              <h2>Batch Customer CSV Upload</h2>
              <p>Upload a CSV containing all required customer profile fields.</p>
              <div className="form-actions">
                <input
                  type="file"
                  accept=".csv,text/csv"
                  onChange={event => setBatchFile(event.target.files?.[0] || null)}
                />
                <button type="submit" className="secondary-button" disabled={batchLoading || !batchFile}>
                  {batchLoading ? 'Processing CSV...' : 'Predict for CSV'}
                </button>
              </div>

              {batchResult && (
                <div>
                  <p>
                    <strong>{batchResult.successful_predictions}</strong> of {batchResult.total_rows} rows predicted;
                    {' '}{batchResult.failed_rows} failed.
                  </p>
                  <div className="table-container">
                    <table className="data-table">
                      <thead>
                        <tr><th>CSV Row</th><th>Prediction</th><th>Risk Level</th><th>Probability</th></tr>
                      </thead>
                      <tbody>
                        {batchResult.results.map(item => (
                          <tr key={item.row}>
                            <td>{item.row}</td>
                            <td>{item.churn_prediction === 1 ? 'Churn' : 'Retained'}</td>
                            <td>{item.risk_level}</td>
                            <td>{item.churn_probability}%</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </form>

            <form className="content-card prediction-form" onSubmit={handlePrediction}>
              <div className="form-grid">
                {fields.map(field => (
                  <div className="form-field" key={field.name}>
                    <label htmlFor={field.name}>{field.label}</label>

                    {field.options ? (
                      <select
                        id={field.name}
                        name={field.name}
                        value={customer[field.name]}
                        onChange={handleChange}
                        required
                      >
                        {field.options.map(option => (
                          <option key={option} value={option}>{option}</option>
                        ))}
                      </select>
                    ) : (
                      <input
                        id={field.name}
                        name={field.name}
                        type="number"
                        min={field.min}
                        step={field.step || '1'}
                        value={customer[field.name]}
                        onChange={handleChange}
                        placeholder={`Enter ${field.label.toLowerCase()}`}
                        required
                      />
                    )}
                  </div>
                ))}
              </div>

              {error && <div className="error-message">{error}</div>}

              <div className="form-actions">
                <button
                  type="button"
                  className="secondary-button"
                  onClick={() => {
                    setCustomer(initialCustomer)
                    setPrediction(null)
                    setError('')
                  }}
                >
                  Reset Form
                </button>

                <button type="submit" className="primary-button" disabled={loading}>
                  {loading ? 'Analyzing Customer...' : 'Predict Churn Risk'}
                </button>
              </div>
            </form>

            {prediction && (
              <div className="content-card result-card">
                <h2>AI Prediction Result</h2>

                <div className="result-grid">
                  <div>
                    <span>Risk Level</span>
                    <h2 className={
                      prediction.prediction.risk_level === 'High Risk'
                        ? 'high-risk'
                        : 'low-risk'
                    }>
                      {prediction.prediction.risk_level}
                    </h2>
                  </div>

                  <div>
                    <span>Churn Probability</span>
                    <h2>{prediction.prediction.churn_probability}%</h2>
                  </div>

                  <div>
                    <span>Prediction ID</span>
                    <h2>#{prediction.prediction_id}</h2>
                  </div>
                </div>

                <p className="result-note">
                  {prediction.prediction.churn_prediction === 1
                    ? 'The model predicts that this customer is likely to churn.'
                    : 'The model predicts that this customer is likely to remain.'}
                </p>

                <div className="risk-drivers">
                  <h3>Risk Factor Analysis</h3>

                  <div className="driver-section">
                    <h4>Factors Increasing Churn Risk</h4>

                    {prediction.prediction.risk_drivers?.increasing?.length > 0 ? (
                      prediction.prediction.risk_drivers.increasing.map((item, index) => (
                        <p key={index}>
                          {item.feature}
                          <span> +{item.contribution}</span>
                        </p>
                      ))
                    ) : (
                      <p>No significant increasing factors found.</p>
                    )}
                  </div>

                  <div className="driver-section">
                    <h4>Factors Reducing Churn Risk</h4>

                    {prediction.prediction.risk_drivers?.reducing?.length > 0 ? (
                      prediction.prediction.risk_drivers.reducing.map((item, index) => (
                        <p key={index}>
                          {item.feature}
                          <span> {item.contribution}</span>
                        </p>
                      ))
                    ) : (
                      <p>No significant reducing factors found.</p>
                    )}
                  </div>

                  <small>
                    Factors are calculated from the trained Logistic Regression model.
                    They represent model contributions, not proof of causation.
                  </small>
                </div>
              </div>
            )}
          </section>
        )}

        {activePage === 'Prediction History' && (
          <section className="dashboard">
            <div className="welcome-section">
              <div>
                <h2>Prediction History</h2>
                <p>View all customer predictions saved in the database.</p>
              </div>

              <button className="primary-button" onClick={openPredictionPage}>
                New Prediction
              </button>
            </div>

            <div className="content-card">
              <h2>Saved Predictions</h2>

              {historyLoading && <p>Loading prediction history...</p>}
              {historyError && <div className="error-message">{historyError}</div>}

              {!historyLoading && !historyError && (
                <>
                  <p>Total Predictions: {history.length}</p>

                  {history.length === 0 ? (
                    <p>No predictions have been saved yet.</p>
                  ) : (
                    <div className="table-container">
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th>ID</th>
                            <th>Gender</th>
                            <th>Tenure</th>
                            <th>Contract</th>
                            <th>Prediction</th>
                            <th>Risk Level</th>
                            <th>Probability</th>
                            <th>Date</th>
                          </tr>
                        </thead>

                        <tbody>
                          {history.map(item => (
                            <tr key={item.id}>
                              <td>#{item.id}</td>
                              <td>{item.gender}</td>
                              <td>{item.tenure} months</td>
                              <td>{item.contract}</td>
                              <td>{item.churn_prediction === 1 ? 'Churn' : 'Retained'}</td>
                              <td>
                                <span className={
                                  item.risk_level === 'High Risk' ? 'high-risk' : 'low-risk'
                                }>
                                  {item.risk_level}
                                </span>
                              </td>
                              <td>{item.churn_probability}%</td>
                              <td>{new Date(item.created_at).toLocaleString()}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </>
              )}
            </div>

            <div className="content-card">
              <h2>Credit Risk Prediction History</h2>
              <p>Total Credit Predictions: {creditHistory.length}</p>
              {creditHistory.length === 0 ? (
                <p>No credit-risk predictions have been saved yet.</p>
              ) : (
                <div className="table-container">
                  <table className="data-table">
                    <thead><tr><th>ID</th><th>Age</th><th>Income</th><th>Loan Amount</th><th>Credit Score</th><th>Prediction</th><th>Risk</th><th>Probability</th><th>Date</th></tr></thead>
                    <tbody>{creditHistory.map(item => (
                      <tr key={item.id}><td>#{item.id}</td><td>{item.age}</td><td>${item.income?.toLocaleString()}</td><td>${item.loan_amount?.toLocaleString()}</td><td>{item.credit_score}</td><td>{item.loan_default_prediction === 1 ? 'Default' : 'No Default'}</td><td>{item.risk_level}</td><td>{item.default_probability}%</td><td>{new Date(item.created_at).toLocaleString()}</td></tr>
                    ))}</tbody>
                  </table>
                </div>
              )}
            </div>
          </section>
        )}


        {activePage === 'Model Report' && (
          <section className="dashboard">

            <div className="welcome-section">
              <div>
                <h2>Model Performance Report</h2>
                <p>Compare the evaluation results of all three ML versions.</p>
              </div>
              <span className="date-label">ML Model Evaluation</span>
            </div>

            {/* Model Comparison Table */}
            <div className="content-card">
              <h2>Model Comparison</h2>
              <p>Three model versions were trained and evaluated using the same train-test split.</p>

              <div className="table-container">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Version</th>
                      <th>Algorithm</th>
                      <th>Accuracy</th>
                      <th>Precision</th>
                      <th>Recall</th>
                      <th>F1 Score</th>
                      <th>ROC-AUC</th>
                    </tr>
                  </thead>

                  <tbody>
                    {modelMetrics.map(model => (
                      <tr key={model.version}>
                        <td>{model.version}</td>
                        <td>{model.algorithm}</td>
                        <td>{model.accuracy}%</td>
                        <td>{model.precision}%</td>
                        <td>{model.recall}%</td>
                        <td>{model.f1}%</td>
                        <td>{model.roc}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {/* Model Performance Graph */}
              <h2 style={{ marginTop: '30px' }}>Model Performance Graph</h2>
              <p>Comparison of Accuracy, Precision, Recall, F1 Score and ROC-AUC.</p>

              <ModelMetricsChart models={modelMetrics} />
            </div>

            {/* Confusion Matrix */}
            <div className="content-card">
              <h2>Confusion Matrix</h2>
              <p>TN = True Negative, FP = False Positive, FN = False Negative, TP = True Positive.</p>

              <div className="table-container">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th>True Negative</th>
                      <th>False Positive</th>
                      <th>False Negative</th>
                      <th>True Positive</th>
                    </tr>
                  </thead>

                  <tbody>
                    {modelMetrics.map(model => (
                      <tr key={model.version}>
                        <td>{model.version}</td>
                        <td>{model.matrix[0]}</td>
                        <td>{model.matrix[1]}</td>
                        <td>{model.matrix[2]}</td>
                        <td>{model.matrix[3]}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {/* Confusion Matrix Graphs */}
              <h2 style={{ marginTop: '30px' }}>Confusion Matrix Visualization</h2>
              <p>Visual comparison of correct and incorrect predictions for each model.</p>

              <ConfusionMatrixCharts models={modelMetrics} />
            </div>

            {/* Model Analysis */}
            <div className="content-card">
              <h2>Model Analysis</h2>

              <div className="report-insight">
                <h3>V1 – Baseline Model</h3>
                <p>
                  Logistic Regression without numerical feature scaling.
                  It achieved the highest accuracy of 80.70%, F1 score of 60.69% and recall of 56.15%.
                </p>
              </div>

              <div className="report-insight">
                <h3>V2 – Scaled Model</h3>
                <p>
                  Logistic Regression with StandardScaler for numerical features.
                  It achieved an accuracy of 80.55%.
                </p>
              </div>

              <div className="report-insight">
                <h3>V3 – Gradient Boosting</h3>
                <p>
                  Gradient Boosting with GridSearchCV hyperparameter tuning.
                  It achieved the highest precision of 66.44% and ROC-AUC of 84.42%.
                </p>
              </div>
            </div>

            {/* Final Model Selection */}
            <div className="content-card">
              <h2>Final Model Selection</h2>
              <p>
                V1 is selected for the current application because it has the
                highest accuracy, recall and F1 score among the three versions.
                Recall is important for identifying customers at risk of leaving.
              </p>
              <p>
                The application currently uses the V1 Logistic Regression model.
              </p>
            </div>

            {/* Credit Risk Model Metrics */}
            <div className="content-card">
              <h2>Credit Risk Model Metrics</h2>
              <p>Evaluation results of the credit risk prediction models.</p>

              <div className="table-container">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Version</th>
                      <th>Algorithm</th>
                      <th>Accuracy</th>
                      <th>Precision</th>
                      <th>Recall</th>
                      <th>F1 Score</th>
                      <th>ROC-AUC</th>
                    </tr>
                  </thead>

                  <tbody>
                    {creditModelMetrics.map(model => (
                      <tr key={model.version}>
                        <td>{model.version}</td>
                        <td>{model.algorithm}</td>
                        <td>{model.accuracy}%</td>
                        <td>{model.precision}%</td>
                        <td>{model.recall}%</td>
                        <td>{model.f1}%</td>
                        <td>{model.roc}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Credit Risk Confusion Matrix */}
            <div className="content-card">
              <h2>Credit Risk Confusion Matrix</h2>
              <p>TN = True Negative, FP = False Positive, FN = False Negative, TP = True Positive.</p>

              <div className="table-container">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th>True Negative</th>
                      <th>False Positive</th>
                      <th>False Negative</th>
                      <th>True Positive</th>
                    </tr>
                  </thead>

                  <tbody>
                    {creditModelMetrics.map(model => (
                      <tr key={model.version}>
                        <td>{model.version}</td>
                        <td>{model.matrix[0]}</td>
                        <td>{model.matrix[1]}</td>
                        <td>{model.matrix[2]}</td>
                        <td>{model.matrix[3]}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="content-card">
              <h2>Credit Risk Model Comparison</h2>
              <p>Three credit-risk pipelines were trained on 4,000 applicants and tested on 1,000 applicants.</p>
              <div className="table-container">
                <table className="data-table">
                  <thead><tr><th>Version</th><th>Algorithm</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1 Score</th><th>ROC-AUC</th></tr></thead>
                  <tbody>{creditModelMetrics.map(model => (
                    <tr key={model.version}><td>{model.version}</td><td>{model.algorithm}</td><td>{model.accuracy}%</td><td>{model.precision}%</td><td>{model.recall}%</td><td>{model.f1}%</td><td>{model.roc}%</td></tr>
                  ))}</tbody>
                </table>
              </div>
              <h3 style={{ marginTop: '30px' }}>Credit Risk Performance Graph</h3>
              <ModelMetricsChart models={creditModelMetrics} />
            </div>

            <div className="content-card">
              <h2>Credit Risk Confusion Matrices</h2>
              <p>The tuned V3 model achieved 611 true positives and 198 true negatives.</p>
              <ConfusionMatrixCharts models={creditModelMetrics} />
            </div>

            <div className="content-card">
              <h2>Credit Model Selection</h2>
              <p>C-V3 is deployed because it has the best accuracy (80.90%) and F1 score (86.48%), plus strong recall (88.17%) for identifying potential loan defaults.</p>
              <p>The synthetic loan dataset is for academic demonstration and must not replace regulated lending decisions.</p>
            </div>

          </section>
        )}

        {activePage === 'Credit Risk' && (
          <section className="dashboard">
            <div className="welcome-section">
              <div>
                <h2>Credit Risk Assessment</h2>
                <p>Enter loan applicant details to estimate default risk.</p>
              </div>
              <span className="date-label">Tuned Gradient Boosting — V3</span>
            </div>

            <form className="content-card prediction-form" onSubmit={handleCreditPrediction}>
              <div className="form-grid">
                <div className="form-field"><label>Age</label><input type="number" name="age" min="18" max="100" value={creditApplicant.age} onChange={handleCreditChange} required /></div>
                <div className="form-field"><label>Annual Income ($)</label><input type="number" name="income" min="1" value={creditApplicant.income} onChange={handleCreditChange} required /></div>
                <div className="form-field"><label>Loan Amount ($)</label><input type="number" name="loan_amount" min="1" value={creditApplicant.loan_amount} onChange={handleCreditChange} required /></div>
                <div className="form-field"><label>Loan Term (months)</label><select name="loan_term" value={creditApplicant.loan_term} onChange={handleCreditChange}>{[12,24,36,48,60].map(term => <option key={term} value={term}>{term}</option>)}</select></div>
                <div className="form-field"><label>Credit Score</label><input type="number" name="credit_score" min="300" max="850" value={creditApplicant.credit_score} onChange={handleCreditChange} required /></div>
                <div className="form-field"><label>Employment Years</label><input type="number" name="employment_years" min="0" max="50" value={creditApplicant.employment_years} onChange={handleCreditChange} required /></div>
                <div className="form-field"><label>Existing Loans</label><input type="number" name="existing_loans" min="0" max="20" value={creditApplicant.existing_loans} onChange={handleCreditChange} required /></div>
                <div className="form-field"><label>Debt-to-Income Ratio</label><input type="number" name="debt_to_income" min="0" max="2" step="0.01" value={creditApplicant.debt_to_income} onChange={handleCreditChange} required /></div>
                <div className="form-field"><label>Home Ownership</label><select name="home_ownership" value={creditApplicant.home_ownership} onChange={handleCreditChange}><option>Rent</option><option>Mortgage</option><option>Own</option></select></div>
                <div className="form-field"><label>Loan Purpose</label><select name="loan_purpose" value={creditApplicant.loan_purpose} onChange={handleCreditChange}><option>Education</option><option>Medical</option><option>Personal</option><option>Car</option><option>Home</option></select></div>
                <div className="form-field"><label>Payment History</label><select name="payment_history" value={creditApplicant.payment_history} onChange={handleCreditChange}><option>Excellent</option><option>Good</option><option>Fair</option><option>Poor</option></select></div>
              </div>
              {error && <div className="error-message">{error}</div>}
              <div className="form-actions">
                <button type="submit" className="primary-button" disabled={creditLoading}>{creditLoading ? 'Assessing Risk...' : 'Predict Loan Default Risk'}</button>
              </div>
            </form>

            {creditResult && (
              <div className="content-card result-card">
                <h2>Credit Risk Result</h2>
                <div className="result-grid">
                  <div><span>Risk Level</span><h2 className={creditResult.prediction.risk_level === 'Low Risk' ? 'low-risk' : 'high-risk'}>{creditResult.prediction.risk_level}</h2></div>
                  <div><span>Default Probability</span><h2>{creditResult.prediction.default_probability}%</h2></div>
                  <div><span>Prediction ID</span><h2>#{creditResult.prediction_id}</h2></div>
                </div>
                <p className="result-note">{creditResult.prediction.loan_default_prediction === 1 ? 'The model predicts a likely loan default.' : 'The model predicts that the loan may be repaid.'}</p>
                <div className="risk-drivers">
                  <h3>Credit Risk Factors</h3>
                  <div className="driver-section"><h4>Increasing Default Risk</h4>{creditResult.prediction.risk_drivers.increasing.map((item, index) => <p key={index}>{item.feature}<span> +{item.contribution}</span></p>)}</div>
                  <div className="driver-section"><h4>Reducing Default Risk</h4>{creditResult.prediction.risk_drivers.reducing.map((item, index) => <p key={index}>{item.feature}<span> {item.contribution}</span></p>)}</div>
                  <small>Model explanations indicate statistical associations, not guaranteed lending decisions.</small>
                </div>
              </div>
            )}
          </section>
        )}

      </main>
    </div>
  )
}

export default App
