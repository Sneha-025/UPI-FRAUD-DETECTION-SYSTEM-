# AI-Based Real-Time UPI Fraud Detection System

A complete, local demonstration project for scoring **synthetic** UPI-like transactions. It combines causal transaction features, three supervised classifiers, an Isolation Forest anomaly signal, SHAP explanations, a FastAPI service, SQLite persistence, and a Streamlit monitoring dashboard.

> **Safety boundary:** This is a simulation for coursework and portfolio demonstrations. It does not connect to UPI/payment rails and must not be used to approve, block, or otherwise make decisions about real customer payments. The generated labels and default risk thresholds are not production-calibrated.

## Architecture

```text
Synthetic CSV -> cleaning -> causal historical features -> stratified train/test split
                                       |                         |
                                       |                    LR / RF / XGBoost
                                       |                    Isolation Forest
                                       |                    SHAP explanations
                                       v                         v
                            processed CSV + model artifacts <- evaluation plots
                                                                 |
                                     Streamlit dashboard <- FastAPI -> SQLite
```

SQLite is isolated behind `database/db.py` so that persistence can be replaced with PostgreSQL without coupling it to the API routes.

## Project layout

```text
data/raw/                 Reproducible synthetic transaction CSV
data/processed/           Engineered CSV and local SQLite database
models/                   Trained supervised/anomaly models, metrics, and plots
src/data_generator.py     Synthetic transactions
src/preprocessing.py      Cleaning, outlier analysis, and stratified split
src/feature_engineering.py Historical, leakage-safe features
src/train.py              Training, model selection, evaluation, and artifacts
src/evaluate.py           Metrics and evaluation charts
src/anomaly_detection.py  Isolation Forest
src/explainability.py     SHAP local explanations
src/risk_engine.py        Configurable demonstration decisions
api/main.py               FastAPI endpoints
dashboard/app.py          Streamlit fraud-monitoring dashboard
database/db.py            SQLite schema and repository functions
tests/                    Feature, model, and API tests
```

## Setup (Windows PowerShell)

Use Python 3.11 or newer. A tested Python version with compatible wheels for XGBoost and SHAP is recommended (Python 3.11/3.12).

```powershell
py -3.11 -m venv .venv
# If Python 3.11 is not installed, use another available Python 3.11+ interpreter:
# python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Generate data and train

The generator uses a fixed seed and creates 50,000 rows by default.

```powershell
python -m src.data_generator
python -m src.train
```

`src.train` generates the default CSV if it is missing. To change the dataset size:

```powershell
python -m src.data_generator --rows 75000 --seed 42
python -m src.train
```

The training run compares Logistic Regression, Random Forest, and XGBoost. Class weighting is the default imbalance treatment. To apply SMOTENC to the training split only:

```powershell
python -m src.train --smote
```

Selection prioritizes F2 and PR-AUC at the configured approve threshold, with a penalty for very low precision. The best tree model is preferred only when it is within a small operational-score margin of the overall best candidate. SHAP TreeExplainer explains tree selections; LinearExplainer with a saved training background handles a Logistic Regression selection. Evaluation output includes precision, recall, F1, F2, ROC-AUC, PR-AUC, and a confusion matrix.

Generated artifacts include:

- `data/raw/upi_transactions.csv`
- `data/processed/engineered_transactions.csv`
- `models/fraud_model.pkl`, `models/preprocessor.pkl`, `models/anomaly_model.pkl`
- `models/metrics.json`
- `models/roc_curve.png`, `models/precision_recall_curve.png`, `models/feature_importance.png`, `models/model_comparison.png`

## Run the application

Open two terminals in the project directory. The API loads the saved model once at startup and never retrains during a request.

```powershell
python -m uvicorn api.main:app --reload
```

```powershell
python -m streamlit run dashboard/app.py
```

Open the dashboard at `http://localhost:8501` and the interactive API docs at `http://127.0.0.1:8000/docs`. If the model artifact is missing, `/health` reports `degraded` and `/predict` returns HTTP 503; train the model before scoring.

## API

- `GET /health` — model readiness and simulation status
- `POST /predict` — score one validated transaction, persist the prediction, and return risk/anomaly/SHAP details
- `POST /predict/batch` — score and persist up to 100 transactions atomically
- `GET /stats` — simulated transaction and label aggregates plus held-out validation recall
- `GET /transactions?limit=100` — recent transactions
- `GET /alerts?limit=100` — known synthetic fraud labels and model-scored transactions above the approve threshold

Example request:

```json
{
  "sender_id": "demo_sender",
  "receiver_id": "demo_payee",
  "amount": 850.0,
  "timestamp": "2025-07-01T12:00:00Z",
  "merchant_category": "groceries",
  "upi_provider": "Provider_A",
  "device_id": "demo_device",
  "sender_location": "Mumbai",
  "receiver_location": "Pune",
  "ip_address": "198.51.100.10",
  "location_distance": 120.0,
  "is_new_device": false,
  "is_new_receiver": false
}
```

The service computes historical features using prior stored transactions for that sender. Transaction IDs are unique; a repeated ID returns HTTP 409. The explanation is a model attribution, **not proof** that a transaction is fraudulent.

## Risk configuration

Defaults in `config.py` are:

- Probability below `0.30`: `APPROVE`
- `0.30` through below `0.70`: `STEP-UP VERIFICATION`
- `0.70` or above: `BLOCK / MANUAL REVIEW`

An ordinary, low-value transaction without new-device/new-recipient indicators or a strong anomaly signal receives a contextual safeguard near the approve boundary. This only changes the simulation recommendation. Configure thresholds with environment variables `UPI_APPROVE_MAX_PROBABILITY`, `UPI_STEP_UP_MAX_PROBABILITY`, and `UPI_LOW_VALUE_AMOUNT`. Thresholds should be calibrated on representative validation data before any real-world use.

## Tests

```powershell
python -m pytest -q
```

Tests cover deterministic data generation, causal historical features, model training/artifact output, risk levels, API validation, prediction, and duplicate handling.
