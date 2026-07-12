# Blocker Fraud Detection

A fraud-detection system for **Blocker Fraud Company (BFC)**, a mobile-money fraud-blocking service
expanding in Brazil, built around BFC's own performance-based profit model rather than accuracy alone.

BFC earns **25%** of a transaction's value for correctly caught fraud, **5%** for a false alarm, and
must **refund 100%** of a transaction it fails to catch. That profit matrix — and the fact that it
rewards false positives — is the central design constraint of this project (see
[Decision Threshold Tuning](#decision-threshold-tuning) below).

## Results

| | |
|---|---|
| Dataset | 636,262 transactions, 0.13% fraud rate (PaySim-style simulation) |
| Final model | XGBoost, tuned via `RandomizedSearchCV` (CV F1 0.7653 vs. Random Forest's 0.7558) |
| Decision threshold | 0.04 (chosen against expected profit, not the default 0.5) |
| Test-set recall | 92.1% (151 of 164 frauds caught) |
| Projected profit | **$62.7M** (BFC's provided rule) / **$57.8M** (business-aware rule) |

## Decision Threshold Tuning

BFC's profit matrix rewards false positives (+5%), so naively maximizing it drives a classifier
toward flagging almost every transaction as fraud — a textbook reward-hacking failure mode. This
project reproduces that failure directly (optimizing against the matrix as given pushes the
threshold to 0.01, precision collapses to 0.23) and then corrects it with a business-aware cost
function that treats false positives as a cost rather than a reward, landing on threshold 0.04
instead. Full details in the notebook and in `BFC_Fraud_Detection_Project_Report.pdf`.

## Repo Structure

```
├── notebooks/
│   ├── main.ipynb       # full modeling pipeline: EDA -> features -> models -> tuning -> threshold -> profit
│   └── eda.ipynb        # standalone exploratory data analysis, 10 sections
├── eda_results/         # figures exported from eda.ipynb
├── model_artifacts/     # saved model + scaler + feature list + threshold (fraud_model_pipeline.joblib)
├── api/
│   ├── main.py          # FastAPI inference service
│   └── requirements.txt
├── Dockerfile
├── datasets/            # column_description.txt (raw CSV not tracked here -- see below)
├── problem_description.txt
├── requirements.txt      # full environment for the notebooks
└── BFC_Fraud_Detection_Project_Report.pdf
```

## Dataset

The raw CSV (`datasets/mobile_transaction.csv`, ~49MB) isn't tracked in this repo to keep it light.
It's a PaySim-style synthetic mobile-money fraud dataset — search **"PaySim" fraud detection** on
Kaggle for the public source. Columns are documented in `datasets/column_description.txt` and in
`main.ipynb`'s Dataset Description section.

## Running It

**Notebooks:**
```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
# place mobile_transaction.csv in datasets/, then open notebooks/main.ipynb or notebooks/eda.ipynb
```

**API, locally:**
```bash
pip install -r api/requirements.txt
uvicorn api.main:app --reload
# interactive docs at http://127.0.0.1:8000/docs
```

**API, via Docker:**
```bash
docker build -t fraud-detection-api .
docker run -p 8000:8000 fraud-detection-api
```

Example request:
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"step": 451, "type": "CASH_OUT", "amount": 9265.43, "oldbalanceOrg": 9265.43, "newbalanceOrig": 0.0, "oldbalanceDest": 0.0, "newbalanceDest": 9265.43}'
```
