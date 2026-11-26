# FraudShield – Credit Card Fraud Detection

Full-stack, deployable project.

| Layer | Tech |
|---|---|
| Frontend | HTML, CSS (glassmorphism), vanilla JS – served by the backend |
| Backend | FastAPI + scikit-learn (Random Forest) |
| Database | SQLite by default, PostgreSQL in production (via `DATABASE_URL`) |
| Deploy | Docker, docker-compose, Render blueprint |

## Run locally
```bash
pip install -r requirements.txt
# optional: put the Kaggle file at data/creditcard.csv for the real model
python train.py
uvicorn app.main:app --reload
```
Open http://localhost:8000 (API docs at /docs).

## Run with Docker (PostgreSQL included)
```bash
docker compose up --build
```

## Deploy
- **Render:** push to GitHub, then New > Blueprint (uses `render.yaml`, creates a Postgres DB).
- **Railway / Fly.io / any VPS:** deploy the `Dockerfile`, set `DATABASE_URL`.

## API
| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | App, DB and model status |
| POST | `/api/predict` | Score a transaction `{amount, time, features:{V1..V28}}` and save it |
| GET | `/api/transactions?limit=20` | Recent checks |
| DELETE | `/api/transactions` | Clear history |
| GET | `/api/stats` | Totals and fraud rate |
| GET | `/api/sample?kind=fraud\|legit` | Example row from the test set |
| GET | `/api/model-info` | Training metrics |

## Database schema
`transactions(id, created_at, amount, time_seconds, probability, label, risk, features JSON)`

## Notes
- Without `data/creditcard.csv` the app trains on synthetic data and shows a banner saying so. Metrics from the synthetic data are not meaningful; use the Kaggle dataset for your report.
- Change the decision threshold with `FRAUD_THRESHOLD` (lower = catches more fraud, more false alarms).
