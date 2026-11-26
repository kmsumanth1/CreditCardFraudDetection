from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from . import ml, schemas
from .database import Base, engine, get_db
from .models import Transaction

STATIC = Path(__file__).resolve().parent.parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    ml.load()
    yield


app = FastAPI(title="FraudShield API", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health(db: Session = Depends(get_db)):
    db.execute(text("SELECT 1"))
    return {"status": "ok", "model_loaded": ml.ready()}


@app.get("/api/model-info")
def model_info():
    return ml.metrics()


@app.get("/api/sample")
def get_sample(kind: str = Query("legit", pattern="^(fraud|legit)$")):
    return ml.sample(kind)


@app.post("/api/predict", response_model=schemas.TransactionOut)
def predict(body: schemas.PredictIn, db: Session = Depends(get_db)):
    unknown = [k for k in body.features if not (k.startswith("V") and k[1:].isdigit()
                                                  and 1 <= int(k[1:]) <= 28)]
    if unknown:
        raise HTTPException(422, f"Unknown feature(s): {', '.join(unknown)}. Use V1 to V28.")
    p, label, risk = ml.predict(body.amount, body.time, body.features)
    tx = Transaction(amount=body.amount, time_seconds=body.time, probability=p,
                     label=label, risk=risk, features=body.features)
    db.add(tx)
    db.commit()
    db.refresh(tx)
    return tx


@app.get("/api/transactions", response_model=list[schemas.TransactionOut])
def transactions(limit: int = Query(20, ge=1, le=200), db: Session = Depends(get_db)):
    q = select(Transaction).order_by(Transaction.id.desc()).limit(limit)
    return db.scalars(q).all()


@app.delete("/api/transactions", status_code=204)
def clear_transactions(db: Session = Depends(get_db)):
    db.query(Transaction).delete()
    db.commit()


@app.get("/api/stats", response_model=schemas.StatsOut)
def stats(db: Session = Depends(get_db)):
    total = db.scalar(select(func.count(Transaction.id))) or 0
    frauds = db.scalar(select(func.count(Transaction.id)).where(Transaction.label == "fraud")) or 0
    avg = db.scalar(select(func.avg(Transaction.probability))) or 0.0
    flagged = db.scalar(select(func.sum(Transaction.amount)).where(Transaction.label == "fraud")) or 0.0
    return schemas.StatsOut(total=total, frauds=frauds,
                            fraud_rate=(frauds / total) if total else 0.0,
                            avg_probability=float(avg), flagged_amount=float(flagged))
