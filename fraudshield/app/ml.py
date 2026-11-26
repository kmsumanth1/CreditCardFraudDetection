import json
import os
import random
from pathlib import Path

import joblib
import numpy as np

MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
THRESHOLD = float(os.getenv("FRAUD_THRESHOLD", "0.5"))

_bundle = None
_samples = {"fraud": [], "legit": []}
_metrics = {}


def load():
    global _bundle, _samples, _metrics
    path = MODEL_DIR / "model.joblib"
    if not path.exists():
        raise RuntimeError("models/model.joblib missing - run `python train.py` first")
    _bundle = joblib.load(path)
    _samples = json.loads((MODEL_DIR / "samples.json").read_text())
    _metrics = json.loads((MODEL_DIR / "metrics.json").read_text())


def ready() -> bool:
    return _bundle is not None


def metrics() -> dict:
    return {**_metrics, "threshold": THRESHOLD}


def sample(kind: str) -> dict:
    return random.choice(_samples[kind])


def risk_level(p: float) -> str:
    return "high" if p >= 0.7 else "medium" if p >= 0.3 else "low"


def predict(amount: float, time: float, features: dict):
    feats = _bundle["features"]
    vec = [float(features.get(f, 0.0)) for f in feats]
    scaled = _bundle["scaler"].transform([[time, amount]])[0]
    X = np.array([vec + [scaled[0], scaled[1]]])
    p = float(_bundle["model"].predict_proba(X)[0, 1])
    label = "fraud" if p >= THRESHOLD else "legit"
    return p, label, risk_level(p)
