"""Train the fraud model and save it to models/.

Uses data/creditcard.csv (Kaggle "Credit Card Fraud Detection") if present.
Otherwise a synthetic dataset is generated so the app still runs end to end.
"""
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
CSV = Path(os.getenv("DATASET_PATH", "data/creditcard.csv"))
OUT = Path(os.getenv("MODEL_DIR", "models"))
FEATURES = [f"V{i}" for i in range(1, 29)]


def load():
    if CSV.exists():
        print(f"Loading {CSV}")
        return pd.read_csv(CSV), "kaggle"
    print("creditcard.csv not found -> generating synthetic demo data")
    rng = np.random.default_rng(SEED)
    X, y = make_classification(n_samples=60000, n_features=28, n_informative=14,
                               n_redundant=4, weights=[0.99], class_sep=1.5,
                               flip_y=0.002, random_state=SEED)
    df = pd.DataFrame(X, columns=FEATURES)
    df["Time"] = rng.uniform(0, 172800, len(df))
    df["Amount"] = rng.lognormal(3.5, 1.2, len(df)) * np.where(y == 1, 2.5, 1.0)
    df["Class"] = y
    return df, "synthetic"


def main():
    df, source = load()
    df = df.drop_duplicates().reset_index(drop=True)

    X_raw = df[FEATURES + ["Time", "Amount"]].values
    y = df["Class"].values
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_raw, y, test_size=0.2, stratify=y, random_state=SEED)

    scaler = StandardScaler().fit(X_tr[:, -2:])   # Time, Amount
    def prep(a):
        a = a.copy()
        a[:, -2:] = scaler.transform(a[:, -2:])
        return a

    model = RandomForestClassifier(
        n_estimators=100, max_depth=12, min_samples_leaf=3,
        class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)
    model.fit(prep(X_tr), y_tr)

    proba = model.predict_proba(prep(X_te))[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "data_source": source,
        "rows": int(len(df)),
        "fraud_rate": round(float(y.mean()), 5),
        "precision": round(float(precision_score(y_te, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_te, pred)), 4),
        "f1": round(float(f1_score(y_te, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_te, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_te, proba)), 4),
        "model": "Random Forest (class-weighted)",
    }
    print(json.dumps(metrics, indent=2))

    # Demo samples: frauds the model catches, and clearly legitimate rows
    cols = FEATURES + ["Time", "Amount"]
    te = pd.DataFrame(X_te, columns=cols)
    te["p"] = proba
    te["y"] = y_te
    fraud = te[te.y == 1].sort_values("p", ascending=False).head(8)
    legit = te[te.y == 0].sort_values("p").head(200).sample(8, random_state=SEED)
    samples = {k: v[cols].round(5).to_dict("records")
               for k, v in (("fraud", fraud), ("legit", legit))}

    OUT.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "scaler": scaler, "features": FEATURES},
                OUT / "model.joblib", compress=3)
    (OUT / "samples.json").write_text(json.dumps(samples))
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Saved model to {OUT}/")


if __name__ == "__main__":
    main()
