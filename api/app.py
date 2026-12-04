"""Minimal inference API.

    pip install fastapi uvicorn
    uvicorn api.app:app --reload

POST /predict with a JSON list of flow records (CICFlowMeter column names).
"""
from __future__ import annotations

import os

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/model.joblib")
bundle = joblib.load(MODEL_PATH)
model, features = bundle["model"], bundle["features"]

app = FastAPI(title="DDoS Detection API", version="1.0.0")


@app.get("/health")
def health():
    return {"status": "ok", "features": features}


@app.post("/predict")
def predict(flows: list[dict]):
    df = pd.DataFrame(flows)
    df.columns = [c.strip() for c in df.columns]
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise HTTPException(status_code=422, detail={"missing_features": missing})
    proba = model.predict_proba(df[features])[:, 1]
    return [{"ddos_probability": float(p), "is_ddos": bool(p >= 0.5)} for p in proba]
