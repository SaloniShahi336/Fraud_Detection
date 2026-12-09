"""Fraud detection API.

Run locally (from the repo root):
    .venv\\Scripts\\uvicorn app.main:app --reload
then open http://127.0.0.1:8000/docs
"""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from app.schemas import Health, ModelInfo, Prediction, Transaction
from src.features import severity_tier, transform

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.environ.get("MODEL_PATH", ROOT / "models" / "fraud_model.joblib"))
SAMPLES_PATH = ROOT / "samples" / "sample_transactions.json"

state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    bundle = joblib.load(MODEL_PATH)
    state["bundle"] = bundle
    state["version"] = f"xgb_spw_{bundle['metrics']['split']}_split"
    yield
    state.clear()


app = FastAPI(
    title="Fraud Detection API",
    description="Scores a card transaction with an XGBoost model trained on the "
                "IEEE-CIS Fraud Detection dataset. Returns a risk score and a label.",
    version="1.0.0",
    lifespan=lifespan,
)


def to_row(txn: Transaction) -> dict:
    """Merge the named fields with other_features, checking the extra names and types."""
    prep = state["bundle"]["prep"]
    named = txn.model_dump(exclude={"other_features"})
    extra = txn.other_features
    unknown = sorted(set(extra) - set(prep["features"]))
    if unknown:
        raise HTTPException(422, f"Unknown feature names in other_features: {unknown[:10]}")
    dupes = sorted(set(extra) & set(named))
    if dupes:
        raise HTTPException(422, f"Send these as top-level fields, not in other_features: {dupes}")
    wrong = sorted(k for k, v in extra.items()
                   if k not in prep["categorical"] and isinstance(v, str))
    if wrong:
        raise HTTPException(422, f"These features must be numbers: {wrong[:10]}")
    return {**named, **extra}


@app.get("/health", response_model=Health)
def health() -> Health:
    b = state["bundle"]
    return Health(status="ok", model_version=state["version"],
                  threshold=round(b["threshold"], 4), n_features=len(b["prep"]["features"]))


@app.get("/model-info", response_model=ModelInfo)
def model_info() -> ModelInfo:
    """Held-out test metrics saved with the model at training time."""
    b = state["bundle"]
    m = b["metrics"]
    at_t = m.get("test_at_threshold", {})
    return ModelInfo(
        model_version=state["version"],
        split=m.get("split", "unknown"),
        threshold=round(b["threshold"], 4),
        test_rows=m.get("rows", {}).get("test", 0),
        test_roc_auc=round(m.get("test_roc_auc", 0.0), 4),
        test_pr_auc=round(m.get("test_pr_auc", 0.0), 4),
        test_precision=round(at_t.get("precision", 0.0), 4),
        test_recall=round(at_t.get("recall", 0.0), 4),
        recall_by_tier={t: round(d["recall"], 4) for t, d in m.get("test_by_tier", {}).items()},
    )


@app.post("/predict", response_model=Prediction)
def predict(txn: Transaction) -> Prediction:
    b = state["bundle"]
    row = pd.DataFrame([to_row(txn)])
    score = float(b["model"].predict_proba(transform(row, b["prep"]))[0, 1])
    is_fraud = score >= b["threshold"]
    return Prediction(
        fraud_score=round(score, 4),
        is_fraud=is_fraud,
        label="fraud" if is_fraud else "legit",
        threshold=round(b["threshold"], 4),
        severity_tier=severity_tier(pd.Series([txn.TransactionAmt])).iloc[0],
        model_version=state["version"],
    )


@app.get("/samples")
def samples() -> dict:
    """The made-up demo transactions (no real Kaggle rows)."""
    return json.loads(SAMPLES_PATH.read_text())
