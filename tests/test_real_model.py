"""Checks on the real trained model. Skipped when models/fraud_model.joblib is absent
(for example in CI before the model file is committed)."""
import json
from pathlib import Path

import joblib
import pandas as pd
import pytest

from src.features import transform

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "fraud_model.joblib"

pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="trained model file not present")


@pytest.fixture(scope="module")
def scores():
    b = joblib.load(MODEL)
    samples = json.loads((ROOT / "samples" / "sample_transactions.json").read_text())
    out = {}
    for t in samples["transactions"]:
        row = {**{k: v for k, v in t["request"].items() if k != "other_features"},
               **t["request"]["other_features"]}
        out[t["id"]] = float(b["model"].predict_proba(transform(pd.DataFrame([row]), b["prep"]))[0, 1])
    return out, b["threshold"]


def test_everyday_purchases_are_not_flagged(scores):
    s, t = scores
    for sid in ["demo-01", "demo-02", "demo-03"]:
        assert s[sid] < t, sid


def test_obvious_fraud_patterns_are_flagged(scores):
    s, t = scores
    for sid in ["demo-06", "demo-07"]:
        assert s[sid] >= t, sid


def test_saved_metrics_match_the_report(scores):
    b = joblib.load(MODEL)
    report = json.loads((ROOT / "reports" / f"metrics_{b['metrics']['split']}_split.json").read_text())
    assert round(b["metrics"]["test_roc_auc"], 6) == round(report["test_roc_auc"], 6)
