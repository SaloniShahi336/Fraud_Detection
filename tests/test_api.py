"""API behaviour and input validation, run against a tiny fake model."""
import json
from pathlib import Path

import pytest

from tests.conftest import FAKE_THRESHOLD

SAMPLES = json.loads(
    (Path(__file__).resolve().parents[1] / "samples" / "sample_transactions.json").read_text())


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["threshold"] == FAKE_THRESHOLD
    assert body["n_features"] > 0


def test_model_info(client):
    r = client.get("/model-info")
    assert r.status_code == 200
    assert r.json()["threshold"] == FAKE_THRESHOLD


def test_predict_response_shape(client):
    r = client.post("/predict", json={"TransactionAmt": 42.5, "ProductCD": "W", "C1": 1})
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["fraud_score"] <= 1.0
    assert body["is_fraud"] == (body["fraud_score"] >= body["threshold"])
    assert body["label"] == ("fraud" if body["is_fraud"] else "legit")
    assert body["severity_tier"] == "Low"


def test_riskier_transaction_scores_higher(client):
    """The fake model learned that high C1 and ProductCD 'C' mean fraud."""
    low = client.post("/predict", json={"TransactionAmt": 50, "ProductCD": "W", "C1": 0}).json()
    high = client.post("/predict", json={"TransactionAmt": 50, "ProductCD": "C", "C1": 9}).json()
    assert high["fraud_score"] > low["fraud_score"]


def test_samples_endpoint_returns_the_demo_file(client):
    r = client.get("/samples")
    assert r.status_code == 200
    assert len(r.json()["transactions"]) == len(SAMPLES["transactions"])


@pytest.mark.parametrize("sample", SAMPLES["transactions"], ids=lambda s: s["id"])
def test_every_demo_sample_is_a_valid_request(client, sample):
    # other_features names are checked against the model's columns, so drop
    # them here: the fake model does not have every V column.
    body = {k: v for k, v in sample["request"].items() if k != "other_features"}
    assert client.post("/predict", json=body).status_code == 200


@pytest.mark.parametrize("body, reason", [
    ({"C1": 1}, "amount is required"),
    ({"TransactionAmt": 0}, "amount must be positive"),
    ({"TransactionAmt": -5}, "amount must be positive"),
    ({"TransactionAmt": 2_000_000}, "amount has an upper limit"),
    ({"TransactionAmt": "ten"}, "amount must be a number"),
    ({"TransactionAmt": 10, "Transaction_Amt": 10}, "misspelled fields are rejected"),
    ({"TransactionAmt": 10, "card6": "bitcoin"}, "card6 must be an allowed value"),
    ({"TransactionAmt": 10, "ProductCD": "Z"}, "ProductCD must be an allowed value"),
    ({"TransactionAmt": 10, "C1": -1}, "counts cannot be negative"),
    ({"TransactionAmt": 10, "other_features": {"V9999": 1}}, "unknown column names are rejected"),
    ({"TransactionAmt": 10, "other_features": {"V70": "abc"}}, "numeric columns need numbers"),
    ({"TransactionAmt": 10, "other_features": {"C1": 3}}, "named fields go at the top level"),
])
def test_bad_input_is_rejected(client, body, reason):
    r = client.post("/predict", json=body)
    assert r.status_code == 422, reason


def test_empty_body_is_rejected(client):
    assert client.post("/predict", content=b"", headers={"Content-Type": "application/json"}).status_code == 422
