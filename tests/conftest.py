"""Shared test fixtures.

CI has no Kaggle data and no trained model, so these fixtures train a tiny
XGBoost model on synthetic rows that use the same column names. That lets the
tests exercise the real preprocessing and API code end to end.
"""
import os

import joblib
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from src.features import fit_preprocessor, transform

FAKE_THRESHOLD = 0.5


def make_synthetic(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Random transactions where fraud is more likely with high C1 and ProductCD 'C'."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "TransactionID": np.arange(n),
        "TransactionDT": np.arange(n) * 60.0,
        "TransactionAmt": rng.gamma(2.0, 60.0, n).astype("float32"),
        "ProductCD": rng.choice(["W", "C", "R", "H", "S"], n, p=[0.7, 0.12, 0.08, 0.06, 0.04]),
        "card4": rng.choice(["visa", "mastercard", "discover"], n),
        "card6": rng.choice(["debit", "credit"], n),
        "P_emaildomain": rng.choice(["gmail.com", "yahoo.com", None], n),
        "C1": rng.poisson(2, n).astype("float32"),
        "C4": rng.poisson(0.5, n).astype("float32"),
        "D2": rng.uniform(0, 600, n).astype("float32"),
        "M4": rng.choice(["M0", "M1", "M2", None], n),
        "V70": rng.integers(0, 3, n).astype("float32"),
        "mostly_empty": np.where(rng.random(n) < 0.9, np.nan, 1.0),  # >70% missing: dropped
    })
    logit = -3 + 0.6 * df["C1"] + 1.5 * (df["ProductCD"] == "C")
    df["isFraud"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


@pytest.fixture(scope="session")
def synthetic_df() -> pd.DataFrame:
    return make_synthetic()


@pytest.fixture(scope="session")
def fake_bundle(synthetic_df) -> dict:
    prep = fit_preprocessor(synthetic_df)
    model = xgb.XGBClassifier(n_estimators=30, max_depth=3, random_state=0, n_jobs=1)
    model.fit(transform(synthetic_df, prep), synthetic_df["isFraud"])
    return {"model": model, "prep": prep, "threshold": FAKE_THRESHOLD,
            "metrics": {"split": "synthetic"}, "xgb_params": {}}


@pytest.fixture(scope="session")
def client(fake_bundle, tmp_path_factory):
    """A TestClient for the real FastAPI app, loaded with the fake model."""
    path = tmp_path_factory.mktemp("model") / "fake_model.joblib"
    joblib.dump(fake_bundle, path)
    os.environ["MODEL_PATH"] = str(path)

    import app.main as main  # imported here so MODEL_PATH is read after we set it
    main.MODEL_PATH = path
    from fastapi.testclient import TestClient
    with TestClient(main.app) as c:  # the with-block runs startup, which loads the model
        yield c
