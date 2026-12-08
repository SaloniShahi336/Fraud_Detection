"""Preprocessing shared by training and the API.

Everything here is learned from the TRAINING split only and stored as a plain
dict, so the saved model file holds no custom classes and no raw data.
"""
import numpy as np
import pandas as pd

MISSING_CUTOFF = 0.7          # drop columns more than 70% empty (same rule as the notebook)
MISSING_TOKEN = "missing"     # how an empty categorical value is encoded
UNKNOWN_CODE = -1.0           # a category never seen in training
# Not used as model inputs: the label, the row id, and TransactionDT
# (a timestamp offset that means nothing for a brand new transaction).
NOT_FEATURES = {"isFraud", "TransactionID", "TransactionDT"}


def fit_preprocessor(train: pd.DataFrame) -> dict:
    """Learn kept columns, category codes, and medians from the training split."""
    candidates = [c for c in train.columns if c not in NOT_FEATURES]
    missing = train[candidates].isna().mean()
    features = [c for c in candidates if missing[c] <= MISSING_CUTOFF]
    categorical = [c for c in features if not pd.api.types.is_numeric_dtype(train[c])]
    numeric = [c for c in features if c not in categorical]
    categories = {
        c: sorted(train[c].fillna(MISSING_TOKEN).astype(str).unique().tolist())
        for c in categorical
    }
    medians = {c: float(train[c].median()) for c in numeric}
    return {
        "features": features,
        "categorical": categorical,
        "categories": categories,
        "medians": medians,
    }


def transform(df: pd.DataFrame, prep: dict) -> pd.DataFrame:
    """Turn raw rows into the exact float32 matrix the model was trained on.

    Columns that are absent are treated as empty: numbers get the training
    median, categories get the 'missing' code (or -1 if training never saw one).
    """
    cols = {}
    for c in prep["features"]:
        s = df[c] if c in df.columns else pd.Series(np.nan, index=df.index, dtype="object")
        if c in prep["categorical"]:
            codes = {v: float(i) for i, v in enumerate(prep["categories"][c])}
            cols[c] = s.fillna(MISSING_TOKEN).astype(str).map(codes).fillna(UNKNOWN_CODE)
        else:
            cols[c] = pd.to_numeric(s, errors="coerce").fillna(prep["medians"][c])
    return pd.DataFrame(cols, index=df.index)[prep["features"]].astype("float32")


def severity_tier(amount: pd.Series) -> pd.Series:
    """Low < $50, Medium $50 to $500, High > $500 (same cut points as the notebook)."""
    return pd.Series(
        np.select([amount < 50, amount > 500], ["Low", "High"], default="Medium"),
        index=amount.index,
    )
