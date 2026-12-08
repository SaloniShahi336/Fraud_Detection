"""Train the deployed fraud model: XGBoost with scale_pos_weight (no SMOTE).

Fixes compared with the original notebook script:
  * Column filter, category codes, and medians are learned on the training split
    only, so nothing from validation or test leaks into training.
  * The decision threshold is picked on a separate validation split, and the test
    split is touched once, for the final numbers.
  * Default split is by time (TransactionDT): train on the oldest 60%, validate on
    the next 20%, test on the newest 20%. This mimics scoring future transactions.
    `--split random` repeats the notebook's random 70/30 stratified split.

Run (from the repo root):
    .venv\\Scripts\\python -m src.train --data-dir "D:\\path\\to\\Data Fraud detection"
"""
import argparse
import json
import os
import time
from pathlib import Path

import joblib
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.features import fit_preprocessor, severity_tier, transform

ROOT = Path(__file__).resolve().parents[1]
SEED = 1
XGB_PARAMS = dict(
    n_estimators=200, max_depth=6, learning_rate=0.05,
    eval_metric="auc", random_state=SEED, n_jobs=-1,
)


def read_csv(path: Path) -> pd.DataFrame:
    """Read numeric columns as float32 to halve memory use."""
    head = pd.read_csv(path, nrows=1000)
    dtypes = {
        c: "float32" for c in head.select_dtypes("number").columns
        if c not in ("TransactionID", "isFraud")
    }
    return pd.read_csv(path, dtype=dtypes)


def load(data_dir: Path) -> pd.DataFrame:
    trans = read_csv(data_dir / "train_transaction.csv")
    ident = read_csv(data_dir / "train_identity.csv")
    return trans.merge(ident, on="TransactionID", how="left")


def split(df: pd.DataFrame, how: str):
    if how == "time":
        df = df.sort_values("TransactionDT")
        a, b = int(len(df) * 0.6), int(len(df) * 0.8)
        return df.iloc[:a], df.iloc[a:b], df.iloc[b:]
    train_full, test = train_test_split(
        df, test_size=0.3, random_state=SEED, stratify=df["isFraud"])
    train, val = train_test_split(
        train_full, test_size=0.2, random_state=SEED, stratify=train_full["isFraud"])
    return train, val, test


def at_threshold(y, prob, t) -> dict:
    pred = (prob >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def run(df: pd.DataFrame, how: str) -> tuple[dict, dict]:
    t0 = time.time()
    train, val, test = split(df, how)
    prep = fit_preprocessor(train)
    x_tr, y_tr = transform(train, prep), train["isFraud"].to_numpy()
    x_va, y_va = transform(val, prep), val["isFraud"].to_numpy()
    x_te, y_te = transform(test, prep), test["isFraud"].to_numpy()
    tiers_te = severity_tier(test["TransactionAmt"]).to_numpy()

    spw = float((y_tr == 0).sum() / (y_tr == 1).sum())
    model = xgb.XGBClassifier(scale_pos_weight=spw, **XGB_PARAMS)
    model.fit(x_tr, y_tr)

    # Threshold: best F1 on VALIDATION, then frozen.
    p_va = model.predict_proba(x_va)[:, 1]
    prec, rec, thr = precision_recall_curve(y_va, p_va)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-9)
    threshold = float(thr[f1.argmax()])

    # Test split: used once, here.
    p_te = model.predict_proba(x_te)[:, 1]
    metrics = {
        "split": how,
        "rows": {"train": len(train), "val": len(val), "test": len(test)},
        "fraud_rate": {"train": float(y_tr.mean()), "val": float(y_va.mean()),
                       "test": float(y_te.mean())},
        "n_features": len(prep["features"]),
        "scale_pos_weight": spw,
        "val_roc_auc": float(roc_auc_score(y_va, p_va)),
        "test_roc_auc": float(roc_auc_score(y_te, p_te)),
        "test_pr_auc": float(average_precision_score(y_te, p_te)),
        "threshold": threshold,
        "test_at_threshold": at_threshold(y_te, p_te, threshold),
        "test_at_0.5": at_threshold(y_te, p_te, 0.5),
        "test_by_tier": {},
    }
    for tier in ["Low", "Medium", "High"]:
        m = tiers_te == tier
        metrics["test_by_tier"][tier] = {
            "rows": int(m.sum()), "fraud": int(y_te[m].sum()),
            "roc_auc": float(roc_auc_score(y_te[m], p_te[m])),
            **at_threshold(y_te[m], p_te[m], threshold),
        }
    metrics["minutes"] = round((time.time() - t0) / 60, 1)

    bundle = {"model": model, "prep": prep, "threshold": threshold,
              "metrics": metrics, "xgb_params": XGB_PARAMS}

    with mlflow.start_run(run_name=f"xgb_spw_{how}_split"):
        mlflow.log_params({**XGB_PARAMS, "scale_pos_weight": round(spw, 4),
                           "split": how, "n_features": len(prep["features"]),
                           "imbalance": "scale_pos_weight", "smote": False})
        flat = {k: v for k, v in metrics.items() if isinstance(v, float)}
        flat.update({f"test_{k}": v for k, v in metrics["test_at_threshold"].items()})
        for tier, d in metrics["test_by_tier"].items():
            flat[f"{tier.lower()}_recall"] = d["recall"]
            flat[f"{tier.lower()}_roc_auc"] = d["roc_auc"]
        mlflow.log_metrics(flat)
        mlflow.log_dict(metrics, "metrics.json")
        mlflow.xgboost.log_model(model, name="model")
    return metrics, bundle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path,
                    default=Path(os.environ.get("FRAUD_DATA_DIR", ROOT / "data")))
    ap.add_argument("--split", choices=["time", "random", "both"], default="both")
    ap.add_argument("--save-from", choices=["time", "random"], default="time",
                    help="which run's model is saved to models/ for the API")
    args = ap.parse_args()

    os.chdir(ROOT)  # keep mlflow.db and artifacts inside the repo (both gitignored)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("fraud-detection")

    df = load(args.data_dir)
    print(f"Loaded {df.shape[0]:,} rows x {df.shape[1]} columns", flush=True)

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    splits = ["time", "random"] if args.split == "both" else [args.split]
    for how in splits:
        metrics, bundle = run(df, how)
        (ROOT / "reports" / f"metrics_{how}_split.json").write_text(
            json.dumps(metrics, indent=2))
        print(json.dumps(metrics, indent=2), flush=True)
        if how == args.save_from:
            joblib.dump(bundle, ROOT / "models" / "fraud_model.joblib", compress=3)
            print("Saved models/fraud_model.joblib", flush=True)


if __name__ == "__main__":
    main()
