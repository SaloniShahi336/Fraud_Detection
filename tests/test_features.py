"""Preprocessing: the same function feeds training and the API, so it must be exact."""
import numpy as np
import pandas as pd

from src.features import UNKNOWN_CODE, fit_preprocessor, severity_tier, transform


def test_drops_ids_time_label_and_mostly_empty_columns(synthetic_df):
    prep = fit_preprocessor(synthetic_df)
    for col in ["isFraud", "TransactionID", "TransactionDT", "mostly_empty"]:
        assert col not in prep["features"]
    assert "TransactionAmt" in prep["features"]


def test_output_has_every_feature_in_order_with_no_gaps(synthetic_df):
    prep = fit_preprocessor(synthetic_df)
    out = transform(synthetic_df.head(50), prep)
    assert list(out.columns) == prep["features"]
    assert (out.dtypes == "float32").all()
    assert not out.isna().any().any()


def test_missing_columns_get_training_median(synthetic_df):
    prep = fit_preprocessor(synthetic_df)
    out = transform(pd.DataFrame([{"TransactionAmt": 10.0}]), prep)
    assert out.loc[0, "C1"] == np.float32(prep["medians"]["C1"])
    assert out.loc[0, "TransactionAmt"] == np.float32(10.0)


def test_unseen_category_gets_unknown_code(synthetic_df):
    prep = fit_preprocessor(synthetic_df)
    out = transform(pd.DataFrame([{"TransactionAmt": 10.0, "card4": "not-a-card"}]), prep)
    assert out.loc[0, "card4"] == UNKNOWN_CODE


def test_preprocessor_learns_from_the_rows_it_is_given_only(synthetic_df):
    """Medians come from the training split, so changing other rows must not move them."""
    train = synthetic_df.iloc[:1000]
    prep_a = fit_preprocessor(train)
    shifted = synthetic_df.copy()
    shifted.loc[1000:, "C1"] = 999
    prep_b = fit_preprocessor(shifted.iloc[:1000])
    assert prep_a["medians"] == prep_b["medians"]


def test_severity_tier_cut_points():
    amounts = pd.Series([0.01, 49.99, 50.0, 500.0, 500.01, 5000.0])
    assert severity_tier(amounts).tolist() == ["Low", "Low", "Medium", "Medium", "High", "High"]
