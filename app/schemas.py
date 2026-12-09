"""Request and response shapes for the API.

Field names match the IEEE-CIS columns so a row can be sent as-is.
Only TransactionAmt is required; anything left out is filled with the
training median (numbers) or treated as missing (categories).
"""
from typing import Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field

Count = Optional[float]


def _count():
    """Optional non-negative number (counts and day gaps)."""
    return Field(default=None, ge=0, le=100_000)


class Transaction(BaseModel):
    # Reject misspelled field names instead of silently ignoring them.
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "TransactionAmt": 42.5, "ProductCD": "W", "card4": "visa", "card6": "debit",
        "P_emaildomain": "yahoo.com", "C1": 1, "C4": 0, "C8": 0, "C14": 1,
        "D2": 180, "D3": 12, "M4": "M0",
    }})

    TransactionAmt: float = Field(..., gt=0, le=1_000_000, description="Amount in USD")
    ProductCD: Optional[Literal["W", "C", "R", "H", "S"]] = None
    card4: Optional[Literal["visa", "mastercard", "american express", "discover"]] = None
    card6: Optional[Literal["debit", "credit", "debit or credit", "charge card"]] = None
    P_emaildomain: Optional[str] = Field(default=None, max_length=100)
    C1: Count = _count()
    C2: Count = _count()
    C4: Count = _count()
    C8: Count = _count()
    C11: Count = _count()
    C14: Count = _count()
    D2: Count = _count()
    D3: Count = _count()
    D15: Count = _count()
    M4: Optional[Literal["M0", "M1", "M2"]] = None
    M5: Optional[Literal["T", "F"]] = None
    M6: Optional[Literal["T", "F"]] = None
    other_features: dict[str, Union[float, str, None]] = Field(
        default_factory=dict,
        description="Any other model column by its dataset name, e.g. {'V70': 0}. "
                    "Unknown names are rejected.",
        max_length=300,
    )


class Prediction(BaseModel):
    fraud_score: float = Field(..., description="Model risk score from 0 to 1. Not a calibrated probability.")
    is_fraud: bool
    label: Literal["fraud", "legit"]
    threshold: float
    severity_tier: Literal["Low", "Medium", "High"]
    model_version: str


class Health(BaseModel):
    status: Literal["ok"]
    model_version: str
    threshold: float
    n_features: int


class ModelInfo(BaseModel):
    model_version: str
    split: str
    threshold: float
    test_rows: int
    test_roc_auc: float
    test_pr_auc: float
    test_precision: float
    test_recall: float
    recall_by_tier: dict[str, float]
