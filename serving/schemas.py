from typing import Optional
from pydantic import BaseModel, Field, field_validator
import math


class TransactionRequest(BaseModel):
    transaction_id: str = Field(..., min_length=1, max_length=64, examples=["TXN_998123"])
    Time: float = Field(..., ge=0, description="Seconds elapsed since first transaction")
    Amount: float = Field(..., ge=0, le=1_000_000, description="Transaction amount in USD")
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float

    @field_validator("*")
    @classmethod
    def reject_nan_or_inf(cls, v):
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            raise ValueError("NaN or Infinite float values are not permitted.")
        return v


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    is_fraud: bool
    decision_threshold: float
    serving_mode: str  # "ml_model" or "fallback_heuristic"
    latency_ms: float
