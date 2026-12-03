from typing import Optional
from pydantic import BaseModel, Field, field_validator
import math


class TransactionRequest(BaseModel):
    transaction_id: str = Field(..., min_length=1, max_length=64, examples=["TXN_998123"])
    amount: float = Field(..., ge=0, le=1_000_000)
    transaction_hour: int = Field(..., ge=0, le=23)
    merchant_category: str = Field(..., min_length=1)
    foreign_transaction: int = Field(..., ge=0, le=1)
    location_mismatch: int = Field(..., ge=0, le=1)
    device_trust_score: int = Field(..., ge=0, le=100)
    velocity_last_24h: int = Field(..., ge=0)
    cardholder_age: int = Field(..., ge=0, le=120)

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
