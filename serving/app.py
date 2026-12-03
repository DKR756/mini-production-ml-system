import json
import time
import logging
from contextlib import asynccontextmanager
import joblib
import pandas as pd
from fastapi import FastAPI

from serving.schemas import TransactionRequest, PredictionResponse
from src.data_pipeline import FEATURE_COLS

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("fraud-api")

MODEL_STATE = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        MODEL_STATE["pipeline"] = joblib.load("artifacts/fraud_pipeline.joblib")
        with open("artifacts/model_metadata.json") as f:
            meta = json.load(f)
        MODEL_STATE["threshold"] = meta["threshold"]
        MODEL_STATE["healthy"] = True
        logger.info("Loaded fraud_pipeline.joblib successfully.")
    except Exception as exc:
        logger.error(f"Failed to load model artifact: {exc}")
        MODEL_STATE["healthy"] = False
    yield
    MODEL_STATE.clear()


app = FastAPI(
    title="Real-Time Fraud Detection Service",
    version="1.0.0",
    lifespan=lifespan,
)


def rule_based_fallback(tx: TransactionRequest) -> tuple[float, bool]:
    """
    Graceful degradation heuristic if ML inference fails or times out.
    Flags high-value transactions during unusual hours (00:00 - 05:00).
    """
    hour = (tx.Time // 3600) % 24
    high_risk = (tx.Amount > 2500.0) or (tx.Amount > 1000.0 and 0 <= hour <= 5)
    return (0.85, True) if high_risk else (0.05, False)


@app.get("/health")
def health_check():
    return {
        "status": "ok" if MODEL_STATE.get("healthy") else "degraded",
        "model_loaded": bool(MODEL_STATE.get("healthy")),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_fraud(tx: TransactionRequest):
    start_ns = time.perf_counter_ns()
    threshold = MODEL_STATE.get("threshold", 0.5)

    try:
        if not MODEL_STATE.get("healthy"):
            raise RuntimeError("ML model unavailable")

        row = tx.model_dump()
        row["Hour_of_Day"] = (row["Time"] // 3600) % 24
        df = pd.DataFrame([{col: row[col] for col in FEATURE_COLS}])

        prob = float(MODEL_STATE["pipeline"].predict_proba(df)[0, 1])
        is_fraud = prob >= threshold
        mode = "ml_model"

    except Exception as exc:
        logger.warning(f"Falling back to heuristic for {tx.transaction_id}: {exc}")
        prob, is_fraud = rule_based_fallback(tx)
        mode = "fallback_heuristic"

    latency_ms = (time.perf_counter_ns() - start_ns) / 1e6
    logger.info(
        f"tx_id={tx.transaction_id} mode={mode} prob={prob:.4f} "
        f"fraud={is_fraud} latency_ms={latency_ms:.2f}"
    )

    return PredictionResponse(
        transaction_id=tx.transaction_id,
        fraud_probability=round(prob, 6),
        is_fraud=is_fraud,
        decision_threshold=round(threshold, 6),
        serving_mode=mode,
        latency_ms=round(latency_ms, 3),
    )
