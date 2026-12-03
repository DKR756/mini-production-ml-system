from fastapi.testclient import TestClient
from serving.app import app, MODEL_STATE

SAMPLE_VALID_TX = {
    "transaction_id": "TXN_TEST_001",
    "amount": 125.50,
    "transaction_hour": 12,
    "merchant_category": "Grocery",
    "foreign_transaction": 0,
    "location_mismatch": 0,
    "device_trust_score": 75,
    "velocity_last_24h": 2,
    "cardholder_age": 40,
}


def test_valid_prediction():
    with TestClient(app) as client:
        resp = client.post("/predict", json=SAMPLE_VALID_TX)
        assert resp.status_code == 200
        body = resp.json()
        assert body["serving_mode"] == "ml_model"
        assert 0.0 <= body["fraud_probability"] <= 1.0


def test_malformed_payload_rejected():
    bad_payload = {**SAMPLE_VALID_TX, "amount": -50.0}
    with TestClient(app) as client:
        resp = client.post("/predict", json=bad_payload)
        assert resp.status_code == 422


def test_fallback_degradation():
    with TestClient(app) as client:
        MODEL_STATE["healthy"] = False  # Simulate corrupted/unloaded model
        resp = client.post("/predict", json=SAMPLE_VALID_TX)
        assert resp.status_code == 200
        assert resp.json()["serving_mode"] == "fallback_heuristic"
