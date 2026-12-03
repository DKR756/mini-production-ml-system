import time
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from serving.app import app
from src.data_pipeline import DATA_PATH


def run_benchmark(n_requests: int = 1000):
    df = pd.read_csv(DATA_PATH).tail(n_requests)
    records = df.drop(columns=["is_fraud", "transaction_id"]).to_dict(orient="records")

    latencies_ms = []
    with TestClient(app) as client:
        # Warm-up requests
        for i in range(20):
            payload = {"transaction_id": f"WARMUP_{i}", **records[i]}
            client.post("/predict", json=payload)

        wall_start = time.perf_counter()
        for i, rec in enumerate(records):
            payload = {"transaction_id": f"BENCH_{i}", **rec}
            t0 = time.perf_counter_ns()
            resp = client.post("/predict", json=payload)
            assert resp.status_code == 200
            latencies_ms.append((time.perf_counter_ns() - t0) / 1e6)
        total_sec = time.perf_counter() - wall_start

    arr = np.array(latencies_ms)
    print(f"=== Online API Latency Benchmark ({n_requests} sequential requests) ===")
    print(f"Throughput : {n_requests / total_sec:.1f} req/sec")
    print(f"p50 Latency: {np.percentile(arr, 50):.2f} ms")
    print(f"p95 Latency: {np.percentile(arr, 95):.2f} ms")
    print(f"p99 Latency: {np.percentile(arr, 99):.2f} ms")
    print(f"Max Latency: {np.max(arr):.2f} ms")


if __name__ == "__main__":
    run_benchmark(1000)
