import json
import joblib
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from src.data_pipeline import load_and_split_data


def calculate_psi(expected_bins: list, actual_series: np.ndarray) -> float:
    """Computes Population Stability Index (PSI) between training bins and live data."""
    expected_percents = np.full(len(expected_bins) - 1, 1.0 / (len(expected_bins) - 1))
    actual_counts, _ = np.histogram(actual_series, bins=expected_bins)
    actual_percents = np.clip(actual_counts / max(len(actual_series), 1), 1e-6, 1.0)
    psi = np.sum(
        (actual_percents - expected_percents)
        * np.log(actual_percents / expected_percents)
    )
    return float(psi)


def main():
    _, _, _, _, X_test, y_test = load_and_split_data("data/creditcard.csv")

    prod_pipe = joblib.load("artifacts/fraud_pipeline.joblib")
    baseline_pipe = joblib.load("artifacts/baseline_pipeline.joblib")
    with open("artifacts/model_metadata.json") as f:
        meta = json.load(f)

    threshold = meta["threshold"]

    for name, model, thresh in [
        ("Baseline (LogReg)", baseline_pipe, 0.5),
        ("Production (LightGBM)", prod_pipe, threshold),
    ]:
        probs = model.predict_proba(X_test)[:, 1]
        preds = (probs >= thresh).astype(int)
        cm = confusion_matrix(y_test, preds)
        print(f"\n=== {name} (Threshold = {thresh:.4f}) ===")
        print(f"PR-AUC  : {average_precision_score(y_test, probs):.4f}")
        print(f"ROC-AUC : {roc_auc_score(y_test, probs):.4f}")
        print(f"Precision: {precision_score(y_test, preds, zero_division=0):.4f}")
        print(f"Recall   : {recall_score(y_test, preds):.4f}")
        print(f"F1-Score : {f1_score(y_test, preds):.4f}")
        print(f"Confusion Matrix:\n{cm}")

    psi_amount = calculate_psi(meta["amount_deciles"], X_test["Amount"].values)
    psi_v14 = calculate_psi(meta["v14_deciles"], X_test["V14"].values)
    print(f"\n=== Feature Drift Check (Train vs Test) ===")
    print(f"PSI (Amount): {psi_amount:.4f} | PSI (V14): {psi_v14:.4f}")


if __name__ == "__main__":
    main()
