import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import Pipeline
import lightgbm as lgb

from src.data_pipeline import (
    DATA_PATH,
    load_and_split_data,
    build_preprocessor,
    FEATURE_COLS,
)

ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(exist_ok=True)


def find_optimal_threshold(y_true, y_probs, min_precision: float = 0.80) -> float:
    """Selects probability threshold maximizing recall subject to precision SLA."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
    valid_idx = np.where(precisions[:-1] >= min_precision)[0]
    if len(valid_idx) == 0:
        # Fallback to max F1 threshold
        f1_scores = (2 * precisions[:-1] * recalls[:-1]) / (
            precisions[:-1] + recalls[:-1] + 1e-9
        )
        return float(thresholds[np.argmax(f1_scores)])
    best_idx = valid_idx[np.argmax(recalls[valid_idx])]
    return float(thresholds[best_idx])


def main():
    X_train, y_train, X_val, y_val, X_test, y_test = load_and_split_data(DATA_PATH)

    # 1. Baseline Model: Class-Weighted Logistic Regression
    baseline_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)),
        ]
    )
    baseline_pipe.fit(X_train, y_train)
    val_pr_auc_base = average_precision_score(
        y_val, baseline_pipe.predict_proba(X_val)[:, 1]
    )
    print(f"[Baseline] Validation PR-AUC: {val_pr_auc_base:.4f}")

    # 2. Production Model: Cost-Sensitive LightGBM
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos_weight = neg_count / max(pos_count, 1)

    prod_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "clf",
                lgb.LGBMClassifier(
                    n_estimators=300,
                    learning_rate=0.03,
                    num_leaves=31,
                    scale_pos_weight=scale_pos_weight,
                    subsample_for_bin=50000,
                    random_state=42,
                    n_jobs=-1,
                    verbose=-1,
                ),
            ),
        ]
    )
    prod_pipe.fit(X_train, y_train)

    val_probs = prod_pipe.predict_proba(X_val)[:, 1]
    val_pr_auc_prod = average_precision_score(y_val, val_probs)
    optimal_threshold = find_optimal_threshold(y_val, val_probs, min_precision=0.80)

    print(f"[LightGBM] Validation PR-AUC: {val_pr_auc_prod:.4f}")
    print(f"[LightGBM] Tuned Decision Threshold: {optimal_threshold:.4f}")

    # 3. Serialize Model & Reference Distribution Stats (for PSI Drift Monitoring)
    joblib.dump(prod_pipe, ARTIFACTS_DIR / "fraud_pipeline.joblib")
    joblib.dump(baseline_pipe, ARTIFACTS_DIR / "baseline_pipeline.joblib")

    # Save reference quantiles for PSI monitoring on key features
    ref_stats = {
        "threshold": optimal_threshold,
        "feature_cols": FEATURE_COLS,
        "val_pr_auc": float(val_pr_auc_prod),
        "baseline_val_pr_auc": float(val_pr_auc_base),
        "amount_deciles": np.quantile(X_train["amount"], np.linspace(0, 1, 11)).tolist(),
        "device_trust_deciles": np.quantile(
            X_train["device_trust_score"], np.linspace(0, 1, 11)
        ).tolist(),
    }
    with open(ARTIFACTS_DIR / "model_metadata.json", "w") as f:
        json.dump(ref_stats, f, indent=2)

    print("Artifacts saved successfully to artifacts/.")


if __name__ == "__main__":
    main()
