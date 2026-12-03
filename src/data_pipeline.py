import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

FEATURE_COLS = [f"V{i}" for i in range(1, 29)] + ["Amount", "Hour_of_Day"]
TARGET_COL = "Class"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Stateless row-level feature transformations (safe from data leakage)."""
    out = df.copy()
    # Convert elapsed seconds to cyclical hour of day (0-23)
    out["Hour_of_Day"] = (out["Time"] // 3600) % 24
    return out


def load_and_split_data(csv_path: str):
    """Loads raw dataset and performs a strict chronological 70/15/15 split."""
    df = pd.read_csv(csv_path)
    df = df.sort_values("Time").reset_index(drop=True)
    df = engineer_features(df)

    n = len(df)
    train_end = int(0.70 * n)
    val_end = int(0.85 * n)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL]
    X_val, y_val = val_df[FEATURE_COLS], val_df[TARGET_COL]
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL]

    return X_train, y_train, X_val, y_val, X_test, y_test


def build_preprocessor() -> ColumnTransformer:
    """
    Fits strictly on X_train. Uses SimpleImputer for missing-value resilience
    and RobustScaler on Amount/Hour_of_Day to handle extreme transaction outliers.
    """
    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, FEATURE_COLS),
        ],
        remainder="drop",
    )
    return preprocessor
