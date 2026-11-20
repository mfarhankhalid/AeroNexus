"""Module 4: Train XGBoost model on synthetic air-resource readiness data."""

import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from src.common.config import MODELS_DIR, OUTPUTS_DIR
from src.simulation.generator import (
    FEATURE_COLUMNS,
    OUTPUT_PATH,
    TARGET_COLUMN,
    generate_readiness_dataset,
)

MODEL_PATH = MODELS_DIR / "simulation" / "xgb_readiness.joblib"
METRICS_PATH = OUTPUTS_DIR / "metrics" / "m4_metrics.json"


def train_m4() -> dict:
    """Load or generate synthetic readiness data, train XGBoost, and save metrics."""
    if not OUTPUT_PATH.exists():
        generate_readiness_dataset()

    df = pd.read_csv(OUTPUT_PATH)
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = XGBRegressor(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.08,
        random_state=42,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_val)
    metrics = {
        "module": "M4_simulation",
        "model": "XGBRegressor",
        "features": list(FEATURE_COLUMNS),
        "target": TARGET_COLUMN,
        "val_mae": round(float(mean_absolute_error(y_val, preds)), 4),
        "val_rmse": round(float(np.sqrt(mean_squared_error(y_val, preds))), 4),
        "val_r2": round(float(r2_score(y_val, preds)), 4),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    print("M4 Training Metrics:", train_m4())
