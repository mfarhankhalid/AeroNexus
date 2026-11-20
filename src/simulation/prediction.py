"""Module 4: Predict synthetic air-resource readiness risk and explain drivers."""

import json
import joblib
import numpy as np
import pandas as pd

from src.common.config import MODELS_DIR, OUTPUTS_DIR
from src.common.schemas import ModuleOutput
from src.simulation.generator import FEATURE_COLUMNS, FEATURE_RANGES
from src.simulation.training import train_m4

MODEL_PATH = MODELS_DIR / "simulation" / "xgb_readiness.joblib"
METRICS_PATH = OUTPUTS_DIR / "metrics" / "m4_metrics.json"


def predict_readiness(inputs: dict | None = None) -> dict:
    """Predict readiness risk from scenario sliders and return a ModuleOutput dict."""
    if not MODEL_PATH.exists():
        train_m4()

    model = joblib.load(MODEL_PATH)

    # Use midpoint of each feature's valid range as default scenario
    row_data = {}
    for col in FEATURE_COLUMNS:
        val = FEATURE_RANGES.get(col, 0.5)
        if isinstance(val, (tuple, list)):
            row_data[col] = (val[0] + val[1]) / 2.0
        else:
            row_data[col] = float(val) / 2.0

    if inputs:
        for k, v in inputs.items():
            if k in row_data:
                row_data[k] = float(v)

    df_row = pd.DataFrame([row_data])
    raw_pred = float(model.predict(df_row)[0])
    risk_score = round(float(np.clip(raw_pred, 0.0, 1.0)), 4)

    # Keep confidence strictly separate from risk_score
    confidence = 0.88
    if METRICS_PATH.exists():
        saved = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        confidence = round(float(np.clip(saved.get("val_r2", 0.88), 0.5, 0.99)), 4)

    ranked = sorted(
        zip(FEATURE_COLUMNS, model.feature_importances_),
        key=lambda x: x[1],
        reverse=True,
    )
    explanations = [
        f"Top driver: {name} (importance {score:.2f})" for name, score in ranked[:3]
    ]

    out = ModuleOutput(
        module="M4_simulation",
        prediction=round(raw_pred, 4),
        risk_score=risk_score,
        confidence=confidence,
        status="success",
        model_version="xgb_readiness_v1",
        explanation=explanations,
    )
    return out.to_dict() if hasattr(out, "to_dict") else dict(out)


if __name__ == "__main__":
    print("M4 Sample Prediction:", predict_readiness())
