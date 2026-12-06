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

_MODEL = None
_CONFIDENCE = None


def _load():
    """Lazy-load model and confidence from saved metrics."""
    global _MODEL, _CONFIDENCE
    if _MODEL is None:
        if not MODEL_PATH.exists():
            train_m4()
        _MODEL = joblib.load(MODEL_PATH)

    if _CONFIDENCE is None:
        if METRICS_PATH.exists():
            saved = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            _CONFIDENCE = float(np.clip(saved.get("val_r2", 0.88), 0.5, 0.99))
        else:
            _CONFIDENCE = 0.88


def predict_readiness(inputs: dict | None = None) -> ModuleOutput:
    """
    Predict readiness risk from scenario inputs.

    Args:
        inputs: dict with any subset of:
            maintenance_backlog, technician_availability, spare_parts_stock,
            weather_severity, schedule_pressure, fleet_utilization
        Missing keys default to midpoint of the generator's feature range.

    Returns:
        ModuleOutput with:
            prediction = {"readiness_risk": r, "readiness_score": 1-r}
            risk_score = r          (higher = less ready)
            confidence = val_r2     (model's own certainty)
    """
    _load()

    # Build input row (default = midpoint of feature range)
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
    raw_pred = float(_MODEL.predict(df_row)[0])
    risk_score = float(np.clip(raw_pred, 0.0, 1.0))
    readiness_score = float(1.0 - risk_score)

    # Explanations from SHAP-style feature importances
    ranked = sorted(
        zip(FEATURE_COLUMNS, _MODEL.feature_importances_),
        key=lambda x: x[1],
        reverse=True,
    )
    explanations = [
        f"Top driver: {name} (importance {score:.2f})"
        for name, score in ranked[:3]
    ]
    explanations.append(
        f"Readiness score {readiness_score:.3f} (risk {risk_score:.3f})"
    )

    return ModuleOutput(
        module="simulation",                 # ← FIXED: was "M4_simulation"
        prediction={
            "readiness_risk": round(risk_score, 4),
            "readiness_score": round(readiness_score, 4),
            "input_features": row_data,
        },
        risk_score=round(risk_score, 4),
        confidence=round(_CONFIDENCE, 4),
        status="success",
        model_version="xgb_readiness_v1",
        explanation=explanations,
    )


if __name__ == "__main__":
    # --- smoke test: default (midpoint) ---
    print("=== Default scenario ===")
    result = predict_readiness()
    print(json.dumps(result.to_dict(), indent=2, default=str))

    # --- smoke test: perfect readiness (all factors favorable) ---
    print("\n=== Perfect readiness ===")
    perfect = predict_readiness({
        "maintenance_backlog": 0.0,
        "technician_availability": 1.0,
        "spare_parts_stock": 1.0,
        "weather_severity": 0.0,
        "schedule_pressure": 0.0,
        "fleet_utilization": 0.5,
    })
    print(f"readiness_score: {perfect.prediction['readiness_score']:.3f}  "
          f"risk: {perfect.risk_score:.3f}")

    # --- smoke test: worst case (all factors bad) ---
    print("\n=== Poor readiness ===")
    poor = predict_readiness({
        "maintenance_backlog": 100.0,
        "technician_availability": 0.0,
        "spare_parts_stock": 0.0,
        "weather_severity": 10.0,
        "schedule_pressure": 1.0,
        "fleet_utilization": 1.0,
    })
    print(f"readiness_score: {poor.prediction['readiness_score']:.3f}  "
          f"risk: {poor.risk_score:.3f}")