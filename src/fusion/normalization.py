"""Score normalization and dashboard adapters for the fusion layer.

Contains:
  - Base normalization utilities (clamp01, normalize_risk, etc.)
  - Dashboard adapter functions (get_m1_output, get_m2_output, ...)
  - classify_risk_level alias for the dashboard
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


# ============================================================
# BASE NORMALIZATION UTILITIES
# ============================================================

def clamp01(x: float) -> float:
    """Clamp a value to [0, 1]."""
    try:
        return float(max(0.0, min(1.0, float(x))))
    except (TypeError, ValueError):
        return 0.0


def normalize_risk(raw: float) -> float:
    """Normalize a raw risk score into [0, 1]."""
    return clamp01(raw)


def normalize_confidence(raw: float) -> float:
    """Normalize a raw confidence into [0, 1]."""
    return clamp01(raw)


def risk_to_category(risk: float) -> str:
    """Map a fused risk score to a categorical label."""
    risk = clamp01(risk)
    if risk > 0.66:
        return "HIGH"
    if risk > 0.33:
        return "MEDIUM"
    return "LOW"


# ============================================================
# DASHBOARD ADAPTERS
# ============================================================

def classify_risk_level(risk: float) -> str:
    """Dashboard-facing alias for risk_to_category."""
    return risk_to_category(risk)


def _ensure_dict(result) -> dict:
    """Coerce a ModuleOutput or dict into a plain dashboard-safe dict."""
    if result is None:
        return {}
    if hasattr(result, "to_dict"):
        return result.to_dict()
    if isinstance(result, dict):
        return dict(result)
    try:
        return dict(result)
    except Exception:
        return {}


def get_m1_output(
    dataset_name: str = "FD001",
    engine_id: str = "1",
    cycle: int | None = None,
    split: str = "test",
) -> dict:
    """Dashboard adapter for M1 — uses synthetic data to guarantee an output."""
    from src.maintenance.prediction import predict_rul, load_best_model_and_metadata
    import numpy as np
    
    try:
        # Load the model to check feature count
        model, scaler, active_features = load_best_model_and_metadata(dataset_name.upper())
        n_feats = scaler.mean_.shape[0] if hasattr(scaler, 'mean_') else len(active_features)
        
        # Create synthetic input (zeros)
        features = np.zeros((1, n_feats), dtype=np.float32)
        
        # Predict
        result = predict_rul(dataset_name.upper(), features,
                             {"engine_id": engine_id, "cycle": cycle or 100})
        return _ensure_dict(result)
        
    except Exception as e:
        # Fallback error
        return {
            "module": "maintenance", "prediction": None, "risk_score": 0.0,
            "confidence": 0.0, "status": "unavailable", "model_version": "unknown",
            "explanation": [f"M1 error: {str(e)}"],
        }

def get_m2_output(
    csv_path: str = "data/raw/opensky/test.csv",
    scenario: str | None = None,
) -> dict:
    """Dashboard adapter for M2 — wraps predict_trajectory_from_csv."""
    from src.trajectory.prediction import predict_trajectory_from_csv
    try:
        result = predict_trajectory_from_csv(csv_path)
        return _ensure_dict(result)
    except Exception as e:
        logger.error(f"M2 adapter error: {e}")
        return {
            "module": "trajectory",
            "prediction": None,
            "risk_score": 0.0,
            "confidence": 0.0,
            "status": "unavailable",
            "model_version": "unknown",
            "explanation": [f"M2 unavailable: {e}"],
        }



def get_m3_output(image_path: str | None = None) -> dict:
    """Dashboard adapter for M3 — wraps predict_image."""
    from pathlib import Path
    from src.recognition.prediction import predict_image
    try:
        if image_path is None:
            # Use the specific test image we know exists
            image_path = "data/raw/mar20/JPEGImages/1.jpg"
        result = predict_image(image_path)
        return _ensure_dict(result)
    except Exception as e:
        ...
def get_m4_output(inputs: dict | None = None) -> dict:
    """Dashboard adapter for M4 — wraps predict_readiness."""
    from src.simulation.prediction import predict_readiness
    try:
        result = predict_readiness(inputs)
        return _ensure_dict(result)
    except Exception as e:
        logger.error(f"M4 adapter error: {e}")
        return {
            "module": "simulation",
            "prediction": None,
            "risk_score": 0.0,
            "confidence": 0.0,
            "status": "unavailable",
            "model_version": "unknown",
            "explanation": [f"M4 unavailable: {e}"],
        }