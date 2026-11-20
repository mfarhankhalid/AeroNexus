"""Normalize and gather standardized ModuleOutput dicts across M1, M2, M3, and M4."""

from src.common.schemas import ModuleOutput
from src.maintenance.prediction import predict_rul_for_engine
from src.simulation.prediction import predict_readiness


def classify_risk_level(score: float) -> str:
    """Map a normalized [0.0, 1.0] risk score to an academic risk tier."""
    if score < 0.25:
        return "Low"
    if score < 0.50:
        return "Moderate"
    if score < 0.75:
        return "Elevated"
    return "High"


def get_m1_output(subset: str = "FD001", engine_index: int = 0) -> dict:
    """Fetch real engine predictive maintenance output from Module 1."""
    try:
        engine_id = str(max(1, engine_index + 1))
        res = predict_rul_for_engine(dataset_name=subset, engine_id=engine_id, cycle=30)
        data = res.to_dict() if hasattr(res, "to_dict") else dict(res)
        data["module"] = "M1_maintenance"
        return data
    except Exception as exc:
        return ModuleOutput(
            module="M1_maintenance",
            prediction=None,
            risk_score=0.0,
            confidence=0.0,
            status="unavailable",
            model_version="unavailable",
            explanation=[f"M1 unavailable: {exc}"],
        ).to_dict()




def get_m2_output(scenario: str = "Normal Corridor") -> dict:
    """Fetch M2 trajectory output (realistic adapter until Laiyba's M2 merges)."""
    presets = {
        "Normal Corridor": (0.14, 0.89, ["Altitude and airspeed within normal flight envelope"]),
        "Minor Route Deviation": (0.48, 0.84, ["Cross-track drift detected near waypoint sector 4"]),
        "Severe Altitude Anomaly": (0.82, 0.91, ["Rapid vertical rate deviation and holding loop anomaly"]),
    }
    risk, conf, notes = presets.get(scenario, presets["Normal Corridor"])
    return ModuleOutput(
        module="M2_trajectory",
        prediction=scenario,
        risk_score=risk,
        confidence=conf,
        status="success",
        model_version="bilstm_iforest_adapter_v1",
        explanation=notes,
    ).to_dict()


def get_m3_output(sample_view: str = "Clear Apron View") -> dict:
    """Fetch M3 aircraft recognition output (realistic adapter until Ayesha's M3 merges)."""
    presets = {
        "Clear Apron View": ("Transport_Type_A", 0.12, 0.94, ["High-confidence visual match on runway apron"]),
        "Partial Occlusion": ("Regional_Jet_B", 0.36, 0.78, ["Partial wing occlusion lowered detection certainty"]),
        "Unscheduled Ramp Occupancy": ("Cargo_Heavy_C", 0.68, 0.86, ["Unexpected heavy airframe detected in taxi zone"]),
    }
    label, risk, conf, notes = presets.get(sample_view, presets["Clear Apron View"])
    return ModuleOutput(
        module="M3_recognition",
        prediction=label,
        risk_score=risk,
        confidence=conf,
        status="success",
        model_version="yolo_mar20_adapter_v1",
        explanation=notes,
    ).to_dict()


def get_m4_output(inputs: dict | None = None) -> dict:
    """Fetch real synthetic air-resource readiness output from Module 4."""
    try:
        return predict_readiness(inputs=inputs)
    except Exception as exc:
        return ModuleOutput(
            module="M4_simulation",
            prediction=None,
            risk_score=0.0,
            confidence=0.0,
            status="unavailable",
            model_version="unavailable",
            explanation=[f"M4 unavailable: {exc}"],
        ).to_dict()
