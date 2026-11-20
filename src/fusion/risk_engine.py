"""Central Risk Fusion Engine with dynamic weight re-normalization."""

from src.fusion.normalization import classify_risk_level

DEFAULT_WEIGHTS = {
    "M1_maintenance": 0.35,
    "M2_trajectory": 0.25,
    "M3_recognition": 0.15,
    "M4_simulation": 0.25,
}


def compute_fused_risk(
    outputs: list[dict],
    weights: dict[str, float] | None = None,
) -> dict:
    """Combine active ModuleOutput dicts into a unified risk and confidence result."""
    active_weights = weights or DEFAULT_WEIGHTS
    valid_modules = [
        item for item in outputs
        if item.get("status") == "success" and item.get("module") in active_weights
    ]

    if not valid_modules:
        return {
            "fused_risk_score": 0.0,
            "risk_level": "Unavailable",
            "fused_confidence": 0.0,
            "active_modules": [],
            "missing_modules": [item.get("module", "unknown") for item in outputs],
            "normalized_weights": {},
            "contributions": {},
        }

    # Re-normalize weights across active modules when any module is offline
    raw_sum = sum(max(0.0, float(active_weights[m["module"]])) for m in valid_modules)
    if raw_sum <= 0:
        norm_weights = {m["module"]: 1.0 / len(valid_modules) for m in valid_modules}
    else:
        norm_weights = {
            m["module"]: float(active_weights[m["module"]]) / raw_sum
            for m in valid_modules
        }

    contributions = {}
    fused_risk = 0.0
    fused_conf = 0.0

    for mod in valid_modules:
        name = mod["module"]
        w = norm_weights[name]
        contrib = round(w * float(mod["risk_score"]), 4)
        contributions[name] = contrib
        fused_risk += contrib
        fused_conf += w * float(mod["confidence"])

    fused_risk = round(min(max(fused_risk, 0.0), 1.0), 4)
    fused_conf = round(min(max(fused_conf, 0.0), 1.0), 4)
    active_names = [m["module"] for m in valid_modules]
    missing = [m.get("module", "unknown") for m in outputs if m.get("module") not in active_names]

    return {
        "fused_risk_score": fused_risk,
        "risk_level": classify_risk_level(fused_risk),
        "fused_confidence": fused_conf,
        "active_modules": active_names,
        "missing_modules": missing,
        "normalized_weights": {k: round(v, 4) for k, v in norm_weights.items()},
        "contributions": contributions,
    }
