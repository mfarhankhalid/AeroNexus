"""Fusion risk engine — combines M1–M4 into a single advisory.

The fused risk is a weighted average over available modules.
Weights are justified by module information density and reliability:

    maintenance 0.35 — time-series sensor data, mission-critical
    trajectory  0.25 — operational/tactical relevance
    simulation  0.25 — readiness assessment, planning impact
    recognition 0.15 — informational; single-image inference

Missing modules are handled by re-normalizing weights over what's
available, so a partial assessment never gets reported as a full one.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any, Optional

from src.common.schemas import ModuleOutput, STATUS_SUCCESS
from src.fusion.normalization import clamp01, normalize_risk, normalize_confidence, risk_to_category

WEIGHTS = {
    "maintenance": 0.35,
    "trajectory":  0.25,
    "simulation":  0.25,
    "recognition": 0.15,
}

REQUIRED_MODULES = set(WEIGHTS.keys())


def fuse(module_results: Dict[str, Optional[ModuleOutput]]) -> Dict[str, Any]:
    """
    Combine up to 4 ModuleOutputs into one fused advisory.

    Args:
        module_results: dict with keys "maintenance", "trajectory",
                        "recognition", "simulation". Missing or None values
                        are treated as unavailable.

    Returns:
        dict with:
            overall_risk      : float in [0,1] or None if nothing available
            overall_confidence: float in [0,1] or None
            coverage          : float in [0,1] — sum of weights of available modules
            category          : "LOW" | "MEDIUM" | "HIGH" | "NO_DATA"
            missing_modules   : list of missing module names
            per_module        : dict of {name: {risk, confidence, weight}}
            explanation       : list of strings
            human_review_required: always True
    """
    # Filter to modules that actually produced a successful result
    available: Dict[str, ModuleOutput] = {}
    for name, result in module_results.items():
        if result is None:
            continue
        # Accept both ModuleOutput and raw dicts (for JSON round-trip robustness)
        if isinstance(result, dict):
            status = result.get("status")
            risk = result.get("risk_score")
            conf = result.get("confidence")
        else:
            status = result.status
            risk = result.risk_score
            conf = result.confidence
        if status == STATUS_SUCCESS and risk is not None and conf is not None:
            available[name] = result

    if not available:
        return {
            "overall_risk": None,
            "overall_confidence": None,
            "coverage": 0.0,
            "category": "NO_DATA",
            "missing_modules": sorted(REQUIRED_MODULES),
            "per_module": {},
            "explanation": ["No modules available — cannot produce a fused assessment."],
            "human_review_required": True,
        }

    # Compute coverage = sum of weights over available modules
    coverage = sum(WEIGHTS[k] for k in available if k in WEIGHTS)
    coverage = clamp01(coverage)

    # Weighted risk and confidence, re-normalized by coverage so partial
    # assessments reflect only the available modules
    weighted_risk = 0.0
    weighted_conf = 0.0
    per_module = {}

    for name, result in available.items():
        if name not in WEIGHTS:
            continue
        w = WEIGHTS[name]
        if isinstance(result, dict):
            r = normalize_risk(result["risk_score"])
            c = normalize_confidence(result["confidence"])
        else:
            r = normalize_risk(result.risk_score)
            c = normalize_confidence(result.confidence)
        weighted_risk += w * r
        weighted_conf += w * c
        per_module[name] = {
            "risk": round(r, 4),
            "confidence": round(c, 4),
            "weight": w,
            "contribution": round(w * r, 4),
        }

    overall_risk = weighted_risk / coverage if coverage > 0 else None
    overall_conf = weighted_conf / coverage if coverage > 0 else None
    if overall_risk is not None:
        overall_risk = round(overall_risk, 4)
    if overall_conf is not None:
        overall_conf = round(overall_conf, 4)

    category = risk_to_category(overall_risk) if overall_risk is not None else "NO_DATA"
    missing = sorted(REQUIRED_MODULES - set(available.keys()))

    # Build human-readable explanation
    explanation = []
    if overall_risk is not None:
        explanation.append(
            f"Fused risk {overall_risk:.2f} ({category}) "
            f"from {len(available)}/{len(REQUIRED_MODULES)} modules "
            f"(coverage {coverage*100:.0f}%)."
        )
        dominant = max(per_module.items(), key=lambda kv: kv[1]["contribution"])
        explanation.append(
            f"Dominant contributor: {dominant[0]} "
            f"(risk {dominant[1]['risk']:.2f}, weight {dominant[1]['weight']:.2f})."
        )
        if missing:
            explanation.append(
                f"Missing modules: {', '.join(missing)}. "
                f"This is a PARTIAL assessment."
            )
        else:
            explanation.append("All four modules contributed to this assessment.")

    return {
        "overall_risk": overall_risk,
        "overall_confidence": overall_conf,
        "coverage": round(coverage, 4),
        "category": category,
        "missing_modules": missing,
        "per_module": per_module,
        "explanation": explanation,
        "human_review_required": True,
    }


# ---------------------------------------------------------------- smoke test
if __name__ == "__main__":
    from src.maintenance.prediction import predict_rul
    from src.trajectory.prediction import predict_trajectory_from_csv
    from src.recognition.prediction import predict_image
    from src.simulation.prediction import predict_readiness

    print("=== Building sample results ===\n")

    # M1: use a real FD001 engine from test data
    import numpy as np
    from src.maintenance.prediction import load_best_model_and_metadata
    model, scaler, active = load_best_model_and_metadata("FD001")
    n_feats = scaler.mean_.shape[0] if hasattr(scaler, "mean_") else len(active)
    m1 = predict_rul("FD001", np.zeros((1, n_feats), dtype=np.float32),
                     {"engine_id": "TEST", "cycle": 100})

    # M2: run on a real test CSV
    m2 = predict_trajectory_from_csv("data/raw/opensky/test.csv")

    # M3: run on a real test image
    from pathlib import Path
    sample_img = next(Path("data/processed/recognition/images/test").glob("*.jpg"))
    m3 = predict_image(str(sample_img))

    # M4: run with midpoints
    m4 = predict_readiness()

    results = {
        "maintenance": m1,
        "trajectory": m2,
        "recognition": m3,
        "simulation": m4,
    }

    print("Individual module results:")
    for name, r in results.items():
        print(f"  {name:>12s}: risk={r.risk_score:.4f}  conf={r.confidence:.4f}  status={r.status}")

    print("\n=== Fused result ===\n")
    fused = fuse(results)
    print(json.dumps(fused, indent=2))